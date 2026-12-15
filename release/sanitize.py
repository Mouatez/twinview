"""Sanitize release files: rewrite private paths, host names and user names; scan for leaks.

The patterns are NOT in this file. They come from a private pattern file (`--patterns`), kept outside the
public repo. Format: one rule per line, fields separated by a TAB; lines that start with '#' are comments.

    replace  <regex>  <replacement> [<needle>]
             rewrite every match (Python `re`, applied in file order); the regex runs only when the literal
             <needle> occurs in the text (speed)
    flag     <name>   <regex> <opts> <needles>
             leak-gate pattern (case-insensitive regex), reported but not rewritten. <needles>: '|'-separated
             lower-case literals; the regex runs only on a window around each needle. <opts> "word": a short
             word; in binary data it counts only inside a run of 8 printable ASCII characters on each side
    secrets  <name>   <file>          each non-empty token of <file> (split on white space, '=' and ':') is a
                                      fixed-string leak-gate pattern; values are never printed

What the sanitizer handles (stdlib only, no numpy):
1. Text files (UTF-8, no NUL byte): regex rewrite.
2. `.gz` files: decompress, rewrite, recompress (mtime 0) only when the text changes.
3. `.npy` / `.npz`: member names and string arrays (dtype U, S) are scanned; numeric data is not changed.
4. Binary pickles and weights (`.pt`, `.pkl`, `.joblib`, `.safetensors`): scanned only (never rewritten).
   The scan reads zip members (`.pt`) and zlib streams (`.joblib`).

    python3 -I release/sanitize.py text --patterns <private file> <file> ...   # rewrite text files in place
"""
from __future__ import annotations

import ast
import gzip
import io
import re
import struct
import sys
import zipfile
import zlib
from pathlib import Path

TEXT_SUFFIX = {".json", ".jsonl", ".csv", ".tsv", ".md", ".txt", ".log", ".yaml", ".yml", ".sh", ".py", ".tex",
               ".out", ".err", ".note", ".done", ".started", ".nix", ".bib", ".cff", ".java", ".svg", ".toml",
               ".cfg", ".ini", ".lock", ".html"}
BIN_SCAN = {".pt", ".pkl", ".joblib", ".safetensors", ".bin", ".pyc"}
MAGIC = {b"\x7fELF": "ELF", b"\xd4\xc3\xb2\xa1": "pcap-le", b"\xa1\xb2\xc3\xd4": "pcap-be",
         b"\x4d\x3c\xb2\xa1": "pcap-ns-le", b"\xa1\xb2\x3c\x4d": "pcap-ns-be", b"\x0a\x0d\x0d\x0a": "pcapng"}


class Rules:
    def __init__(self, path: str | Path):
        self.rep: list[tuple[re.Pattern, str, str]] = []
        self.flags: list[tuple[str, re.Pattern]] = []
        self.secrets: list[tuple[str, bytes]] = []
        self.words: set[str] = set()
        self.needles: dict[str, list[bytes]] = {}
        for ln in Path(path).read_text().splitlines():
            if not ln.strip() or ln.startswith("#"):
                continue
            f = ln.split("\t")
            if f[0] == "replace":
                self.rep.append((re.compile(f[1]), f[2] if len(f) > 2 else "", f[3] if len(f) > 3 else ""))
            elif f[0] == "flag":
                self.flags.append((f[1], re.compile(f[2], re.I)))
                if len(f) > 3 and f[3] == "word":
                    self.words.add(f[1])
                self.needles[f[1]] = [x.encode() for x in f[4].split("|")] if len(f) > 4 and f[4] else []
            elif f[0] == "secrets":
                p = Path(f[2])
                if p.exists():
                    toks = [t for t in re.split(r"[\s=:]+", p.read_text()) if len(t) >= 8 and not re.fullmatch(r"[A-Z_]+", t)]
                    for i, tok in enumerate(toks):
                        self.secrets.append((f"{f[1]}#{i}", tok.encode()))
            else:
                raise ValueError(f"bad rule: {f[0]}")
        self.flag_bytes = [(n, re.compile(r.pattern.encode(), re.I)) for n, r in self.flags]
        self.flag_bin = [(n, re.compile(rb"(?<=[ -~]{8})" + r.pattern.encode() + rb"(?=[ -~]{8})", re.I)
                          if n in self.words else re.compile(r.pattern.encode(), re.I)) for n, r in self.flags]

    # ------------------------------------------------------------ rewrite
    def text(self, s: str) -> str:
        for rx, to, needle in self.rep:
            if needle and needle not in s:
                continue
            s = rx.sub(to, s)
        return s

    def name(self, s: str) -> str:
        return self.text(s)

    # ------------------------------------------------------------ scan
    def scan_bytes(self, b: bytes, binary: bool = False) -> dict[str, int]:
        hits: dict[str, int] = {}
        low = None
        for n, rx in (self.flag_bin if binary else self.flag_bytes):
            nd = self.needles.get(n)
            if not nd:
                k = len(rx.findall(b))
            else:
                if low is None:
                    low = b.lower()
                spans = set()
                for x in nd:
                    i = low.find(x)
                    while i >= 0:
                        lo, hi = max(0, i - 300), i + len(x) + 300
                        # The search runs 64 bytes past hi, and a match must end before hi + 32:
                        # a cut text gives a false word end (\b) at the cut.
                        end = min(len(b), hi + 64)
                        for m in rx.finditer(b, lo, end):
                            if m.end() <= hi + 32 or end == len(b):
                                spans.add(m.span())
                        i = low.find(x, i + 1)
                k = len(spans)
            if k:
                hits[n] = hits.get(n, 0) + k
        for n, tok in self.secrets:
            k = b.count(tok)
            if k:
                hits[n] = hits.get(n, 0) + k
        return hits

    def hit_lines(self, b: bytes, maxn: int = 5, binary: bool = False) -> list[str]:
        """Short context of flag hits (never of secrets)."""
        out = []
        for n, rx in (self.flag_bin if binary else self.flag_bytes):
            for m in rx.finditer(b):
                ctx = b[max(0, m.start() - 40): m.end() + 40].decode("utf-8", "replace").replace("\n", " ")
                out.append(f"{n}: …{ctx}…")
                if len(out) >= maxn:
                    return out
        return out


def is_text(b: bytes) -> bool:
    if b"\x00" in b[:65536]:
        return False
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def magic(b: bytes) -> str | None:
    for m, n in MAGIC.items():
        if b.startswith(m):
            return n
    return None


# ---------------------------------------------------------------- npy helpers (no numpy)
def npy_strings(b: bytes) -> bytes:
    """Decoded string content of a .npy with dtype U or S (empty for numeric arrays)."""
    if not b.startswith(b"\x93NUMPY"):
        return b""
    major = b[6]
    if major == 1:
        hl = struct.unpack("<H", b[8:10])[0]
        off = 10
    else:
        hl = struct.unpack("<I", b[8:12])[0]
        off = 12
    try:
        hdr = ast.literal_eval(b[off:off + hl].decode("latin1"))
    except Exception:  # noqa: BLE001
        return b""
    descr = hdr.get("descr", "") if isinstance(hdr, dict) else ""
    data = b[off + hl:]
    if isinstance(descr, str) and descr[1:2] == "U":
        return data.decode("utf-32-le" if descr[0] in "<|=" else "utf-32-be", "replace").replace("\x00", " ").encode()
    if isinstance(descr, str) and descr[1:2] in ("S", "O"):
        return data.replace(b"\x00", b" ")
    return b""


def expand(name: str, b: bytes, depth: int = 0) -> list[tuple[str, bytes]]:
    """(label, bytes) pieces to scan: the file itself plus decoded views (gz, zip/npz/pt, zlib, npy strings)."""
    out = [(name, b)]
    if depth > 2:
        return out
    low = name.lower()
    try:
        if low.endswith(".gz") or b[:2] == b"\x1f\x8b":
            out += expand(name[:-3] if low.endswith(".gz") else name + ":gunzip", gzip.decompress(b), depth + 1)
        elif b[:4] == b"PK\x03\x04":
            with zipfile.ZipFile(io.BytesIO(b)) as z:
                for zi in z.infolist():
                    out.append((f"{name}::name", zi.filename.encode()))
                    out += expand(f"{name}::{zi.filename}", z.read(zi), depth + 1)
        elif low.endswith(".joblib") and b[:1] == b"x":
            out += expand(name + ":zlib", zlib.decompressobj().decompress(b), depth + 1)
        elif low.endswith(".npy") or b.startswith(b"\x93NUMPY"):
            s = npy_strings(b)
            if s:
                out.append((name + ":strings", s))
        elif low.endswith(".safetensors") and len(b) > 8:
            n = struct.unpack("<Q", b[:8])[0]
            out.append((name + ":header", b[8:8 + n]))
    except Exception as e:  # noqa: BLE001
        out.append((f"{name}:decode-error:{type(e).__name__}", b""))
    return out


# ---------------------------------------------------------------- rewrite one file
def rewrite(rules: Rules, name: str, b: bytes) -> tuple[bytes, str]:
    """Return (new bytes, action). action: same | text | gz | scan-only."""
    low = name.lower()
    suf = Path(low).suffix
    if low.endswith(".gz"):
        try:
            raw = gzip.decompress(b)
        except Exception:  # noqa: BLE001
            return b, "scan-only"
        if is_text(raw):
            t = raw.decode("utf-8")
            n = rules.text(t)
            if n != t:
                return gzip.compress(n.encode("utf-8"), compresslevel=6, mtime=0), "gz"
        return b, "same"
    if suf in BIN_SCAN or suf in (".npy", ".npz", ".png", ".pdf", ".zst", ".tar"):
        return b, "scan-only"
    if (suf in TEXT_SUFFIX or not suf or is_text(b)) and is_text(b):
        t = b.decode("utf-8")
        n = rules.text(t)
        return (n.encode("utf-8"), "text") if n != t else (b, "same")
    return b, "scan-only"


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("text",))
    ap.add_argument("--patterns", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    rules = Rules(a.patterns)
    for f in a.files:
        p = Path(f)
        if p.is_symlink() or not p.is_file():
            continue
        b = p.read_bytes()
        n, act = rewrite(rules, p.name, b)
        if n != b:
            p.write_bytes(n)
            print(act, f)


if __name__ == "__main__":
    sys.exit(main())
