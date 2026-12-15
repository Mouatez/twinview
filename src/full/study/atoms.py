"""Study Step 2: catalogue of named feature atoms (one ablation unit each) from the P1 feature JSON.

An atom is a list of items (group, key, value). From the items come
  - a token list (hashed bag-of-tokens probes, `tokens()`), and
  - a text (frozen jina, `render()`: json format and fair-share token budget as in src/feas/serialize.py).
Masks (`mask()`): c2 (IPs, domains, URLs), ports, ts (absolute timestamps), tool (link type, interp, libc,
gcc, .comment, toolchain sections and symbols), alias (family names and aliases of labelleak.py -> <fam>). They reuse src/full/texts.make_filter() and add rules for
the new groups (S8, S9, N7-N9).

Sources (WORK/data/...):
  features/static/<sha256>.json            S1-S7 (P1, src/feas/extract_static.py)
  study/s9/<sha256>.json                   S9 toolchain strings (`atoms.py s9`, reads the zip member;
                                           static only, no execution); fallback: S3 strings
  study/ghidra/<sha256>.json               S8a-d (src/full/study/ghidra_run.py)
  study/bridge/<sha256>.json               SB1-SB3 (src/full/study/bridge.py build)
  study/ghidra_pc/<sha256>.json            SB4 (ghidra_run.py with GHIDRA_OUT=data/study/ghidra_pc)
  NB1 = bridge.nb1_items() on the row store and the network JSON
  features/network/<stem>.json             N1-N6 (P1); N7 = src/full/behaviour.tags()
  features/network_rows/<stem>.tsv.gz      N8 (first 32 kept packets), N9 via src/full/study/pkttext.py

    python -I src/full/study/atoms.py s9    --jobs 90           # S9 extractor for the D-small binaries
    python -I src/full/study/atoms.py build --jobs 90           # -> study/atoms/{static,network}.jsonl.gz
    python -I src/full/study/atoms.py table                     # markdown catalogue (docs/full/features.md)
Cache row: {"unit": id, "corpus", "atoms": {atom: [[g, k, v], ...]}} (static unit = sha256, network = stem).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from feas import serialize as SER  # noqa: E402
from feas.extract_static import RE_ASCII, RE_DOMAIN, RE_IP, RE_URL  # noqa: E402
from full import paths as P  # noqa: E402
from full import texts as TX  # noqa: E402

FEAT = P.WORK / "data/features"
STUDY = P.WORK / "data/study"
S9DIR = STUDY / "s9"
GHIDRA = STUDY / "ghidra"
BRIDGE = STUDY / "bridge"
GHIDRA_PC = STUDY / "ghidra_pc"
CACHE = Path(os.environ.get("STUDY_ATOMS", STUDY / "atoms"))

# ---------------------------------------------------------------- catalogue
# (atom, view, group, source, type, cost, leakage hypothesis)
S1_FIELDS = ["machine", "endian", "class", "type", "osabi", "flags", "entry", "interp", "linkage", "stripped",
             "has_shdr", "size"]
S3_CATS = ["ip", "domain", "url", "shell", "credential", "user_agent", "path", "format", "other"]
N9_VARIANTS = ["N9a.k16", "N9a.k64", "N9a.k256", "N9a.flow", "N9b.k64", "N9c.k64", "N9a.k64.ipraw",
               "N9a.k64.ipdrop"]
N9_DEFAULT = "N9a.k64"

_S1_LEAK = {"machine": "ISA = corpus mix (iotfw ISA balance differs)", "linkage": "P0: link type alone AUROC 0.977",
            "interp": "dynamic loader path = toolchain and firmware build", "stripped": "build habit per source",
            "entry": "toolchain base address", "osabi": "toolchain", "flags": "ABI flags = toolchain",
            "size": "size distribution differs per corpus"}
CATALOGUE = (
    [(f"S1.{f}", "static", "S1", "ELF header (pyelftools)", "categorical" if f != "size" else "numeric bin",
      "<1 ms", _S1_LEAK.get(f, "low")) for f in S1_FIELDS]
    + [("S2.names", "static", "S2", "section headers", "set", "<10 ms", "toolchain sections (.comment, .note)"),
       ("S2.sizes", "static", "S2", "section/segment headers", "numeric bins", "<10 ms", "size per corpus"),
       ("S2.entropy", "static", "S2", "section/segment bytes", "numeric bins", "<10 ms", "packing per corpus")]
    + [(f"S3.{c}", "static", "S3", "printable strings", "string set", "~25 ms",
        {"ip": "C2 IP: cross-view shortcut (L3)", "domain": "C2 domain: cross-view shortcut (L3)",
         "url": "C2 URL: cross-view shortcut", "credential": "family dictionaries (label leak L4)",
         "other": "family names in banners (L4); libc strings (source)", "format": "libc printf formats (source)",
         "path": "build paths (source)"}.get(c, "low")) for c in S3_CATS]
    + [("S3.xor", "static", "S3", "strings after XOR 0x22", "string set", "~25 ms", "Mirai-only artefact (L4)")]
    + [("S4.functions", "static", "S4", "symbol table", "name set", "~20 ms", "family names in symbols (L4)"),
       ("S4.objects", "static", "S4", "symbol table", "name set", "~20 ms", "libc objects (source)"),
       ("S4.needed", "static", "S4", "dynamic section", "name set", "~20 ms", "libc so name = link type (source)")]
    + [("S5.mode", "static", "S5", "disasm mode (symbols / entry / unsupported)", "categorical", "<1 ms",
        "source: mode symbols = 68 % iotfw; sh4 always unsupported (ISA proxy)"),
       ("S5.hist", "static", "S5", "capstone disasm", "count bins", "~20 ms", "compiler idioms (source)"),
       ("S5.insn", "static", "S5", "capstone disasm, normalized", "token set", "~20 ms", "libc code (L1 overlap)"),
       ("S5.ngram", "static", "S5", "opcode 3-grams", "token set", "~20 ms", "compiler idioms (source)")]
    + [("S6.bytes", "static", "S6", "byte statistics", "numeric bins", "~15 ms", "packing per corpus"),
       ("S7.packer", "static", "S7", "UPX checks", "flags", "~5 ms", "packing per corpus")]
    + [("S8a.decomp", "static", "S8", "Ghidra pseudo-C, entry + top functions", "text", "~30 s", "libc code"),
       ("S8b.pcode", "static", "S8", "Ghidra P-code op histogram", "count bins", "~30 s", "compiler idioms"),
       ("S8c.callgraph", "static", "S8", "Ghidra call graph stats + library calls", "bins + names", "~30 s",
        "library call names = link type"),
       ("S8d.strrefs", "static", "S8", "Ghidra string references per function", "string set", "~30 s",
        "C2 strings (L3)")]
    + [("S9.tool", "static", "S9", ".comment, GCC/libc version tags, build paths", "string set", "~5 ms",
        "toolchain = corpus source (L2); mask 'tool'")]
    + [("N1.dns", "network", "N1", "DNS queries and answers", "name set", "P1", "C2 domain: cross-view shortcut"),
       ("N2.raw", "network", "N2", "raw endpoints", "ip/port set", "P1", "C2 IP: cross-view shortcut (L3)"),
       ("N2.masked", "network", "N2", "/16 endpoints", "net/port set", "P1", "C2 net: shortcut (weaker)"),
       ("N2.scan", "network", "N2", "scan summary", "port set", "P1", "low"),
       ("N3.mix", "network", "N3", "protocol and port mix", "shares", "P1", "low"),
       ("N4.flows", "network", "N4", "flow counts", "numeric bins", "P1", "run length (sandbox)"),
       ("N5.http", "network", "N5", "HTTP requests", "string set", "P1", "C2 host/URL shortcut"),
       ("N5.telnet", "network", "N5", "telnet payload", "string set", "P1", "credentials = S3 credential match"),
       ("N5.c2", "network", "N5", "TCP C2 payload", "hex/text", "P1", "C2 IP + payload shortcut"),
       ("N5.udp", "network", "N5", "UDP payload", "hex/text", "P1", "low"),
       ("N6.timing", "network", "N6", "timing statistics", "numeric bins", "P1", "sandbox time base (ts mask)"),
       ("N7.tags", "network", "N7", "behaviour tags (behaviour.py)", "flags", "P1", "low"),
       ("N8.seq", "network", "N8", "size and direction of the first 32 kept packets", "sequence", "row store",
        "low")]
    + [(v, "network", "N9", f"packet text {v} (pkttext.py)", "text lines", "row store",
        "remote IPs = shortcut (ipraw)" if "ipraw" in v else "low") for v in N9_VARIANTS]
    # bridge atoms (src/full/study/bridge.py): cross-ISA static atoms that link to the network view
    + [("SB1.bag", "static", "SB1", "syscall names at svc/syscall/trap sites + syscall-wrapper imports", "name set",
        "~50 ms", "dynamic binaries: imports only (link type)"),
       ("SB1.seq", "static", "SB1", "order-2 sequence of the resolved syscall sites", "bigram set", "~50 ms",
        "static binaries only (link type)"),
       ("SB2.net", "static", "SB2", "ports and AF/SOCK constants before socket-call sites", "token set", "~50 ms",
        "port of a C2 (no IP)"),
       ("SB3.shape", "static", "SB3", "count/length profile of the XOR 0x22 strings, content masked", "count bins",
        "~20 ms", "Mirai-only artefact"),
       ("SB4.pcode", "static", "SB4", "Ghidra P-code op 3-grams per function (Ghidra subset)", "share bins", "~20 s",
        "compiler idioms"),
       ("NB1.seq", "network", "NB1", "ordered behaviour events of a run + bigrams", "event sequence", "row store",
        "low")]
)
VIEW = {a: v for a, v, *_ in CATALOGUE}
GROUP = {a: g for a, _, g, *_ in CATALOGUE}
STATIC_GROUPS = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "SB1", "SB2", "SB3", "SB4"]
NETWORK_GROUPS = ["N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9", "NB1"]
GH_GROUPS = {"S8", "SB4"}  # Ghidra subset only
TITLE = {**SER.TITLE, "S9": "toolchain", "N7": "behaviour", "N8": "packets", "N9": "packet_text", "SB1": "syscalls",
         "SB2": "net_constants", "SB3": "string_table", "SB4": "pcode", "NB1": "events"}


def atoms_of_group(g: str, n9: str = N9_DEFAULT) -> list[str]:
    if g == "N9":
        return [n9]
    return [a for a, _, gg, *_ in CATALOGUE if gg == g]


# ---------------------------------------------------------------- S9 (toolchain strings)
RE_GCCV = re.compile(r"GCC:\s*\([^)]*\)\s*[\w.\-]+|\bgcc(?:[ -]version)?[ -]\d+\.\d+(?:\.\d+)?")
RE_LIBCV = re.compile(r"(?i)uClibc(?:-ng)?[ -]?\d+\.\d+(?:\.\d+)*|GLIBC_\d+\.\d+(?:\.\d+)?|musl[ -]?\d+\.\d+(?:\.\d+)?"
                      r"|GNU C Library[^\n]{0,60}?\d+\.\d+")
RE_BUILDPATH = re.compile(r"(?i)(?:/home/|/usr/src/|buildroot|toolchain|staging_dir|x-tools|cross-?compil|/opt/[\w.-]+/"
                          r"|/build/|[\w-]+\.[ch]$)")
S9_CAP = 20


def s9_from_strings(strs, comment=()) -> dict:
    out = {"comment": [], "gcc": [], "libc": [], "build_path": []}
    for s in comment:
        if s and s not in out["comment"] and len(out["comment"]) < S9_CAP:
            out["comment"].append(s[:120])
    for s in strs:
        for m in RE_GCCV.findall(s):
            if m not in out["gcc"] and len(out["gcc"]) < S9_CAP:
                out["gcc"].append(m)
        for m in RE_LIBCV.findall(s):
            if m not in out["libc"] and len(out["libc"]) < S9_CAP:
                out["libc"].append(m)
        if ("/" in s or s.endswith((".c", ".h"))) and " " not in s.strip() and RE_BUILDPATH.search(s):
            if s not in out["build_path"] and len(out["build_path"]) < S9_CAP:
                out["build_path"].append(s[:120])
    return out


def s9_bytes(d: bytes) -> dict:
    """S9 from the raw bytes: .comment section strings (pyelftools) + regex over all printable strings."""
    comment = []
    try:
        import io
        from elftools.elf.elffile import ELFFile
        sec = ELFFile(io.BytesIO(d)).get_section_by_name(".comment")
        if sec is not None:
            comment = [x.decode("ascii", "replace").strip() for x in sec.data().split(b"\0") if x.strip()]
    except Exception:  # noqa: BLE001  (malformed ELF: strings only)
        pass
    strs = [m.group().decode("ascii", "replace").strip() for m in RE_ASCII.finditer(d)]
    return {**s9_from_strings(strs, comment), "has_comment": bool(comment), "src": "bytes"}


def s9_fallback(js: dict) -> dict:
    s3 = js.get("S3") or {}
    strs = [v for vs in (s3.get("cats") or {}).values() for v in vs]
    return {**s9_from_strings(strs), "has_comment": None, "src": "S3"}


_Z: dict = {}


def _s9_job(r):
    dst = S9DIR / f"{r['sha256']}.json"
    if dst.exists():
        return r["sha256"], "skip"
    try:
        if r["zip"] not in _Z:
            _Z[r["zip"]] = zipfile.ZipFile(P.raw(r["zip"]))
        js = s9_bytes(_Z[r["zip"]].read(r["member"]))
        st = "ok"
    except Exception as exc:  # noqa: BLE001
        js, st = {"_error": f"{type(exc).__name__}: {exc}"[:200]}, "err"
    tmp = f"{dst}.{os.getpid()}.tmp"
    json.dump(js, open(tmp, "w"))
    os.replace(tmp, dst)
    return r["sha256"], st


# ---------------------------------------------------------------- D-small units
def load_dsmall(path=None) -> dict:
    """{(corpus, id): part} for study-train/study-val (and test, e.g. study/stage3_set.json). Accepts {part: {corpus: [ids]}} with part names
    train/val or study-train/study-val (keys 'parts' or 'split' may wrap it)."""
    path = Path(path or STUDY / "dsmall.json")
    d = json.load(open(path))
    for wrap in ("parts", "split", "splits"):
        if isinstance(d.get(wrap), dict):
            d = d[wrap]
    out = {}
    for part, name in (("train", ("train", "study-train", "study_train")), ("val", ("val", "study-val", "study_val")),
                       ("test", ("test",))):
        for n in name:
            for c, ids in (d.get(n) or {}).items():
                if isinstance(ids, list):
                    for i in ids:
                        out[(c, i if isinstance(i, str) else i.get("id"))] = part
    if not out:
        raise SystemExit(f"{path}: no train/val parts found (keys {list(d)[:10]})")
    return out


def manifest_rows(want: dict) -> list[dict]:
    return [r for r in csv.DictReader(open(P.BUILD / "manifest.csv")) if (r["corpus"], r["id"]) in want]


def static_sha(rows: list[dict]) -> dict:
    """(corpus, id) -> analysed sha256 (static_index; iotmalx_unpacked = upx -d output)."""
    want = {(r["corpus"], r["id"]) for r in rows}
    return {(r["corpus"], r["id"]): r["sha256"] for r in csv.DictReader(open(P.BUILD / "static_index.csv"))
            if (r["corpus"], r["id"]) in want and r["status"] in ("ok", "err") and r["sha256"]}


# ---------------------------------------------------------------- static atoms
def _str_cat(s: str) -> str:
    return "format" if re.search(r"%[-+ #0-9.]*[sdixXucplf]", s) else "other"


def static_atoms(js: dict, s9: dict | None = None, gh: dict | None = None, br: dict | None = None,
                 pc: dict | None = None) -> dict:
    A: dict[str, list] = {}
    s1 = js.get("S1") or {}
    for k, v in SER.items_static("S1", js) if s1 else []:
        A[f"S1.{k}"] = [("S1", k, v)]
    s2 = js.get("S2") or {}
    if s2:
        A["S2.names"] = [("S2", "section", f"{c['name'] or '-'} {c['type'].lower()} {c['flags'] or '-'}")
                         for c in s2.get("sections", [])] + \
                        [("S2", "segment", f"{c['type'].lower()} {c['flags'] or '-'}") for c in s2.get("segments", [])]
        A["S2.sizes"] = [("S2", "section", f"{c['name'] or '-'} size={SER._kb(c['size'])}") for c in s2.get("sections", [])] + \
                        [("S2", "segment", f"{c['type'].lower()} file={SER._kb(c['filesz'])} mem={SER._kb(c['memsz'])}")
                         for c in s2.get("segments", [])]
        A["S2.entropy"] = [("S2", "section", f"{c['name'] or '-'} ent={c['entropy']:.1f}") for c in s2.get("sections", [])] + \
                          [("S2", "segment", f"{c['type'].lower()} ent={c['entropy']:.1f}") for c in s2.get("segments", [])]
    s3 = js.get("S3") or {}
    if s3:
        cats = s3.get("cats") or {}
        for c in S3_CATS:
            A[f"S3.{c}"] = []
        for c, vs in cats.items():
            for v in vs:
                if TX.RE_TOOL.search(v):  # toolchain strings are S9
                    continue
                cc = _str_cat(v) if c == "other" else c
                A[f"S3.{cc}"].append(("S3", cc, v))
        A["S3.xor"] = [("S3", f"xor_{c}", v) for c, vs in ((s3.get("decoded") or {}).get("cats") or {}).items()
                       for v in vs]
    s4 = js.get("S4") or {}
    if s4:
        A["S4.functions"] = [("S4", "function", v) for v in s4.get("functions", [])]
        A["S4.objects"] = [("S4", "object", v) for v in s4.get("objects", [])]
        A["S4.needed"] = [("S4", "needed", v) for v in s4.get("needed", [])]
    s5 = js.get("S5") or {}
    if s5:
        h = s5.get("histogram") or {}
        tot = max(1, sum(h.values()))
        A["S5.mode"] = [("S5", "mode", str(s5.get("mode") or "none"))]
        A["S5.hist"] = [("S5", "mnemonic", f"{k} {v / tot:.2f}") for k, v in list(h.items())[:40]]
        ins, ng = [], []
        for f in s5.get("functions", []):
            ins += [("S5", "insn", x) for x in f.get("insns", [])]
            mn = [x.split(" ", 1)[0] for x in f.get("insns", [])]
            ng += [("S5", "ngram", " ".join(mn[i:i + 3])) for i in range(max(0, len(mn) - 2))]
        A["S5.insn"], A["S5.ngram"] = ins, ng
    if js.get("S6"):
        A["S6.bytes"] = [("S6", k, v) for k, v in SER.items_static("S6", js)]
    if js.get("S7"):
        A["S7.packer"] = [("S7", k, v) for k, v in SER.items_static("S7", js)]
    s9 = s9 if s9 and "_error" not in s9 else s9_fallback(js)
    A["S9.tool"] = [("S9", k, v) for k in ("comment", "gcc", "libc", "build_path") for v in s9.get(k, [])]
    if gh:
        A.update(ghidra_atoms(gh))
    from full.study.bridge import bridge_atoms
    ok_pc = pc if pc and str(pc.get("status", "")).startswith(("ok", "partial")) else None
    A.update(bridge_atoms(br, ok_pc))
    return A


def ghidra_atoms(gh: dict) -> dict:
    """S8a-d from the ghidra_run.py JSON: s8a [{name, is_entry, size, c}], s8b {pcode op: count},
    s8c {n_functions, n_edges, depth, n_reachable, extern_calls {name: n}, named_calls {name: n}, ...},
    s8d [{fn, s: [strings]}]. Status ok*, partial: usable; fail and the rest: no S8 atoms."""
    if not str(gh.get("status", "")).startswith(("ok", "partial")):
        return {}
    A = {"S8a.decomp": [("S8", f"fn {f.get('name', '?')[:40]}", " ".join((f.get("c") or "").split()))
                        for f in gh.get("s8a") or [] if f.get("c")]}
    pc = gh.get("s8b") or {}
    tot = max(1, sum(v for v in pc.values() if isinstance(v, (int, float))))
    A["S8b.pcode"] = [("S8", "pcode", f"{k} {v / tot:.3f}")
                      for k, v in sorted(pc.items(), key=lambda x: -x[1]) if isinstance(v, (int, float))][:60]
    cg = gh.get("s8c") or {}
    items = [("S8", "cg", f"{k}={v}") for k, v in sorted(cg.items()) if isinstance(v, (int, float))]
    for key, kk in (("extern_calls", "extcall"), ("named_calls", "libcall")):
        calls = cg.get(key) or {}
        items += [("S8", kk, str(n)) for n in (sorted(calls, key=lambda x: -calls[x]) if isinstance(calls, dict)
                                                 else calls)][:80]
    A["S8c.callgraph"] = items
    A["S8d.strrefs"] = [("S8", "strref", f"{d.get('fn', '?')[:40]}: {str(x)[:160]}")
                        for d in gh.get("s8d") or [] for x in d.get("s") or []][:300]
    return A


# ---------------------------------------------------------------- network atoms
def n8_items(rows: list) -> list:
    """N8: size (binned) and direction of the first 32 kept packets (pkttext.n8: +out / -in)."""
    from full.study import pkttext as PT
    seq = [f"{'o' if x > 0 else 'i'}{_lenbin(abs(x))}" for x in PT.n8(rows, 32)]
    return [("N8", "seq", " ".join(seq) if seq else "none")]


def _lenbin(n: int) -> int:
    for b in (60, 64, 80, 100, 128, 200, 300, 500, 800, 1200, 1500):
        if n <= b:
            return b
    return 9999


def n9_items(rows: list, variant: str) -> list:
    """Packet text lines (src/full/study/pkttext.py). Variant name:
    N9<a|b|c>.<k16|k64|k256|flow>[.ipraw|.ipdrop]; default remote IP = /16 masked; flow = top flows, 4
    packets each, up to 64 lines."""
    from full.study import pkttext as PT
    parts = variant.split(".")
    sel = parts[1]
    ip = {"ipraw": "raw", "ipdrop": "none"}.get(parts[2] if len(parts) > 2 else "", "mask16")
    k = 64 if sel == "flow" else int(sel[1:])
    lns = PT.lines(rows, variant=parts[0][-1], k=k, mode="flow" if sel == "flow" else "first", ip=ip)
    return [("N9", "pkt", ln) for ln in lns] or [("N9", "pkt", "none")]


def network_atoms(js: dict, stem: str, n9: bool = True) -> dict:
    from full.behaviour import tags as btags
    A = {}
    A["N1.dns"] = [("N1", k, v) for k, v in SER.group_items("N1", js)]
    for part in ("raw", "masked", "scan"):
        A[f"N2.{part}"] = [("N2", k, v) for k, v in SER.group_items("N2", js, dst=part)
                           if k != "endpoints"]
    A["N3.mix"] = [("N3", k, v) for k, v in SER.group_items("N3", js)]
    A["N4.flows"] = [("N4", k, v) for k, v in SER.group_items("N4", js)] if js.get("N4") else []
    n5 = SER.group_items("N5", js)
    for part in ("http", "telnet", "c2", "udp"):
        A[f"N5.{part}"] = [("N5", k, v) for k, v in n5 if k == part]
    A["N6.timing"] = [("N6", k, v) for k, v in SER.group_items("N6", js)] if js.get("N6") else []
    t = btags(js)
    A["N7.tags"] = [("N7", "tag", k) for k in ("scan", "telnet_bf", "c2_attempt", "c2", "ddos", "dns_only", "idle")
                    if t[k]] or [("N7", "tag", "none")]
    from full.study import pkttext as PT
    try:
        rows = PT.load_rows(stem)
    except (OSError, AssertionError):
        rows = None
    if rows is not None:
        from full.study.bridge import nb1_items
        A["NB1.seq"] = nb1_items(rows, js)
        A["N8.seq"] = n8_items(rows)
        if n9:
            for v in N9_VARIANTS:
                A[v] = n9_items(rows, v)
    return A


# ---------------------------------------------------------------- masks
# tool mask: the source/toolchain fields over the L2 detection-gap threshold (leakage.md) + make_filter rules
TOOL_S1 = {"interp", "linkage", "size", "has_shdr", "n_phdr", "n_shdr", "stripped"}
RE_HEXPAY = re.compile(r"\b(out|in)=[0-9a-fA-F]{2,}")
# tool2 (F2 variant M1) = tool + the toolchain fields of S1 that tool keeps (entry base address, ABI flags, OS ABI),
# loader/libc/build strings in S3, and reserved (leading "_") or libc/toolchain names in S4 functions/objects
TOOL2_S1 = {"entry", "flags", "osabi"}
RE_TOOL2 = re.compile(r"(?i)ld\.so|ld-linux|ld-uclibc|ld-musl|/lib:|/usr/lib|^/lib/|\.so(?:\.\d+)*\b|libgcc|crt[01in]|"
                      r"\bGNU\b|gcc|uclibc|glibc|musl|libpthread|buildroot|toolchain|staging_dir|x-tools|cross-?compil")


def mask(items: list, flags: set) -> list:
    """Apply mask flags (c2, ports, ts, tool, tool2 = tool + more toolchain items) to items of any group."""
    if not flags:
        return items
    tool2 = "tool2" in flags
    if tool2:
        flags = (set(flags) - {"tool2"}) | {"tool"}
    f = TX.make_filter(set(flags) - {"alias"})
    alias = _alias_rx() if "alias" in flags else None
    out = []
    for g, k, v in items:
        if alias is not None and g in ALIAS_GROUPS:
            v = alias.sub("<fam>", v)
        if "tool" in flags and (g == "S7" or (g == "S1" and k in TOOL_S1)):
            continue
        if tool2 and ((g == "S1" and k in TOOL2_S1) or (g == "S3" and RE_TOOL2.search(v))
                      or (g == "S4" and k in ("functions", "objects", "function", "object")
                          and (v.startswith("_") or RE_TOOL2.search(v)))):
            continue
        if g in ("S1", "S2", "S3", "S4", "N1", "N2", "N3", "N5", "N6"):
            if "c2" in flags and g == "N5":  # hex payload can hold IPs/domains: drop the hex under c2
                v = RE_HEXPAY.sub(r"\1=<hex>", v)
            v = f(g, k, v) if f else v
        else:
            if "tool" in flags and (g == "S9" or (g == "S8" and k in ("libcall", "extcall") and TX.RE_TOOL.search(v))):
                v = None
            if v is not None and "c2" in flags and g in ("S8", "N9"):
                v = TX.mask_c2_str(v)
            if v is not None and "ports" in flags and g == "N9":
                v = re.sub(r"\b\d+>\d+\b", "<port>><port>", v)
        if v is not None:
            out.append((g, k, v))
    return out


ALIAS_GROUPS = {"S3", "S4", "S8", "S9", "N1", "N5", "N9"}
_RX: list = []


def _alias_rx():
    """Family names and aliases (labelleak.ALIAS, L4), with word boundaries; mask flag 'alias'."""
    if not _RX:
        from full.study.labelleak import RX
        _RX.append(RX)
    return _RX[0]


# ---------------------------------------------------------------- tokens and text
RE_NUM = re.compile(r"-?\d+\.\d+|-?\d+")
RE_WORD = re.compile(r"[^\s,;:=()\[\]{}\"']+")


def _bin(m) -> str:
    t = m.group()
    try:
        x = float(t)
    except ValueError:
        return t
    if "." in t:
        return f"{x:.1f}"
    if abs(x) < 100:
        return t
    e = len(str(int(abs(x)))) - 2
    return str(int(round(x / 10 ** e)) * 10 ** e)


def tokens(atom: str, items: list) -> list[str]:
    """Whole-item token (numbers binned) + word tokens for multi-word values; N8 adds bigrams."""
    out = []
    for _, k, v in items:
        vb = RE_NUM.sub(_bin, v)
        out.append(f"{atom}|{k}|{vb[:200]}")
        ws = RE_WORD.findall(vb)
        if len(ws) > 1:
            out += [f"{atom}|w|{w[:60]}" for w in ws]
            if atom == "N8.seq":
                out += [f"{atom}|b|{a}_{b}" for a, b in zip(ws, ws[1:])]
    return out


def render(items_by_group: dict, budget: int, count) -> tuple[str, int]:
    """json text of {group title: {key: value(s)}} with the fair-share budget of serialize.py."""
    gs = [g for g in items_by_group if items_by_group[g]]
    lines = {g: [(k, json.dumps(v, ensure_ascii=False)) for k, v in items_by_group[g]] for g in gs}
    flat = [ln for g in gs for _, ln in lines[g]]
    ntok = dict(zip(flat, count(flat))) if flat else {}
    need = [2 + sum(ntok[ln] + 1 for _, ln in lines[g]) for g in gs]
    obj = {}
    for g, share in zip(gs, SER.fair_shares(need, budget)):
        left, d = share - 2, {}
        for k, ln in lines[g]:
            c = ntok[ln] + 1
            if c > left:
                break
            d.setdefault(k, []).append(json.loads(ln))
            left -= c
        obj[TITLE.get(g, g)] = {k: (v[0] if len(v) == 1 else v) for k, v in d.items()}
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")), sum(need)


def item_key(g: str, k: str, v) -> str:
    """Key of one rendered item (group | key | value), used by the E32 D2 rarity table and the D1 item cache."""
    return f"{g}|{k}|{v}"


def render_d2(items_by_group: dict, caps: dict, count, df: dict) -> tuple[str, int]:
    """E32 defence D2 (robust rendering): each group has its own fixed token cap (`caps`, no shared fair share, so
    items added to one group cannot take budget from another group); inside a group the items are ordered by their
    document frequency in the iotfw train corpus (`df`, rare first; ties keep the original order), so common benign
    items come last and are cut first. Same json format as render()."""
    gs = [g for g in items_by_group if items_by_group[g]]
    obj, need = {}, 0
    for g in gs:
        its = sorted(items_by_group[g], key=lambda kv: df.get(item_key(g, kv[0], kv[1]), 0))
        lines = [(k, json.dumps(v, ensure_ascii=False)) for k, v in its]
        uniq = list(dict.fromkeys(ln for _, ln in lines))
        ntok = dict(zip(uniq, count(uniq))) if uniq else {}
        need += 2 + sum(ntok[ln] + 1 for _, ln in lines)
        left, d = int(caps.get(g, 0)) - 2, {}
        for k, ln in lines:
            c = ntok[ln] + 1
            if c > left:
                break
            d.setdefault(k, []).append(json.loads(ln))
            left -= c
        if d:
            obj[TITLE.get(g, g)] = {k: (v[0] if len(v) == 1 else v) for k, v in d.items()}
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")), need


def set_items(atoms: dict, names: list[str], flags=()) -> dict:
    """Items of a set of atoms, grouped by group (catalogue order), masked."""
    by_g: dict = {}
    for a in names:
        its = mask([tuple(x) for x in atoms.get(a, [])], set(flags))
        if its:
            by_g.setdefault(GROUP.get(a, a.split(".")[0][:2]), []).extend((k, v) for _, k, v in its)
    return by_g


# ---------------------------------------------------------------- build
_WANT: set = set()


def _keep(A: dict) -> dict:
    return {k: v for k, v in A.items() if k in _WANT} if _WANT else A


def _static_job(args):
    unit, corpus = args
    try:
        js = json.load(open(FEAT / "static" / f"{unit}.json"))
    except (OSError, ValueError):
        return None
    if "_fatal" in js:
        return None
    s9 = gh = br = pc = None
    for d, name in ((BRIDGE, "br"), (GHIDRA_PC, "pc")):
        if (d / f"{unit}.json").exists():
            try:
                x = json.load(open(d / f"{unit}.json"))
            except ValueError:
                x = None
            br, pc = (x, pc) if name == "br" else (br, x)
    if (S9DIR / f"{unit}.json").exists():
        s9 = json.load(open(S9DIR / f"{unit}.json"))
    if (GHIDRA / f"{unit}.json").exists():
        try:
            gh = json.load(open(GHIDRA / f"{unit}.json"))
        except ValueError:
            gh = None
    return json.dumps({"unit": unit, "corpus": corpus, "ghidra": gh is not None,
                       "atoms": _keep(static_atoms(js, s9, gh, br, pc))},
                      ensure_ascii=False)


def _network_job(args):
    stem, corpus, n9 = args
    try:
        js = json.load(open(FEAT / "network" / f"{stem}.json"))
    except (OSError, ValueError):
        return None
    if "_fatal" in js:
        return None
    return json.dumps({"unit": stem, "corpus": corpus, "n_kept": js.get("n_kept", 0),
                       "atoms": _keep(network_atoms(js, stem, n9))}, ensure_ascii=False)


def study_units(dsmall=None):
    want = load_dsmall(dsmall)
    rows = manifest_rows(want)
    sha = static_sha(rows)
    st = sorted({(sha[(r["corpus"], r["id"])], r["corpus"]) for r in rows if (r["corpus"], r["id"]) in sha})
    paired = {r["md5"] or r["id"] for r in rows if r["corpus"] == "paired"}
    net = sorted((r["stem"], r["corpus"]) for r in csv.DictReader(open(P.BUILD / "network_index.csv"))
                 if r["md5"] in paired and r["status"].endswith("ok"))
    return rows, sha, st, net


def cmd_s9(a):
    rows, sha, _, _ = study_units(a.dsmall)
    S9DIR.mkdir(parents=True, exist_ok=True)
    jobs = list({sha[(r["corpus"], r["id"])]: {"sha256": sha[(r["corpus"], r["id"])], "zip": r["zip"],
                                                 "member": r["member"]}
                 for r in rows if (r["corpus"], r["id"]) in sha and r["zip"] and r["member"]
                 and r["corpus"] != "iotmalx_unpacked"}.values())
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        st = Counter(s for _, s in ex.map(_s9_job, jobs, chunksize=16))
    print(json.dumps({"s9": dict(st), "n": len(jobs), "seconds": round(time.time() - t0)}))


def cmd_build(a):
    _, _, st, net = study_units(a.dsmall)
    if a.atoms:  # keep only these atoms (e.g. the Spec v1 atoms); no N9 text unless asked
        _WANT.update(a.atoms.split(","))
        a.no_n9 = a.no_n9 or not any(x.startswith("N9") for x in _WANT)
    if a.limit:
        st, net = st[: a.limit], net[: a.limit]
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    import multiprocessing as mp
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("fork")) as ex:  # fork: workers see _WANT
        for name, fn, jobs in (("static", _static_job, st),
                               ("network", _network_job, [(s, c, not a.no_n9) for s, c in net])):
            dst = CACHE / f"{name}.jsonl.gz"
            n = 0
            with gzip.open(f"{dst}.part", "wt") as fh:
                for line in ex.map(fn, jobs, chunksize=16):
                    if line:
                        fh.write(line + "\n")
                        n += 1
            os.replace(f"{dst}.part", dst)
            print(f"{name}: {n}/{len(jobs)} units, {time.time() - t0:.0f}s", flush=True)
    json.dump({"built": time.strftime("%Y-%m-%dT%H:%M:%S"), "dsmall": str(a.dsmall or STUDY / "dsmall.json"),
               "n9": not a.no_n9, "limit": a.limit, "atoms": sorted(_WANT) or "all",
               "static_units": len(st), "network_units": len(net)}, open(CACHE / "meta.json", "w"), indent=1)


def cmd_table(_a):
    print("| atom | view | group | source | type | cost per sample | leakage hypothesis |")
    print("|---|---|---|---|---|---|---|")
    for row in CATALOGUE:
        print("| " + " | ".join(row) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("s9", "build", "table"):
        p = sub.add_parser(n)
        p.add_argument("--dsmall", default=None)
        p.add_argument("--jobs", type=int, default=90)
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--no-n9", action="store_true")
        p.add_argument("--atoms", default="", help="comma list: keep only these atoms in the cache")
    a = ap.parse_args()
    {"s9": cmd_s9, "build": cmd_build, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
