"""Leak gate: scan release folders for private strings, sample bytes and execute bits. Run it before any upload.

    python3 -I release/leak_gate.py --patterns <private file> [--allow release/leak_allow.txt] [--exec-ok <folder>] \
        --out <report.md> [--jobs 8] <folder> ...

Checks, for every file below each folder (and inside every .tar.zst / .tar.zst.part-NN set, .gz, .zip, .npz, .pt,
.joblib member):
1. Leak patterns of the private pattern file (flag and secrets rules of release/sanitize.py): file content,
   decoded content, file and member names, symlink targets. Secret values are never printed.
2. Sample bytes: a file or tar member that starts with an ELF, pcap or pcapng magic.
3. Absolute symlink targets.
4. Execute bits on files and tar members (files of the folders given with --exec-ok may have them).
Allow list (optional): TAB-separated lines `<pattern name>  <regex on "file::member">  <reason>`. An allowed
hit is listed with its reason and does not fail the gate.
Exit code 1 when a hit is not allowed.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import re
import stat
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sanitize import Rules, expand, is_text, magic  # noqa: E402

_R: Rules | None = None


def _init(patterns):
    global _R
    _R = Rules(patterns)


def scan_blob(label: str, b: bytes, hits: list):
    """Append (kind, pattern, label, count, context) for every finding in the bytes and their decoded views."""
    mg = magic(b)
    if mg:
        hits.append(("sample-bytes", mg, label, 1, ""))
    for lab, piece in expand(label, b):
        if ":decode-error:" in lab:
            hits.append(("decode-error", lab.rsplit(":", 1)[-1], label, 1, ""))
            continue
        if lab != label and lab.endswith("::name"):
            pass
        elif lab != label and "::" in lab:
            inner = magic(piece)
            if inner:
                hits.append(("sample-bytes", inner, lab, 1, ""))
        binary = not is_text(piece)
        h = _R.scan_bytes(piece, binary=binary)
        if h:
            ctx = _R.hit_lines(piece, 3, binary=binary)
            for k, v in h.items():
                c = " | ".join(x for x in ctx if x.startswith(k + ":"))[:400] if not k.split("#")[0] in {
                    n.split("#")[0] for n, _ in _R.secrets} else "(secret value not shown)"
                hits.append(("pattern", k, lab, v, c))


def scan_name(label: str, name: str, hits: list):
    h = _R.scan_bytes(name.encode())
    for k, v in h.items():
        hits.append(("name", k, label, v, name[-200:]))


def scan_file(path: str, root: str):
    hits: list = []
    rel = os.path.relpath(path, root)
    scan_name(rel, rel, hits)
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        t = os.readlink(path)
        scan_name(rel + " -> link", t, hits)
        if os.path.isabs(t):
            hits.append(("abs-symlink", "absolute target", rel, 1, ""))
        return rel, hits, 0
    if st.st_mode & 0o111:
        hits.append(("exec-bit", oct(st.st_mode & 0o777), rel, 1, ""))
    b = Path(path).read_bytes()
    scan_blob(rel, b, hits)
    return rel, hits, len(b)


def scan_tar(parts: list[str], root: str):
    """Stream a (possibly split) tar.zst and scan every member."""
    hits: list = []
    rel = os.path.relpath(parts[0], root).replace(".part-00", ".part-*")
    for p in parts:
        st = os.stat(p)
        if st.st_mode & 0o111:
            hits.append(("exec-bit", oct(st.st_mode & 0o777), os.path.relpath(p, root), 1, ""))
    cat = subprocess.Popen(["cat", *parts], stdout=subprocess.PIPE)
    z = subprocess.Popen(["zstd", "-dc", "-q"], stdin=cat.stdout, stdout=subprocess.PIPE)
    n = nb = 0
    with tarfile.open(fileobj=z.stdout, mode="r|") as tf:
        for m in tf:
            lab = f"{rel}::{m.name}"
            scan_name(lab, m.name, hits)
            for k in ("uname", "gname"):
                v = getattr(m, k, "")
                if v:
                    scan_name(lab + f" ({k})", v, hits)
            if m.issym() or m.islnk():
                scan_name(lab + " -> link", m.linkname, hits)
                if os.path.isabs(m.linkname):
                    hits.append(("abs-symlink", "absolute target", lab, 1, ""))
                continue
            if not m.isfile():
                continue
            if m.mode & 0o111:
                hits.append(("exec-bit", oct(m.mode & 0o777), lab, 1, ""))
            b = tf.extractfile(m).read()
            n += 1
            nb += len(b)
            scan_blob(lab, b, hits)
    if z.wait() != 0 or cat.wait() != 0:
        hits.append(("decode-error", "zstd or cat failed", rel, 1, ""))
    return rel, hits, (n, nb)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patterns", required=True)
    ap.add_argument("--allow")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--exec-ok", action="append", default=[],
                    help="folder (as given) where files may have execute bits, e.g. a code repository with scripts")
    ap.add_argument("folders", nargs="+")
    a = ap.parse_args()
    t0 = time.time()
    allow = []
    if a.allow and Path(a.allow).exists():
        for ln in Path(a.allow).read_text().splitlines():
            if ln.strip() and not ln.startswith("#"):
                k, rx, why = ln.split("\t", 2)
                allow.append((k, re.compile(rx), why))
    rules = Rules(a.patterns)
    names = [n for n, _ in rules.flags] + sorted({n.split("#")[0] for n, _ in rules.secrets})
    jobs, stats = [], {}
    for folder in a.folders:
        root = str(Path(folder).resolve())
        files, tars = [], {}
        nfiles, maxdir = 0, ("", 0)
        for dp, dn, fn in os.walk(root):
            dn.sort()
            ents = fn + [d for d in dn if os.path.islink(os.path.join(dp, d))]
            if len(ents) > maxdir[1]:
                maxdir = (os.path.relpath(dp, root), len(ents))
            for f in ents:
                p = os.path.join(dp, f)
                nfiles += 1
                m = re.match(r"(.*\.tar\.zst)(\.part-\d+)?$", p)
                if m and not os.path.islink(p):
                    tars.setdefault(m.group(1), []).append(p)
                    files.append(p)  # names, mode and magic of the part itself
                else:
                    files.append(p)
        stats[folder] = {"files": nfiles, "max_files_in_one_dir": maxdir, "tars": len(tars)}
        jobs += [("tar", sorted(v), root, folder) for v in tars.values()]
        jobs += [("file", p, root, folder) for p in files]
    res = []
    with cf.ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.patterns,)) as ex:
        futs = {}
        for kind, x, root, folder in sorted(jobs, key=lambda j: j[0] != "tar"):
            if kind == "tar":
                futs[ex.submit(scan_tar, x, root)] = (kind, folder)
            elif x.endswith(".tar.zst") or re.search(r"\.tar\.zst\.part-\d+$", x):
                futs[ex.submit(_shallow, x, root)] = (kind, folder)
            else:
                futs[ex.submit(scan_file, x, root)] = (kind, folder)
        for f in cf.as_completed(futs):
            kind, folder = futs[f]
            rel, hits, size = f.result()
            if folder in a.exec_ok and kind == "file":
                hits = [h for h in hits if h[0] != "exec-bit"]
            res.append((folder, kind, rel, hits, size))
    # ---- report
    counts, rows, bad = Counter(), [], 0
    n_members = sum(s[0] for _, k, _, _, s in res if k == "tar")
    for folder, kind, rel, hits, _ in res:
        for (hk, pat, lab, cnt, ctx) in hits:
            counts[(hk, pat.split("#")[0] if hk == "pattern" else pat)] += cnt
            why = next((w for k, rx, w in allow if k in (pat.split("#")[0], hk) and rx.search(lab)), None)
            if why is None:
                bad += 1
            rows.append((Path(folder).name, hk, pat, lab, cnt, ctx, why or "NOT ALLOWED"))
    L = ["# Leak gate report", "",
         f"- date: {time.strftime('%Y-%m-%d %H:%M')}; run time {time.time() - t0:.0f} s",
         "- folders: " + ", ".join(f"`{Path(f).name}` ({s['files']} files, {s['tars']} tar sets, largest dir "
                                    f"`{s['max_files_in_one_dir'][0]}` with {s['max_files_in_one_dir'][1]} entries)"
                                    for f, s in stats.items()),
         f"- tar members scanned: {n_members}",
         f"- result: **{'PASS' if bad == 0 else 'FAIL'}** ({bad} hits not allowed, "
         f"{sum(1 for r in rows if r[6] != 'NOT ALLOWED')} allowed)", "",
         "## Counts per pattern (all hits, allowed and not allowed)", "", "| kind | pattern | hits |", "|---|---|---|"]
    for n in names:
        L.append(f"| pattern | {n} | {counts.get(('pattern', n), 0)} |")
    for (hk, pat), c in sorted(counts.items()):
        if hk != "pattern":
            L.append(f"| {hk} | {pat} | {c} |")
    for hk in ("sample-bytes", "exec-bit", "abs-symlink", "name", "decode-error"):
        if not any(k == hk for k, _ in counts):
            L.append(f"| {hk} | (any) | 0 |")
    L += ["", "## Every remaining hit", "", "| folder | kind | pattern | file::member | n | context | reason |",
          "|---|---|---|---|---|---|---|"]
    esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    for r in sorted(rows, key=lambda r: (r[6] != "NOT ALLOWED", r[0], r[3])):
        L.append("| " + " | ".join(esc(x) for x in r) + " |")
    if not rows:
        L.append("| — | — | — | — | 0 | — | no hit |")
    Path(a.out).write_text("\n".join(L) + "\n")
    print(f"leak gate: {'PASS' if bad == 0 else 'FAIL'}; {len(rows)} hits ({bad} not allowed); "
          f"{n_members} tar members; report {a.out}")
    sys.exit(1 if bad else 0)


def _shallow(path: str, root: str):
    """Name, mode and first bytes of a tar part (its members are scanned by scan_tar)."""
    hits: list = []
    rel = os.path.relpath(path, root)
    scan_name(rel, rel, hits)
    st = os.stat(path)
    if st.st_mode & 0o111:
        hits.append(("exec-bit", oct(st.st_mode & 0o777), rel, 1, ""))
    with open(path, "rb") as fh:
        mg = magic(fh.read(8))
    if mg:
        hits.append(("sample-bytes", mg, rel, 1, ""))
    return rel, hits, st.st_size


if __name__ == "__main__":
    main()
