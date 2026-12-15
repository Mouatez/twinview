"""Copy a tree (or single files) into a release folder, sanitized: text and .gz rewritten, binaries scanned.

    python3 -I release/stage_tree.py --patterns <private file> --src <dir or file> --dst <dir or file> \
        [--report <json>] [--jobs 16] [--exclude <glob> ...]

Rules (same as release/pack_outputs.py):
1. Text files and .gz files: rewritten by the rules of release/sanitize.py.
2. Binary files: copied as they are, after a scan. A binary file with a leak-pattern hit is NOT copied.
3. Files that start with an ELF or pcap magic, raw VirusTotal reports, byte/packet tensors, Python caches: not copied.
4. Symlinks: not copied (reported).
5. Mode of each new file: 0644. Paths with a private string are renamed by the rules.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import fnmatch
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sanitize import Rules, expand, is_text, magic, rewrite  # noqa: E402

RESTRICTED = {"static_hc_bytes.npy", "net_flow_pkt.npy"}
_R = None


def _init(patterns):
    global _R
    _R = Rules(patterns)


def one(src: str, dst: str, root: str):
    name = Path(src).name
    if os.path.islink(src):
        return src, "skip: symlink"
    if name in RESTRICTED or name.endswith(".pyc") or "__pycache__" in src:
        return src, "skip: restricted tensor or python cache"
    b = Path(src).read_bytes()
    mg = magic(b)
    if mg:
        return src, f"skip: magic {mg}"
    if name.endswith(".json") and b'"last_analysis_results"' in b[:2_000_000]:
        return src, "skip: raw VirusTotal report"
    nb, act = rewrite(_R, name, b)
    if act == "scan-only":
        hits = {}
        for _lab, piece in expand(src, b):
            for k, v in _R.scan_bytes(piece, binary=not is_text(piece)).items():
                hits[k] = hits.get(k, 0) + v
        if hits:
            return src, f"skip: binary leak hits {sorted(hits)}"
    d = Path(root) / _R.name(os.path.relpath(dst, root))  # rename only below the destination root
    d.parent.mkdir(parents=True, exist_ok=True)
    if d.exists():
        d.unlink()
    d.write_bytes(nb)
    os.chmod(d, 0o644)
    return src, act


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patterns", required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--exclude", action="append", default=[])
    a = ap.parse_args()
    pairs = []
    if a.src.is_file():
        pairs.append((str(a.src), str(a.dst), str(a.dst.parent)))
    else:
        for dp, dn, fn in os.walk(a.src):
            dn.sort()
            for f in sorted(fn) + [x for x in dn if os.path.islink(os.path.join(dp, x))]:
                p = Path(dp) / f
                rel = p.relative_to(a.src)
                if any(fnmatch.fnmatch(str(rel), g) for g in a.exclude):
                    continue
                pairs.append((str(p), str(a.dst / rel), str(a.dst)))
    out = {}
    with cf.ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.patterns,)) as ex:
        for src, act in ex.map(one, *zip(*pairs), chunksize=8):
            out[src] = act
    acts = {}
    for v in out.values():
        k = v.split(":")[0] if v.startswith("skip") else v
        acts[k] = acts.get(k, 0) + 1
    skipped = {k: v for k, v in out.items() if v.startswith("skip")}
    print(json.dumps({"src_name": a.src.name, "dst": a.dst.name, "counts": acts, "n_skipped": len(skipped)}))
    for k, v in skipped.items():
        print("  ", v, "<-", Path(k).name)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps({"counts": acts, "skipped": skipped}, indent=1))


if __name__ == "__main__":
    main()
