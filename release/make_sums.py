"""Write SHA256SUMS for a release folder; optionally refresh the per-file size and sha256 of a MANIFEST.json.

    python3 -I release/make_sums.py <dir> [--manifest <MANIFEST.json under dir>] [--exclude <glob> ...]

1. SHA256SUMS: one line per file below <dir> (sorted, `sha256  relative path`), without SHA256SUMS itself.
2. --manifest: every JSON object with the keys "rel", "size" and "sha256" gets the size and sha256 of
   <dir>/<rel> (the sanitized file). Use it after the sanitizer changed text files of a figure-data bundle.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
from pathlib import Path


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--manifest")
    ap.add_argument("--exclude", action="append", default=[])
    a = ap.parse_args()
    root = a.dir
    cache: dict[str, tuple[int, str]] = {}

    def info(rel: str):
        if rel not in cache:
            p = root / rel
            cache[rel] = (p.stat().st_size, sha(p))
        return cache[rel]

    if a.manifest:
        mp = root / a.manifest
        m = json.loads(mp.read_text())
        n = 0

        def walk(o):
            nonlocal n
            if isinstance(o, dict):
                if {"rel", "size", "sha256"} <= set(o) and (root / o["rel"]).is_file():
                    o["size"], o["sha256"] = info(o["rel"])
                    n += 1
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(m)
        if "bytes" in m and "n_files" in m:
            rels = {r for r in cache}
            m["bytes"] = sum(cache[r][0] for r in rels)
        mp.write_text(json.dumps(m, indent=1) + "\n")
        print(f"manifest: {n} entries refreshed")
    lines = []
    for dp, dn, fn in os.walk(root):
        dn.sort()
        for f in sorted(fn):
            p = Path(dp) / f
            rel = str(p.relative_to(root))
            if rel == "SHA256SUMS" or p.is_symlink() or any(fnmatch.fnmatch(rel, g) for g in a.exclude):
                continue
            lines.append(f"{info(rel)[1]}  {rel}")
    (root / "SHA256SUMS").write_text("\n".join(sorted(lines, key=lambda s: s[66:])) + "\n")
    os.chmod(root / "SHA256SUMS", 0o644)
    print(f"SHA256SUMS: {len(lines)} files")


if __name__ == "__main__":
    main()
