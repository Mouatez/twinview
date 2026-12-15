"""Write MANIFEST.json of a release folder (every file except MANIFEST.json and SHA256SUMS, with size and sha256)
and the root SHA256SUMS (the same files plus MANIFEST.json).

    python3 -I release/repo_manifest.py <dir>
Sums are reused from the SHA256SUMS of sub folders and from the old MANIFEST.json for files older than
these files; all other sums are computed.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

SKIP = {"MANIFEST.json", "SHA256SUMS"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def known(root):
    out = {}
    for s in root.rglob("SHA256SUMS"):
        if s.parent == root:
            continue
        t = s.stat().st_mtime
        for line in s.read_text().splitlines():
            h, _, rel = line.partition("  ")
            p = s.parent / rel
            if p.is_file() and p.stat().st_mtime <= t:
                out[p] = h
    return out


def main(d):
    root = Path(d).resolve()
    k = known(root)
    old = root / "MANIFEST.json"
    if old.exists():  # reuse the sums of files that did not change since the last MANIFEST.json
        t = old.stat().st_mtime
        for f in json.loads(old.read_text()).get("files", []):
            p = root / f["rel"]
            if p not in k and p.is_file() and p.stat().st_size == f["size"] and p.stat().st_mtime < t:
                k[p] = f["sha256"]
    files = []
    for dp, dns, fns in os.walk(root):
        dns.sort()
        for fn in sorted(fns):
            p = Path(dp) / fn
            rel = p.relative_to(root).as_posix()
            if rel in SKIP:
                continue
            files.append({"rel": rel, "size": p.stat().st_size, "sha256": k.get(p) or sha(p)})
    m = {"name": root.name, "n_files": len(files), "total_bytes": sum(f["size"] for f in files), "files": files}
    (root / "MANIFEST.json").write_text(json.dumps(m, indent=1) + "\n")
    lines = [f"{f['sha256']}  {f['rel']}" for f in files] + [f"{sha(root / 'MANIFEST.json')}  MANIFEST.json"]
    (root / "SHA256SUMS").write_text("\n".join(sorted(lines, key=lambda x: x[66:])) + "\n")
    print(f"MANIFEST.json: {len(files)} files, {m['total_bytes']} bytes; SHA256SUMS: {len(lines)} lines")


if __name__ == "__main__":
    main(sys.argv[1])
