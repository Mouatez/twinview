"""S8 probe: Ghidra pseudo-C for a small sample (cost check only, not used as a feature group yet).

Runs Ghidra headless (nixpkgs ghidra) per binary: import + auto-analysis + DumpDecomp.java
(entry + top-N functions by size). Records wall time per sample. Static analysis only.

    python -I src/feas/ghidra_probe.py --manifest data/subset/manifest.csv --bin-root data/bin \
        --ghidra <ghidra store path> --out data/features/ghidra --n 300 --jobs 30
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def one(args):
    h, src, out, ghidra, topn, timeout = args
    dst = os.path.join(out, h + ".jsonl")
    if os.path.exists(dst):
        return h, "skip", 0.0
    tmp = tempfile.mkdtemp(prefix="gh_")
    t = time.perf_counter()
    cmd = [os.path.join(ghidra, "lib/ghidra/support/analyzeHeadless"), tmp, "p", "-import", src,
           "-scriptPath", str(HERE / "ghidra"), "-postScript", "DumpDecomp.java", dst + ".tmp", str(topn), "30",
           "-deleteProject", "-analysisTimeoutPerFile", str(timeout), "-max-cpu", "1"]
    env = dict(os.environ, _JAVA_OPTIONS="-Xmx2g")
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout + 300, env=env)
        st = "ok" if p.returncode == 0 and os.path.exists(dst + ".tmp") else f"rc{p.returncode}"
    except subprocess.TimeoutExpired:
        st = "timeout"
    dt = time.perf_counter() - t
    shutil.rmtree(tmp, ignore_errors=True)
    if os.path.exists(dst + ".tmp"):
        os.replace(dst + ".tmp", dst)
    with open(os.path.join(out, "_times.csv"), "a") as fh:
        fh.write(f"{h},{st},{dt:.1f}\n")
    return h, st, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--bin-root", required=True)
    ap.add_argument("--ghidra", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--topn", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--jobs", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(a.manifest)))
    rng = random.Random(0)
    per = a.n // 3
    pick = []
    for c in ("paired", "static", "benign"):
        rs = sorted((r for r in rows if r["corpus"] == c), key=lambda r: r["hash"])
        pick += rng.sample(rs, per)
    jobs = [(r["hash"], os.path.join(a.bin_root, r["corpus"], r["hash"]), a.out, a.ghidra, a.topn, a.timeout)
            for r in pick]
    st = Counter()
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for h, s, dt in ex.map(one, jobs):
            st[s] += 1
    print(json.dumps({"n": len(jobs), "status": st, "wall_s": round(time.time() - t0)}))


if __name__ == "__main__":
    main()
