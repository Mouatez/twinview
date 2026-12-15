"""F5 summary over seeds: mean, SD and n of every numeric metric of the F3/F5 inference passes of a run group.

    python -I src/full/f5_agg.py --name f-srand-jv3 <run dir> ... [--out <json>] [--keys E11/lr/AUROC ...]

Sources per run (the newest sub dir that has the key):
  xeval*/metrics.json      keys E11, E12, E13, E14
  xcross-msrc*/metrics.json, xcross-2122*/metrics.json   E16 (prefix "E16-msrc", "E16-2122")
  cluster*/metrics.json    E5/E6/E29 (prefix "cluster"; E29 from the newest dir that has it)
  explain/summary.json     E27 (prefix "E27")
Every numeric leaf becomes one row "<prefix>/<path>"; lists (draw values, shot ids, matrices) are skipped.
Output JSON: {"runs": [...], "sources": {run: {prefix: dir}}, "metrics": {key: {"mean", "sd", "n"}}}.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def flat(d, pre=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from flat(v, f"{pre}/{k}" if pre else str(k))
    elif isinstance(d, (int, float)) and not isinstance(d, bool) and d is not None and np.isfinite(d):
        yield pre, float(d)


def newest(run: Path, pat: str, key: str | None = None):
    ds = sorted(run.glob(pat), key=lambda p: (len(p.parent.name), p.parent.name))
    for p in reversed(ds):
        if key is None:
            return p
        M = json.load(open(p))
        if key in M:
            return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--keys", nargs="*", default=[], help="print these keys (prefix match)")
    a = ap.parse_args()
    vals = defaultdict(list)
    src = {}
    for r in map(Path, a.runs):
        src[r.name] = {}
        for prefix, pat, key in [(e, "xeval*/metrics.json", e) for e in ("E11", "E12", "E13", "E14")] + [
                ("E16-msrc", "xcross-msrc*/metrics.json", None), ("E16-2122", "xcross-2122*/metrics.json", None),
                ("cluster", "cluster*/metrics.json", None), ("E29", "cluster*/metrics.json", "E29"),
                ("E27", "explain/summary.json", None)]:
            p = newest(r, pat, key)
            if p is None:
                continue
            M = json.load(open(p))
            if key:
                M = M[key]
            src[r.name][prefix] = str(p.parent)
            for k, v in flat(M, prefix):
                vals[k].append(v)
    out = {"name": a.name, "runs": [str(r) for r in a.runs], "sources": src,
           "metrics": {k: {"mean": round(float(np.mean(v)), 6), "sd": round(float(np.std(v, ddof=1)), 6) if len(v) > 1 else 0.0,
                           "n": len(v)} for k, v in sorted(vals.items())}}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    for k, v in out["metrics"].items():
        if any(k.startswith(x) for x in a.keys):
            print(f"{k}\t{v['mean']:.4f}\t{v['sd']:.4f}\t{v['n']}")
    print(f"{len(out['metrics'])} keys, {len(a.runs)} runs")


if __name__ == "__main__":
    main()
