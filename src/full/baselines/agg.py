"""F4 baseline summary: mean and SD over seeds of the headline metrics of baseline run dirs.

    python -I src/full/baselines/agg.py 'runs/*-bl-f-srand-trees-notool-s*' ['runs/*-bl-f-srand-cca-hc-s*' ...] \
        [--out runs/<date>-bl-agg-<name>.json]

A pattern groups the runs of one baseline (one run per seed; the newest run per name counts). Metrics come from
<run>/metrics.json (trees.py, cnn.py) or from the newest <run>/xeval*/metrics.json (cca.py runs after xeval.py).
Headline rows: D-ss F1 / AUROC / TPR@1%FPR, D-ss-paired AUROC, F-ss / F-ss-paired / F-pp / F-sp / F-ps macro-F1
(fam5 and fam3), R s2p and p2s MRR (same-ISA and full gallery) and the L3 string match on the same queries.
Output: a markdown table on stdout; --out also writes the JSON (pattern -> metric -> model -> mean, sd, n, runs).
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np


def metrics_of(run: Path) -> dict | None:
    xs = sorted(run.glob("xeval*/metrics.json"), key=lambda p: (len(p.parent.name), p.parent.name))
    p = xs[-1] if xs else run / "metrics.json"
    return json.load(open(p)) if p.exists() else None


def rows(M: dict) -> dict:
    """{(metric, model): value}."""
    out = {}
    for task in ("D-ss", "D-ss-paired"):
        for m, v in (M.get(task) or {}).items():
            for k in ("F1", "AUROC", "TPR@1%FPR"):
                out[(f"{task} {k}", m)] = v.get(k)
    for task, per in M.items():
        if task.startswith("F-") and (task.split("@")[0] in ("F-ss", "F-ss-paired", "F-pp", "F-sp", "F-ps")) \
                and task.split("@")[-1] in (task, "fam3"):
            for m, v in per.items():
                out[(f"{task} macroF1", m)] = v.get("macroF1")
    for k, v in (M.get("R") or {}).items():
        if k == "L3":
            for kk, vv in v.items():
                if isinstance(vv, dict):
                    out[(f"R {kk} MRR", "L3")] = vv.get("MRR")
        elif isinstance(v, dict):
            out[(f"R {k} MRR", "emb")] = v.get("MRR")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {}
    for pat in a.patterns:
        runs = {}
        for d in sorted(glob.glob(pat)):
            name = re.sub(r"^\d{4}-\d\d-\d\d-\d{4}-bl-", "", Path(d).name)
            runs[name] = Path(d)  # newest per name (sorted by date prefix)
        vals: dict = {}
        used = []
        for name, d in sorted(runs.items()):
            M = metrics_of(d)
            if M is None:
                continue
            used.append(str(d))
            for k, v in rows(M).items():
                if v is not None:
                    vals.setdefault(k, []).append(v)
        res[pat] = {"runs": used, "metrics": {f"{k[0]} :: {k[1]}": {"mean": round(float(np.mean(v)), 4),
                                                                  "sd": round(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 4),
                                                                  "n": len(v)} for k, v in sorted(vals.items())}}
        print(f"\n### {pat} ({len(used)} runs)\n\n| metric | model | mean | SD | n |\n|---|---|---:|---:|---:|")
        for k, s in res[pat]["metrics"].items():
            met, mod = k.split(" :: ", 1)
            print(f"| {met} | {mod} | {s['mean']:.4f} | {s['sd']:.4f} | {s['n']} |")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
