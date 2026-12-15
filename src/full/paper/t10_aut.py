"""T10 time drift AUT (E30): the TESSERACT area under time per metric and retrain strategy, mean +- SD over 3
seeds. Reads docs/full/full/e30.json (drift/agg.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import AGG_DOC, fmt, missing, table  # noqa: E402

METRICS = ["D-ss recall@FPR1", "D-ss AUROC", "F-ss", "F-ps", "F-pp", "R"]
STRAT = ["T0", "T1", "T2", "T3"]
STRAT_LAB = {"T0": "T0 no retrain", "T1": "T1 head-only", "T2": "T2 incremental", "T3": "T3 full retrain"}


def main():
    f = AGG_DOC / "e30.json"
    if not f.exists():
        return missing("t10_aut", "docs/full/full/e30.json not built (drift/agg.py)")
    E = json.load(open(f))
    rows = []
    for m in METRICS:
        row = [m]
        for st in STRAT:
            c = (E["aut"].get(m) or {}).get(st) or {}
            ci = (E.get("aut_ci", {}).get(m) or {}).get(st)
            row.append(fmt(c.get("mean"), c.get("sd"), ci, 3, c.get("n_seed")) if c.get("mean") is not None else "–")
        rows.append(row)
    if E.get("gpu_h"):
        rows.append(["GPU-h (train + embed)"] + [f"{E['gpu_h'].get(st, 0):.1f}" for st in STRAT])
    tw = ", ".join(E["window_dates"][w][0][:7] for w in E["test_windows"])
    note = (f"AUT (area under time, TESSERACT) over the test windows {tw}. Mean $\\pm$ SD over "
            f"{len(E['seeds'])} seeds. T0 = the first-cut model on every window; T3 = the model retrained at each "
            "window cut. Higher is better. [ ] = 95 % CI of the seed-mean AUT, paired bootstrap of the nd_groups "
            "within each test window. GPU-h of T0 is the first-cut T3 runs (also counted in T3).")
    if E.get("missing"):
        note += f" Missing runs: {len(E['missing'])}."
    table("t10_aut", ["metric"] + [STRAT_LAB[s] for s in STRAT], rows,
          "E30 time drift: AUT per metric and retrain strategy.", note)


if __name__ == "__main__":
    main()
