"""T6 component and feature ablations (E3, E20, E22, E26; RQ1 confirm) on S-rand v2 test, val-chosen models.

Also writes extra/ablation_full (with 95 % CI) and returns the data for F9."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import (CLF, DET_CLF, SRAND, X0, agg_json, cell, fmt, get, group, metrics, msci,  # noqa: E402
                               rp, table)

CFG = [("full jina v3", None, 5), ("X0 frozen jina", "x0", 1), ("X1 L_sp only", "x1", 3), ("X2 no L_neg", "x2", 3),
       ("X3 no L_fam", "x3", 3), ("X4a no (s,s) pairs", "x4a", 3), ("X4b no (p,p) pairs", "x4b", 3),
       ("X5 no false-negative mask", "x5", 3), ("X8 no view prefix", "x8", 3), ("X7 hashed-token MLP", "x7hm", 3),
       ("L leaky (no masks)", "leaky", 3), ("M1 more toolchain masks", "m1", 3), ("N-h header-only network", "nh", 3),
       ("N-p protocol-only network", "np", 3), ("drop S1 header", "drop-s1", 1), ("drop S3 strings", "drop-s3", 1),
       ("drop S4 imports", "drop-s4", 1), ("drop SB bridge atoms", "drop-sb", 1), ("drop N2 endpoints", "drop-n2", 1),
       ("drop N3 mix", "drop-n3", 1)]
COLS = [("D-ss F1", "D-ss", "F1", DET_CLF, None), ("D-ps F1", "D-ps", "F1", None, "proto-q100"),
        ("F-ss", "F-ss@fam3", "macroF1", CLF, None), ("F-pp", "F-pp@fam3", "macroF1", CLF, None),
        ("F-sp", "F-sp@fam3", "macroF1", CLF, None), ("F-ps", "F-ps@fam3", "macroF1", CLF, None),
        ("R s→p", "R", "s2p", None, None), ("R p→s", "R", "p2s", None, None)]


def runs_of(cid):
    if cid is None:
        return [rp(r) for r in SRAND], agg_json("f-srand-jv3")
    if cid == "x0":
        return [rp(X0)], agg_json("f2-x0")
    return group(f"xv-f-srand-{cid}", range(3)), agg_json(f"f2-{cid}")


def values(runs, agg, col):
    _, task, met, models, fixed = col
    if task == "R":
        a = (agg or {}).get(f"R|{met}|same_isa|MRR")
        vals = a["seeds"] if a else [get(metrics(str(r)), "R", f"{met}|same_isa", "MRR") for r in runs]
        m, s, c, n = msci(vals)
        return m, s, (tuple(a["ci95"]) if a else c), n, ""
    if models is None and fixed is None:
        models = CLF
    txt, model, m, vals = cell(runs, task, met, models or [], agg, fixed=fixed)
    mm, s, c, n = msci(vals)
    a = (agg or {}).get(f"{task}|{model}|{met}")
    return mm, s, (tuple(a["ci95"]) if a else c), n, model


def build():
    data = {}
    for label, cid, _ in CFG:
        runs, agg = runs_of(cid)
        if not runs:
            continue
        data[label] = {"n": len(runs), "runs": [r.name for r in runs],
                       "cols": {c[0]: values(runs, agg, c) for c in COLS}}
    return data


def x4a_note(data, ref):
    x = data.get("X4a no (s,s) pairs")
    if not x:
        return ""
    parts = []
    for c in ("F-ps", "F-pp", "F-sp"):
        m, sd, ci, n, _ = x["cols"][c]
        m0, sd0, ci0, *_ = ref[c]
        parts.append(f"{c} {m:.3f}±{sd:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] vs {m0:.3f}±{sd0:.3f} [{ci0[0]:.3f}, {ci0[1]:.3f}]")
    return (" X4a (no (s,s) pairs, 3 seeds) vs the full model (5 seeds): " + "; ".join(parts) + ". X4a is higher on "
            "F-ps and F-pp, but the CIs overlap and |Δ| is within about 2 seed SD; the planned recipe stays (the test "
            "set is not used for a new choice).")


def main():
    data = build()
    ref = data["full jina v3"]["cols"]
    header = ["config (seeds)"] + [c[0] for c in COLS]
    rows, rows_ci = [], []
    for label, d in data.items():
        r, rc = [f"{label} ({d['n']})"], [f"{label} ({d['n']})"]
        for c in COLS:
            m, s, ci, n, model = d["cols"][c[0]]
            if m is None:
                r.append("–")
                rc.append("–")
                continue
            if label == "full jina v3":
                r.append(fmt(m, s, None, 3, n))
            else:
                dm = m - ref[c[0]][0]
                sd = max(ref[c[0]][1] or 0, s or 0)
                flag = "*" if abs(dm) > 2 * sd and abs(dm) > 0.005 else ""
                r.append(f"{m:.3f} ({dm:+.3f}){flag}")
            rc.append(fmt(m, s, ci, 3, n) + (f" {model}" if model else ""))
        rows.append(r)
        rows_ci.append(rc)
        if label in ("full jina v3", "X7 hashed-token MLP", "N-p protocol-only network"):
            rows.append(["--"])
            rows_ci.append(["--"])
    notes = ("S-rand v2 test. Ablations: 3 seeds; X0 and the group drops: 1 run. Cell: mean (Δ vs the full model); "
             "* = |Δ| > 2 × the larger seed SD and > 0.005. Downstream models chosen on val (mean over seeds); D-ps "
             "uses the pcap-only threshold proto-q100. F-xy = fam3 macro-F1; R = same-ISA MRR. "
             + x4a_note(data, ref))
    table("t6_ablation", header, rows, wide=True,
          caption="Component, mask and feature-group ablations (test, val-chosen downstream models).", notes=notes)
    table("ablation_full", header, rows_ci, wide=True, sub="extra",
          caption="Ablations with mean ± SD over seeds, 95 % CI (bootstrap by group; t interval for R without "
                  "bootstrap) and the val-chosen downstream model.", notes=notes)
    return data


if __name__ == "__main__":
    main()
