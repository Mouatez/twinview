"""Headline table of xagg results (CPU, reads agg.json only; no new numbers).

    python -I src/full/xhead.py [--ref <agg.json>] [--sd2] label=<agg.json or xagg run dir> ...

Rows: D-ss F1, D-ps proto-q100 F1 and AUROC, D-ps+ F1, F-ss/F-sp/F-ps/F-pp fam2 and fam3 (macro-F1), R MRR s2p and
p2s. Cell: mean ± SD [95 % CI] of the best model of the mode on the mean (clf: lr, mlp, lgbm, cproto; knn: k1, k5,
k10, kb5, kb10; the choice is on test, so it is optimistic, as in contrastive.md), with the model name.
--ref: one more column per group with the delta of the mean against the reference (same model choice rule).
--sd2: with --ref, mark a cell "*" when |delta| > 2 SD of the reference and > 0.0015 (rounding) (F1 exit check).
Output: markdown on stdout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CLF = ("lr", "mlp", "lgbm", "cproto")
KNN = ("k1", "k5", "k10", "kb5", "kb10")
ROWS = [("D-ss F1", "D-ss", "F1", "both"), ("D-ss F1, shared ISAs", "D-ss-sharedISA", "F1", "both"),
        ("D-ps F1 proto-q100", "D-ps", "F1", "q100"), ("D-ps AUROC proto-q100", "D-ps", "AUROC", "q100"),
        ("D-ps+ F1", "D-ps+", "F1", "both")]
for t in ("F-ss", "F-sp", "F-ps", "F-pp"):
    for ls in ("fam2", "fam3"):
        ROWS.append((f"{t} {ls}", f"{t}@{ls}", "macroF1", "both"))
ROWS += [("R MRR s→p", "R", "s2p", "R"), ("R MRR p→s", "R", "p2s", "R")]


def load(p: str) -> dict:
    q = Path(p)
    if q.is_dir():
        q = q / "agg.json"
    return json.load(open(q))["metrics"]


def best(m: dict, task: str, metric: str, models) -> tuple:
    c = [(m[k]["mean"], mod, m[k]) for mod in models if (k := f"{task}|{mod}|{metric}") in m]
    return max(c, key=lambda x: x[0]) if c else None


def cells(m: dict, task: str, metric: str, mode: str) -> dict:
    if mode == "q100":
        k = f"{task}|proto-q100|{metric}"
        return {"": (m[k]["mean"], "proto-q100", m[k])} if k in m else {}
    if mode == "R":
        k = f"R|{metric}|same_isa|MRR"
        return {"": (m[k]["mean"], "", m[k])} if k in m else {}
    out = {}
    for name, models in (("clf", CLF), ("knn", KNN)):
        b = best(m, task, metric, models)
        if b:
            out[name] = b
    return out


def fmt(x, sd2_ref=None) -> str:
    mean, mod, v = x
    s = f"{mean:.3f}±{v.get('sd', 0):.3f}"
    if v.get("ci95"):
        s += f" [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"
    return s + (f" {mod}" if mod else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="+", help="label=<agg.json or agg run dir>")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--sd2", action="store_true")
    a = ap.parse_args()
    G = [(g.split("=", 1)[0], load(g.split("=", 1)[1])) for g in a.groups]
    ref = load(a.ref) if a.ref else None
    head = ["task", "mode"]
    for lab, _ in G:
        head += [lab] + (["Δ ref"] if ref else [])
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for title, task, metric, mode in ROWS:
        per = [cells(m, task, metric, mode) for _, m in G]
        rc = cells(ref, task, metric, mode) if ref else {}
        modes = sorted({k for p in per for k in p}, key=lambda k: ("clf", "knn", "").index(k))
        for md in modes:
            row = [title, md or "–"]
            for p in per:
                x = p.get(md)
                row.append(fmt(x) if x else "–")
                if ref:
                    r = rc.get(md)
                    if x and r:
                        d = x[0] - r[0]
                        flag = "*" if a.sd2 and abs(d) > max(2 * r[2].get("sd", 0), 0.0015) else ""
                        row.append(f"{d:+.3f}{flag}")
                    else:
                        row.append("–")
            print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
