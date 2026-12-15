"""Paired bootstrap between two runs (B minus A) from their scores.npz (written by evaluate.py).

The two runs must share the queries / test samples (same data and split); only common ids are used.
For each metric: delta of the point estimates, and a 95% percentile CI over --n resamples
of the common ids (the same resample for both runs). "sig" = the CI excludes 0.

Metrics: retrieval MRR and R@1/5/10 (per query), detection AUROC (per sample),
family / label-transfer macro-F1 and accuracy (per sample).
Run:  $PY src/feas/compare.py RUN_A RUN_B [--part test] [--n 2000] [--out cmp.json]
"""
import argparse
import json
import os
import sys

import numpy as np


def load(run):
    z = np.load(os.path.join(run, "scores.npz"))
    return {k: z[k] for k in z.files}


def groups(sc, part):
    """{(task, name): {field: array}} for one part."""
    out = {}
    for k, v in sc.items():
        p, task, name, field = k.split("__")
        if p == part:
            out.setdefault((task, name), {})[field] = v
    return out


def align(ga, gb):
    ia = {x: i for i, x in enumerate(ga["ids"])}
    ib = {x: i for i, x in enumerate(gb["ids"])}
    common = [x for x in ga["ids"] if x in ib]
    return np.array([ia[x] for x in common]), np.array([ib[x] for x in common])


def stat_fns(task):
    from sklearn.metrics import f1_score, roc_auc_score
    if task == "ret":
        def mk(k):
            return lambda g, idx: float((g["rank"][idx] <= k).mean())
        return {"MRR": lambda g, idx: float((1.0 / g["rank"][idx]).mean()), "R@1": mk(1), "R@5": mk(5),
                "R@10": mk(10)}
    if task == "det" or task.startswith("unk_"):
        def auc(g, idx):
            y = g["y"][idx]
            return float(roc_auc_score(y, g["score"][idx])) if len(set(y.tolist())) == 2 else float("nan")
        return {"AUROC": auc}
    return {"macroF1": lambda g, idx: float(f1_score(g["y"][idx], g["pred"][idx], average="macro",
                                                      zero_division=0)),
            "acc": lambda g, idx: float((g["y"][idx] == g["pred"][idx]).mean())}


def compare(run_a, run_b, part="test", n=2000, seed=0, keep=None, only=None):
    """keep: optional predicate on a sample id (subset, for example one arch); only: optional set of
    "task/name" keys to compute."""
    A, B = groups(load(run_a), part), groups(load(run_b), part)
    rng = np.random.default_rng(seed)
    out = {}
    for key in sorted(set(A) & set(B)):
        task, name = key
        if only is not None and f"{task}/{name}" not in only:
            continue
        ga, gb = A[key], B[key]
        need = {"ret": {"rank"}, "det": {"y", "score"}}.get("det" if task.startswith("unk_") else task, {"y", "pred"})
        if not need <= set(ga) or not need <= set(gb):
            continue  # e.g. label-transfer coverage scores (no y)
        if keep is not None:
            ga = {k: v[np.array([bool(keep(str(x))) for x in ga["ids"]])] for k, v in ga.items()}
            gb = {k: v[np.array([bool(keep(str(x))) for x in gb["ids"]])] for k, v in gb.items()}
        if task == "ret":  # drop queries without a positive
            ga = {k: v[ga["rank"] > 0] for k, v in ga.items()}
            gb = {k: v[gb["rank"] > 0] for k, v in gb.items()}
        ia, ib = align(ga, gb)
        if len(ia) < 2:
            continue
        for mname, fn in stat_fns(task).items():
            a0, b0 = fn(ga, ia), fn(gb, ib)
            deltas = []
            for _ in range(n):
                r = rng.integers(0, len(ia), len(ia))
                deltas.append(fn(gb, ib[r]) - fn(ga, ia[r]))
            d = np.array(deltas)
            d = d[np.isfinite(d)]
            lo, hi = (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if len(d) else (None, None)
            out[f"{task}/{name}/{mname}"] = {"n": int(len(ia)), "A": a0, "B": b0, "delta": b0 - a0,
                                             "ci95": [lo, hi],
                                             "sig": bool(lo is not None and (lo > 0 or hi < 0))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--part", default="test")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="JSON output (default: stdout table only)")
    a = ap.parse_args()
    res = compare(a.run_a, a.run_b, a.part, a.n, a.seed)
    print(f"A = {os.path.basename(os.path.normpath(a.run_a))}\nB = {os.path.basename(os.path.normpath(a.run_b))}")
    print(f"{'metric':45s} {'n':>5s} {'A':>7s} {'B':>7s} {'B-A':>7s}  95% CI")
    for k, v in res.items():
        lo, hi = v["ci95"]
        ci = f"[{lo:+.3f}, {hi:+.3f}]" if lo is not None else "n/a"
        print(f"{k:45s} {v['n']:5d} {v['A']:7.3f} {v['B']:7.3f} {v['delta']:+7.3f}  {ci}{' *' if v['sig'] else ''}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"A": a.run_a, "B": a.run_b, "part": a.part, "n_boot": a.n, "seed": a.seed,
                       "metrics": res}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
