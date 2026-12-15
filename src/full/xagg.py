"""Aggregate xeval results over seeds: mean ± SD and a cluster-bootstrap 95 % CI by nd_group (CPU).

    python -I src/full/xagg.py --name v3s-hm <run dir> [<run dir> ...] [--boot 1000]

Each run dir needs units.jsonl and an xeval dir (the newest one with metrics.json; --xeval picks one by name).
All runs must share the test units (same split). Per metric: the value of each seed (from preds.jsonl.gz, with
the threshold of metrics.json), mean and SD over seeds, and the 95 % percentile CI of the seed mean under a
bootstrap that resamples the nd_groups of the test units (the same resamples for every seed and metric).
--clean <labelnoise run>: every F-* task also on the clean subset (paired binaries and their runs whose AVClass
label no label-noise source contradicts), reported apart as macroF1_clean.
Metrics: D-ss F1/AUROC/TPR@1%FPR (all test units, shared-ISA units, D-ss-paired); D-sp recall on active runs
(no negatives: F1 = 2R/(1+R)); D-ps and D-ps+ F1/AUROC; every F-* task (all label sets) macro-F1; R MRR s2p
and p2s (same ISA). Mean only (no preds): the L3 string-match MRR and the shortcut probes.
Output: WORK/runs/<YYYY-MM-DD-HHMM>-xv-agg-<name>/ agg.json, table.md, config.json.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full import paths as P  # noqa: E402

RUNS = Path(os.environ.get("RUNS", P.WORK / "runs"))
CLEAN: dict = {}  # md5 -> True when no label-noise source contradicts AVClass (--clean)


def load_clean(path: Path) -> dict:
    import csv
    out = {}
    with gzip.open(path / "per_binary.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            out[r["id"]] = not any(r[k] and r[k] != r["avclass"] for k in ("alias", "vt", "knn"))
    return out


def newest_xeval(run: Path, name: str | None) -> Path:
    if name:
        return run / name
    def on_test(x):  # skip the model-choice passes (xeval --eval-on val)
        try:
            return json.load(open(x / "config.json"))["args"].get("eval_on", "test") == "test"
        except (OSError, ValueError, KeyError):
            return True
    xs = [x for x in run.glob("xeval*") if (x / "metrics.json").exists() and on_test(x)]
    return max(xs, key=lambda x: (x / "metrics.json").stat().st_mtime)


# ---------------------------------------------------------------- weighted metrics
def w_f1_bin(y, s, t, w):
    p = s >= t
    tp = (w * (p & (y == 1))).sum()
    fp = (w * (p & (y == 0))).sum()
    fn = (w * (~p & (y == 1))).sum()
    return 2 * tp / max(1e-12, 2 * tp + fp + fn)


def w_auroc(y, s, w):
    from sklearn.metrics import roc_auc_score
    k = w > 0
    if len(set(y[k].tolist())) < 2:
        return np.nan
    return roc_auc_score(y[k], s[k], sample_weight=w[k])


def w_tpr1(y, s, w):
    from sklearn.metrics import roc_curve
    k = w > 0
    if len(set(y[k].tolist())) < 2:
        return np.nan
    fpr, tpr, _ = roc_curve(y[k], s[k], sample_weight=w[k])
    ok = fpr <= 0.01
    return tpr[ok].max() if ok.any() else 0.0


def w_recall(s, t, w):
    return (w * (s >= t)).sum() / max(1e-12, w.sum())


def w_macro_f1(y, p, w, classes):
    f = []
    for c in classes:
        yc, pc = y == c, p == c
        if (w * yc).sum() == 0:
            continue
        tp = (w * (yc & pc)).sum()
        den = (w * yc).sum() + (w * pc).sum()
        f.append(2 * tp / den if den else 0.0)
    return float(np.mean(f)) if f else np.nan


def w_mrr(r, w):
    k = r > 0
    return (w[k] / r[k]).sum() / max(1e-12, w[k].sum())


# ---------------------------------------------------------------- collect
def load_run(run: Path, xname):
    xe = newest_xeval(run, xname)
    M = json.load(open(xe / "metrics.json"))
    units = {json.loads(x)["unit"]: json.loads(x) for x in open(run / "units.jsonl")}
    preds = defaultdict(list)
    with gzip.open(xe / "preds.jsonl.gz", "rt") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r["part"] == "test":
                preds[(r["task"], r["model"])].append(r)
    return xe, M, units, preds


def specs(M):
    """(metric key, task in preds, model, kind, params)."""
    out = []
    for m in M.get("D-ss", {}):
        t = M["D-ss"][m]["threshold"]
        out += [(f"D-ss|{m}|F1", "D-ss", m, "f1", {"t": t}), (f"D-ss|{m}|AUROC", "D-ss", m, "auroc", {}),
                (f"D-ss|{m}|TPR@1%FPR", "D-ss", m, "tpr1", {}),
                (f"D-ss-sharedISA|{m}|F1", "D-ss", m, "f1", {"t": t, "isas": M["D-ss"][m].get("shared_isa", {}).get("isas")}),
                (f"D-ss-sharedISA|{m}|AUROC", "D-ss", m, "auroc", {"isas": M["D-ss"][m].get("shared_isa", {}).get("isas")}),
                (f"D-sp|{m}|recall(active)", "D-sp", m, "recall", {"t": t, "active": True})]
    for task in ("D-ss-paired", "D-ps", "D-ps-staticval", "D-ps+"):
        for m, v in M.get(task, {}).items():
            out += [(f"{task}|{m}|F1", task, m, "f1", {"t": v["threshold"]}), (f"{task}|{m}|AUROC", task, m, "auroc", {})]
    for task in sorted(t for t in M if t.startswith("F-")):
        for m, v in M[task].items():
            out.append((f"{task}|{m}|macroF1", task, m, "mf1", {"classes": v.get("classes")}))
            if CLEAN:
                out.append((f"{task}|{m}|macroF1_clean", task, m, "mf1", {"classes": v.get("classes"), "clean": True}))
    for k in ("s2p|same_isa", "p2s|same_isa"):
        out.append((f"R|{k}|MRR", "R", k, "mrr", {}))
    return out


def arrays(kind, rows):
    """Per-unit arrays of one seed and metric (built once, reused by every bootstrap draw)."""
    if kind == "mf1":
        return {"y": np.array([r["y"] for r in rows], dtype=object), "p": np.array([r["pred"] for r in rows], dtype=object)}
    s = np.array([r["score"] for r in rows], float)
    y = np.array([int(r["y"]) if r["y"] is not None else 0 for r in rows])
    return {"y": y, "s": s}


def value(kind, prm, A, w):
    if kind == "f1":
        return w_f1_bin(A["y"], A["s"], prm["t"], w)
    if kind == "auroc":
        return w_auroc(A["y"], A["s"], w)
    if kind == "tpr1":
        return w_tpr1(A["y"], A["s"], w)
    if kind == "recall":
        return w_recall(A["s"], prm["t"], w)
    if kind == "mrr":
        return w_mrr(A["s"], w)
    return w_macro_f1(A["y"], A["p"], w, prm["classes"] or sorted(set(A["y"].tolist())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--xeval", default=None, help="xeval dir name in every run (default: the newest)")
    ap.add_argument("--clean", default=None, help="labelnoise run dir (with the test part): adds macroF1_clean rows")
    a = ap.parse_args()
    if a.clean:
        CLEAN.update(load_clean(Path(a.clean)))
    t0 = time.time()
    R = [load_run(Path(r), a.xeval) for r in a.runs]
    sp = specs(R[0][1])
    # test units and their groups: the union over seeds and metrics
    units = R[0][2]
    test_units = sorted({r["unit"] for _, _, _, pr in R for rows in pr.values() for r in rows})
    groups = sorted({units[u]["nd_group"] for u in test_units if u in units})
    gi = {g: i for i, g in enumerate(groups)}
    rng = np.random.default_rng(0)
    B = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=a.boot).astype(float)
    out = {"runs": [str(x[0]) for x in R], "n_seeds": len(R), "boot": a.boot, "n_groups": len(groups), "metrics": {}}
    for key, task, model, kind, prm in sp:
        per_seed, boots = [], []
        for xe, M, un, pr in R:
            rows = pr.get((task, model), [])
            if prm.get("isas") is not None:
                rows = [r for r in rows if un[r["unit"]]["isa"] in prm["isas"]]
            if prm.get("active"):
                rows = [r for r in rows if un[r["unit"]].get("active") == 1]
            if prm.get("clean"):  # paired binaries (and their runs) whose label no source contradicts
                rows = [r for r in rows if CLEAN.get(un[r["unit"]].get("md5") or "", False)]
            if not rows:
                continue
            g = np.array([gi[un[r["unit"]]["nd_group"]] for r in rows])
            A = arrays(kind, rows)
            per_seed.append(value(kind, prm, A, np.ones(len(rows))))
            boots.append([value(kind, prm, A, B[b, g]) for b in range(a.boot)])
        if not per_seed:
            continue
        bm = np.nanmean(np.array(boots, float), axis=0)
        out["metrics"][key] = {"seeds": [round(float(x), 6) for x in per_seed], "mean": round(float(np.mean(per_seed)), 6),
                               "sd": round(float(np.std(per_seed, ddof=1)), 6) if len(per_seed) > 1 else 0.0,
                               "ci95": [round(float(np.nanpercentile(bm, 2.5)), 6), round(float(np.nanpercentile(bm, 97.5)), 6)]}
    # mean only: L3 and probes
    for name, path in (("L3|s2p|same_isa|MRR", ("R", "L3", "s2p|same_isa", "MRR")),
                       ("L3|p2s|same_isa|MRR", ("R", "L3", "p2s|same_isa", "MRR")),
                       ("probe|link_type_only|AUROC", ("shortcuts", "link_type_only", "AUROC")),
                       ("probe|size_only|AUROC", ("shortcuts", "size_only", "AUROC")),
                       ("probe|corpus_id_malware|AUROC", ("shortcuts", "corpus_id_malware", "macro_ovr_AUROC")),
                       ("probe|corpus_id_all|AUROC", ("shortcuts", "corpus_id_all", "macro_ovr_AUROC"))):
        vals = []
        for _, M, _, _ in R:
            v = M
            for k in path:
                v = v.get(k, {}) if isinstance(v, dict) else {}
            if isinstance(v, (int, float)):
                vals.append(v)
        if vals:
            out["metrics"][name] = {"seeds": vals, "mean": round(float(np.mean(vals)), 6),
                                    "sd": round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else 0.0, "ci95": None}
    base = RUNS / f"{time.strftime('%Y-%m-%d-%H%M')}-xv-agg-{a.name}"
    d, i = base, 1
    while d.exists():
        i += 1
        d = Path(f"{base}-{i}")
    d.mkdir(parents=True)
    json.dump({"args": vars(a), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(d / "config.json", "w"), indent=1)
    json.dump(out, open(d / "agg.json", "w"), indent=1, sort_keys=True)
    with open(d / "table.md", "w") as fh:
        fh.write(f"# {a.name}: {len(R)} seeds, bootstrap {a.boot} over {len(groups)} nd_groups\n\n")
        fh.write("| metric | mean | SD | 95 % CI |\n|---|---:|---:|---|\n")
        for k, v in out["metrics"].items():
            ci = f"[{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]" if v["ci95"] else "-"
            fh.write(f"| {k} | {v['mean']:.4f} | {v['sd']:.4f} | {ci} |\n")
    print(f"{d} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
