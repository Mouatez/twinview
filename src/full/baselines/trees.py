"""F4 tree baselines (E24): LightGBM, XGBoost and random forest on the handcrafted static and flow features.

    nix-shell nix/cpu.nix --run 'python -I src/full/baselines/trees.py --views runs/<views f-srand> --name f-srand-trees \
        --seed 0 [--eval-on val] [--models lgbm,xgb,rf] [--drop tool] [--label-sets fam5,fam3,fam2] [--jobs 16]'

Inputs: the feature caches of static_feats.py (--static, default static_hc) and net_feats.py (--net, default
net_flow) in WORK/data/full/baselines/, the units and parts of a views dir (common.load_units).
--drop tool removes the shortcut columns (hdr.tool.*, sym.tool.*: link type, interpreter, stripped, section
header table, size, DT_NEEDED); spec v1 masks the same fields in the texts. Default: no drop (report both).
Tasks (xeval names): D-ss, D-ss-paired (static); F-ss, F-ss-paired (static malware); F-pp (active runs).
No shared space: D-sp, D-ps, F-sp, F-ps and R do not apply (see cca.py).
The seed sets random_state of every model (features are fixed).
Output: a run dir of common.Run (WORK/runs/<date>-bl-<name>/), with every fitted model in models/ (joblib).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.baselines import common as C  # noqa: E402


def make(model: str, seed: int, jobs: int, n_cls: int):
    if model == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=400, num_leaves=63, learning_rate=0.05, colsample_bytree=0.5,
                                  subsample=0.8, subsample_freq=1, random_state=seed, deterministic=True,
                                  force_row_wise=True, n_jobs=jobs, verbose=-1)
    if model == "xgb":
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.5,
                                 tree_method="hist", random_state=seed, n_jobs=jobs, verbosity=0)
    if model == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=jobs, random_state=seed)
    raise ValueError(model)


def proba_fn(model: str, seed: int, jobs: int):
    """fit_proba(Xtr, ytr, Xte) -> (classes, P) with labels encoded to 0..k-1 (XGBoost needs that)."""
    def fp(Xtr, ytr, Xte):
        cls = sorted(set(ytr))
        y = np.array([cls.index(v) for v in ytr])
        if len(cls) == 1:
            fp.last_model = None
            return cls, np.ones((len(Xte), 1))
        clf = make(model, seed, jobs, len(cls)).fit(Xtr, y)
        fp.last_model = clf
        P = clf.predict_proba(Xte) if len(Xte) else np.zeros((0, len(cls)))
        return cls, P
    return fp


def score_fn(model: str, seed: int, jobs: int):
    """fit_score(Xtr, ytr, [X...]) -> [P(label 1) per X]: one fit, scores for each test set."""
    def fs(Xtr, ytr, Xs):
        clf = make(model, seed, jobs, 2).fit(Xtr, ytr)
        fs.last_model = clf
        return [clf.predict_proba(X)[:, list(clf.classes_).index(1)] if len(X) else np.zeros(0) for X in Xs]
    return fs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--views", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-on", default="test", choices=("test", "val"))
    ap.add_argument("--models", default="lgbm,xgb,rf")
    ap.add_argument("--static", default="static_hc")
    ap.add_argument("--net", default="net_flow")
    ap.add_argument("--drop", default="", help="tool: drop the shortcut columns (*.tool.*)")
    ap.add_argument("--label-sets", default="fam5,fam3,fam2")
    ap.add_argument("--tasks", default="det,fam,net", help="det (D-ss), fam (F-ss), net (F-pp)")
    ap.add_argument("--limit", type=int, default=0, help="debug: keep every n-th unit so that about N units stay")
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    S, N = C.load_units(a.views, a.eval_on)
    if a.limit:
        S, N = S[:: max(1, len(S) // a.limit)], N[:: max(1, len(N) // a.limit)]
    sp, np_ = C.CACHE / f"{a.static}.npz", C.CACHE / f"{a.net}.npz"
    R = C.Run(a.name, vars(a), a.views, {"static_cache": str(sp), "static_cache_sha256": C.sha_file(sp),
                                         "net_cache": str(np_), "net_cache_sha256": C.sha_file(np_)})
    si, XS, sn = C.load_cache(sp)
    ni, XN, nn = C.load_cache(np_)
    if a.drop == "tool":
        keep = [i for i, n in enumerate(sn) if ".tool." not in n]
        XS = XS[:, keep]
        R.log(f"--drop tool: {len(sn) - len(keep)} columns dropped")
    R.log(f"units static {len(S)} (in cache {sum(u['unit'] in si for u in S)}) network {len(N)} "
          f"(in cache {sum(u['unit'] in ni for u in N)}); features static {XS.shape[1]} network {XN.shape[1]}")
    models = a.models.split(",")
    tasks = set(a.tasks.split(","))
    if "det" in tasks:
        C.detection(R, S, si, XS, {m: score_fn(m, a.seed, a.jobs) for m in models})
        C.detection(R, S, si, XS, {m: score_fn(m, a.seed, a.jobs) for m in models}, task="D-ss-paired",
                    corpora=("paired", "iotfw"))
    fp = {m: proba_fn(m, a.seed, a.jobs) for m in models}
    for ls in a.label_sets.split(","):
        if "fam" in tasks:
            C.family(R, S, si, XS, fp, "F-ss", C.malfam, ls)
            C.family(R, S, si, XS, fp, "F-ss-paired", lambda u: u["corpus"] == "paired", ls)
        if "net" in tasks:
            C.family(R, N, ni, XN, fp, "F-pp", lambda u: u["active"] == 1, ls)
    parts = {}
    for u in S + N:
        k = f"{u['view']}|{u['p']}"
        parts[k] = parts.get(k, 0) + 1
    R.close(parts)
    print(R.dir)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
