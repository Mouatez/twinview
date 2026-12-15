"""Shared parts of the F4 baselines (E24, E25): units and parts, run dirs, xeval-style tasks and tables.

Units and parts come from a views dir of src/full/xv_views.py (units.jsonl), the same rule as xeval.Data:
fit = train, cal = val, test = test (--eval-on test); --eval-on val cuts val in two halves by nd_group
(xeval.val_half) and keeps test closed. Task names, label sets and metrics are the xeval ones:
  D-ss          static malware (paired, iotmal, msrc) vs iotfw: F1 at the cal threshold (max F1 on cal),
                AUROC, TPR@1%FPR, FPR at the threshold, by_isa / by_corpus (xeval.Eval.breakdown)
  D-ss-paired   the same with paired malware only
  F-ss, F-ss-paired, F-pp   family (fam5 merge rule: a class with < 30 test units goes to other; hajime is
                open set), macro-F1, per-class F1; F-pp on the active runs
Run dir (new, never reused): WORK/runs/<YYYY-MM-DD-HHMM>-bl-<name>/ with config.json (args, git commit, seed,
views dir, sha256 of the views split.json, feature cache sha256), split.json (copy of the views hash lists),
metrics.json, table.csv (task, mode, model, metric, value), preds.jsonl.gz, log.txt,
scores.npz (full-precision scores and probabilities per task|model|part, with the unit ids in the same order:
preds.jsonl.gz rounds them to 6 decimals; recompute.py reads scores.npz for an exact check) and models/ (every
fitted model: <task>__<model>.joblib for the trees, <task>__<model>.pt state_dict for the CNNs).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feas"))
from full import paths as P  # noqa: E402
from full import xeval as XE  # noqa: E402  (fixes 8 BLAS threads, as xeval)

RUNS = Path(os.environ.get("RUNS", P.WORK / "runs"))
CACHE = P.WORK / "data/full/baselines"
MAL = ("paired", "iotmal", "msrc")
DET = MAL + ("iotfw",)


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_hash() -> str:
    """Commit of the code: the synced GIT_COMMIT file (GPU server) first, else `git rev-parse HEAD` (40 hex only)."""
    import re
    import subprocess
    root = Path(__file__).resolve().parents[3]
    p = root / "GIT_COMMIT"
    if p.exists():
        return p.read_text().strip()
    try:
        h = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=10).stdout.strip()
        if re.fullmatch(r"[0-9a-f]{40}", h):
            return h
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def load_units(views: Path, eval_on: str = "test") -> tuple[list, list]:
    """(static units, network units) of a views dir with the xeval part key 'p' (fit, cal, test, closed)."""
    U = [json.loads(x) for x in open(Path(views) / "units.jsonl")]
    for u in U:
        u["p"] = "fit" if u["part"] == "train" else u["half"]
        if eval_on == "val" and u["part"] != "train":
            u["p"] = XE.val_half(u["nd_group"]) if u["part"] == "val" else "closed"
    return [u for u in U if u["view"] == "static"], [u for u in U if u["view"] == "network"]


def new_run(name: str) -> Path:
    base = RUNS / f"{time.strftime('%Y-%m-%d-%H%M')}-bl-{name}"
    d, i = base, 1
    while True:
        try:
            d.mkdir(parents=True)
            return d
        except FileExistsError:
            i += 1
            d = Path(f"{base}-{i}")


class Run:
    """A baseline run dir: config, log, preds, metrics, table."""

    def __init__(self, name: str, args: dict, views: Path, extra: dict | None = None):
        self.dir = new_run(name)
        self.logf = open(self.dir / "log.txt", "a")
        self.M: dict = {}
        self.preds = gzip.open(self.dir / "preds.jsonl.gz", "wt")
        self.raw: dict = {}
        views = Path(views)
        shutil.copy(views / "split.json", self.dir / "split.json")
        json.dump({"kind": "baseline", "name": name, "args": args, "git": git_hash(), "seed": args.get("seed"),
                   "views": str(views.resolve()), "views_split_sha256": sha_file(views / "split.json"),
                   "host": os.uname().nodename, "threads": os.environ.get("OMP_NUM_THREADS"),
                   "started": time.strftime("%Y-%m-%dT%H:%M:%S"), **(extra or {})},
                  open(self.dir / "config.json", "w"), indent=1)
        self.t0 = time.time()

    def log(self, *x):
        m = time.strftime("%H:%M:%S ") + " ".join(map(str, x))
        print(m, flush=True)
        self.logf.write(m + "\n")
        self.logf.flush()

    def put(self, task, model, val):
        self.M.setdefault(task, {})[model] = val

    def save_model(self, task, model, obj):
        """models/<task>__<model>.pt (a dict of tensors: CNN state_dict) or .joblib (a fitted sklearn-style model)."""
        if obj is None:
            return
        d = self.dir / "models"
        d.mkdir(exist_ok=True)
        stem = f"{task}__{model}".replace("/", "_")
        if isinstance(obj, dict):
            import torch
            torch.save(obj, d / f"{stem}.pt")
        else:
            import joblib
            joblib.dump(obj, d / f"{stem}.joblib", compress=3)

    def save_preds(self, task, model, part, units, y, score=None, proba=None, classes=None, pred=None):
        k = f"{task}|{model}|{part}"
        if score is not None or proba is not None:
            self.raw[f"{k}|unit"] = np.array([u["unit"] for u in units])
        if score is not None:
            self.raw[f"{k}|score"] = np.asarray(score, dtype=np.float64)
        if proba is not None:
            self.raw[f"{k}|proba"] = np.asarray(proba, dtype=np.float64)
        for i, u in enumerate(units):
            r = {"task": task, "model": model, "part": part, "unit": u["unit"], "y": y[i] if y is not None else None}
            if score is not None:
                r["score"] = XE.r4(score[i])
            if proba is not None:
                r["proba"] = [XE.r4(x) for x in proba[i]]
                r["classes"] = classes
            if pred is not None:
                r["pred"] = pred[i]
            self.preds.write(json.dumps(r) + "\n")

    def close(self, parts: dict | None = None):
        self.preds.close()
        if self.raw:
            np.savez_compressed(self.dir / "scores.npz", **self.raw)
        if parts:
            self.M["parts"] = parts
        self.M["seconds"] = round(time.time() - self.t0, 1)
        json.dump(self.M, open(self.dir / "metrics.json", "w"), indent=1, sort_keys=True)
        rows = XE.table(self.M)
        with open(self.dir / "table.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, ["task", "mode", "model", "metric", "value"])
            w.writeheader()
            w.writerows(rows)
        self.log(f"done in {time.time() - self.t0:.0f}s -> {self.dir}")


def pick(U: list, idx: dict, X, pred):
    """Units of U that pass pred and have a row in the feature cache (idx: unit -> row) -> (units, X rows)."""
    sel = [u for u in U if pred(u) and u["unit"] in idx]
    return sel, X[[idx[u["unit"]] for u in sel]] if sel else X[:0]


def detection(R: Run, S: list, idx: dict, X, models: dict, task="D-ss", corpora=DET):
    """D-ss with score models: models = {name: fit_score(Xtr, ytr, [Xcal, Xtest]) -> [score arrays]}."""
    ok = lambda u: u["corpus"] in corpora  # noqa: E731
    fu, fX = pick(S, idx, X, lambda u: u["p"] == "fit" and ok(u))
    cu, cX = pick(S, idx, X, lambda u: u["p"] == "cal" and ok(u))
    tu, tX = pick(S, idx, X, lambda u: u["p"] == "test" and ok(u))
    yf, yc, yt = ([u["label"] for u in U] for U in (fu, cu, tu))
    matched = sorted(XE.Eval.matched(None, tu))
    ct = cu + tu
    matched_ct = sorted(XE.Eval.matched(None, ct))
    for m, fs in models.items():
        sc, st = fs(fX, np.array(yf), [cX, tX])
        R.save_model(task, m, getattr(fs, "last_model", None))
        t = XE.best_threshold(yc, sc)
        rep = XE.bin_report(yt, st, t)
        rep["cal_F1"] = XE.r4(XE.f1_at(yc, sc, t))
        rep["matched"] = {"n": len(matched), "AUROC": XE.r4(XE.auroc([yt[i] for i in matched], st[matched])),
                          "F1": XE.r4(XE.f1_at([yt[i] for i in matched], st[matched], t))}
        sct = np.concatenate([sc, st])
        rep["matched_caltest"] = {"n": len(matched_ct), "AUROC": XE.r4(XE.auroc([ct[i]["label"] for i in matched_ct],
                                                                                sct[matched_ct]))}
        both = sorted({u["isa"] for u in tu if u["label"] == 1} & {u["isa"] for u in tu if u["label"] == 0})
        si = np.array([u["isa"] in both for u in tu])
        rep["shared_isa"] = {**XE.bin_report(np.asarray(yt)[si], st[si], t), "isas": both}
        rep["by_isa"], rep["by_corpus"] = XE.Eval.breakdown(tu, yt, st, t)
        R.put(task, m, rep)
        R.save_preds(task, m, "cal", cu, yc, score=sc)
        R.save_preds(task, m, "test", tu, yt, score=st)
        R.log(f"{task} {m}: F1 {rep['F1']} AUROC {rep['AUROC']} TPR@1%FPR {rep['TPR@1%FPR']} (n fit {len(fu)} test {len(tu)})")


def family(R: Run, U: list, idx: dict, X, models: dict, task: str, pred, ls="fam5"):
    """Family task on one view: models = {name: fit_proba(Xtr, ytr, Xte) -> (classes, P)}; pred = unit filter."""
    lab = XE.labeler(ls)
    fu, fX = pick(U, idx, X, lambda u: u["p"] == "fit" and pred(u) and lab(u))
    tu, tX = pick(U, idx, X, lambda u: u["p"] == "test" and pred(u) and lab(u))
    classes, mp = XE.classes_of(ls, tu)
    yf = [mp[lab(u)] for u in fu]
    yt = [mp[lab(u)] for u in tu]
    task = XE.tname(task, ls)
    for m, fp in models.items():
        cls, Pt = fp(fX, yf, tX)
        R.save_model(task, m, getattr(fp, "last_model", None))
        p = [cls[i] for i in Pt.argmax(1)] if len(Pt) else []
        rep = XE.multi_report(yt, p, classes)
        rep["classes"] = classes
        rep["fit_support"] = dict(sorted({c: yf.count(c) for c in set(yf)}.items()))
        R.put(task, m, rep)
        R.save_preds(task, m, "test", tu, yt, proba=Pt, classes=list(cls), pred=p)
        R.log(f"{task} {m}: macroF1 {rep.get('macroF1')} per class {rep.get('per_class_F1')}")


def malfam(u):
    return u["corpus"] in MAL


def load_cache(path) -> tuple[dict, np.ndarray, list]:
    """npz cache (ids, X, names) -> (unit -> row, X float32, feature names)."""
    z = np.load(path, allow_pickle=False)
    ids = [str(x) for x in z["ids"]]
    return {u: i for i, u in enumerate(ids)}, z["X"].astype(np.float32), [str(x) for x in z["names"]]
