"""Stage 2 evaluator: all tasks of the plan task table from the saved embeddings of a train_xv.py run (CPU).

    python -I src/full/xeval.py <run dir> [--jobs 8] [--no-l3]

Inputs (run dir): units.jsonl, emb_static.npy + ids_static.json, emb_net.npy + ids_net.json (L2-normalized).
Parts (xv_views.py): fit = study-train (downstream training data), cal = val half 1 (every threshold is
fixed here), test = val half 2 (reported numbers). Malware = paired, iotmal, msrc; benign = iotfw sample.
Models: clf = lr (src/feas/evaluate.logreg), mlp (sklearn, 256 hidden, early stop), lgbm (LightGBM, 200
trees, deterministic); knn = cosine kNN vote (evaluate.knn_vote) with k 1, 5, 10.
Tasks:
  D-ss   static malware vs iotfw. F1 at the cal threshold (max F1 on cal), AUROC, TPR@1%FPR, FPR at the
         threshold; matched subset (equal malware/benign per ISA x linkage x stripped x size bin; on the
         test units, and AUROC on cal + test units, which are both outside the downstream training); iotfw source holdout (fit without the iotfw units of source s; test = all iotfw of s + test
         malware; mean AUROC over sources)
  D-sp   the D-ss model and threshold on the test malware pcaps (all runs and active runs). The test has no
         negatives: precision = 1 by construction and F1 = 2R/(1+R). The false-positive side is D-ss FPR.
  D-ps   one-class from the fit active malware pcaps: clf = cosine to the pcap prototype (mean), knn = mean
         cosine to the k nearest fit pcaps. Threshold from the cal active pcaps (keeps 95 % of them).
         Test = static malware + iotfw. Also F1 at a threshold fixed on the cal static units (marked).
  D-ps-staticval  the D-ps scores with the threshold fixed on the cal static units (reported apart: it uses static
         labels, so it is not a pcap-only model)
  D-ps+  fit = active malware pcaps (1) + iotfw static (0); threshold on cal static; test static.
  hajime (no train member) is left out of every label set (open set).
  Label sets (--label-sets): fam5 (task names F-ss, ...), fam3 = gafgyt, mirai, tsunami (F-ss@fam3, ...),
         fam2 = gafgyt vs mirai (F-ss@fam2, ...).
  D-ss shared_isa: D-ss on the test ISAs that have both malware and iotfw units.
  F-ss-paired  F-ss with paired binaries only (AVClass labels; comparable to the Stage 1 famP probe)
  F-ss, F-pp, F-sp, F-ps   family (AVClass gafgyt, mirai, tsunami, hajime, other; a class with < 30 test
         units is merged into other); macro-F1, per-class F1, support. Pcaps = active runs.
  R      MRR, R@1, R@10 s->p and p->s on the test half (queries: paired binaries with an active run;
         gallery: active runs; same-ISA and full gallery), next to the L3 string-match baseline
         (src/full/study/xview.py, variant raw, Jaccard) on the same queries and gallery.
Cross-fitted family (default on, --no-xfit): F-ss, F-pp, F-sp, F-ps on cal + test pooled, 5 folds by a hash
  of nd_group; the downstream model trains on fit + the other folds; out-of-fold macro-F1 and per-class F1.
D-ss breakdown: F1 per ISA and per corpus (each malware corpus vs all test iotfw) at the cal threshold;
  D-ss-paired: fit, cal and test with paired malware vs iotfw only.
Stage 4 additions: family models cproto (cosine class prototype) and kb5/kb10 (kNN, class-balanced votes);
  F-mix-s / F-mix-p (view-mixed family head, reported apart); D-ps pcap-only variants proto-q99/q99.5/q100 and
  lw-q95/q99/q99.5/q100 (Ledoit-Wolf Mahalanobis distance to the pcap mean).
Shortcut probes: link-type-only and size-only detection (LR on one-hot linkage / size bin), corpus-ID AUROC
of the static embedding (LR, macro one-vs-rest over paired/iotmal/msrc, and over 4 corpora with iotfw).
F3/F5 additions (off by default; without these flags metrics.json, table.csv and preds are unchanged):
  --loao ISA   second pass with the test malware of the left-out ISA only (metrics key "loao", preds_loao.jsonl.gz)
  --pool DIR   E11 realistic prevalence: negatives = iotfw exec pool (xembed.py dir) minus train/val units;
               TPR, FPR, precision and F1 at prevalence 1 % and 0.1 % (cal threshold, pool FPR 1e-3 / 1e-4), AP@pi
  --open-set   E12 open set: 1 - max cosine to the known-family prototypes (or 10-NN); AUROC per unknown group
               (hajime, LOFO family, other, msrc raw families from --open-extra DIR)
  --fewshot    E13 few-shot 1/5/10/50 per family (fam3), 10 draws, k1 / cproto / lr, F-ss F-pp F-sp F-ps
  --vt-bins    E14 TPR per VT engine-count bin (manifest vt_malicious) at the D-ss and D-ps proto-q100 thresholds
  --vendor-holdout  E10 iotfw vendor holdout (needs --pool): per data/build/splits/fw-vendor-<v>.json, fit and cal
               without the run's iotfw units of any image of vendor v (split test + dropped lists); benign test =
               pool embeddings of the ELF only in vendor-v images (split test list); positives = the test malware.
               AUROC, TPR@1%FPR, FPR and TPR at the cal threshold (models lr, mlp, lgbm); also the same test with the
               full fit (reference). The same for the OpenWrt release-series time split (fw-owrt-time.json:
               OpenWrt series >= 23.05 held out; metrics key E10-owrt-time).
               The encoder is not retrained (it saw the vendor units in its training).
  --only       only the additions (E14 also runs D-ss and D-ps)

Outputs (new dir per call, never overwritten): <run>/xeval/ (then xeval-2, ...): metrics.json, table.csv,
preds.jsonl.gz (raw scores and predictions per task, model, part, unit), config.json, log.txt. --eval-on val: model choice before the test pass (val cut in two halves by nd_group, test closed). A later call
compares its metrics.json with the previous call and writes compare.json ({"identical": ...}).
"""
from __future__ import annotations

import os

# Fixed BLAS thread count, whatever the caller env says: LR (lbfgs), MLP and the kNN similarity ties change with the
# thread count (float summation order), so a rerun with another count does not give identical metrics.
XEVAL_THREADS = "8"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = XEVAL_THREADS

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "feas"))
from feas.evaluate import knn_vote, logreg, retrieval  # noqa: E402

warnings.filterwarnings("ignore", message="X does not have valid feature names")
CLF = ("lr", "mlp", "lgbm")
KNN = (1, 5, 10)
FAM5 = ("gafgyt", "mirai", "tsunami", "hajime", "other")
MIN_TEST = 30
D_SP_NOTE = "test has no negatives (no benign pcaps): precision = 1 by construction, F1 = 2R/(1+R)"


def r4(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 6)


# ---------------------------------------------------------------- models
def fit_predict(model: str, Xtr, ytr, Xtes: list, jobs: int):
    """-> (classes, [proba per Xte]). model: lr | mlp | lgbm | k<k>."""
    ytr = list(ytr)
    if model == "lr":  # evaluate.logreg on all test sets at once (one fit)
        n = [len(X) for X in Xtes]
        cls, P = logreg(Xtr, ytr, np.concatenate(Xtes) if sum(n) else Xtr[:1])
        return list(cls), np.split(P[: sum(n)], np.cumsum(n)[:-1])
    if model == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        clf = make_pipeline(StandardScaler(), MLPClassifier((256,), early_stopping=True, random_state=0,
                                                            max_iter=300)).fit(Xtr, ytr)
        cls = list(clf.classes_)
        return cls, [clf.predict_proba(X) if len(X) else np.zeros((0, len(cls))) for X in Xtes]
    if model == "lgbm":
        import lightgbm as lgb
        clf = lgb.LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05, colsample_bytree=0.5,
                                 random_state=0, deterministic=True, force_row_wise=True, n_jobs=jobs,
                                 verbose=-1).fit(Xtr, np.array(ytr))
        cls = list(clf.classes_)
        return cls, [clf.predict_proba(X) if len(X) else np.zeros((0, len(cls))) for X in Xtes]
    if model == "cproto":  # cosine to the normalized class mean of the train embeddings
        cls = sorted(set(ytr))
        y = np.array(ytr, dtype=object)
        C = np.stack([Xtr[y == c].mean(0) for c in cls])
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        return cls, [np.exp(10 * (X @ C.T)) / np.exp(10 * (X @ C.T)).sum(1, keepdims=True) if len(X)
                     else np.zeros((0, len(cls))) for X in Xtes]
    if model.startswith("kb"):  # kNN, similarity votes divided by the class count of the train set
        k = int(model[2:])
        cls = sorted(set(ytr))
        prior = np.array([ytr.count(c) for c in cls], float)
        out = []
        for X in Xtes:
            if len(X):
                c2, p = knn_vote(Xtr, ytr, X, k)
                p = p / prior
                out.append(p / np.maximum(p.sum(1, keepdims=True), 1e-12))
            else:
                out.append(np.zeros((0, len(cls))))
        return cls, out
    k = int(model[1:])
    out = []
    for X in Xtes:
        if len(X):
            cls, p = knn_vote(Xtr, ytr, X, k)
        else:
            cls, p = sorted(set(ytr)), np.zeros((0, len(set(ytr))))
        out.append(p)
    return sorted(set(ytr)), out


def models():
    return list(CLF) + [f"k{k}" for k in KNN]


FAM_EXTRA = ("cproto", "kb5", "kb10")


def fam_models():
    """Family tasks: the base models + cosine class prototype (clf) + kNN with class-balanced votes (knn)."""
    return models() + list(FAM_EXTRA)


def mode_of(m):
    return "knn" if m.startswith("k") else "clf"


# ---------------------------------------------------------------- metrics
def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def tpr_at_fpr(y, s, fpr_max=0.01):
    from sklearn.metrics import roc_curve
    y = np.asarray(y)
    if not 0 < y.sum() < len(y):
        return None
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= fpr_max
    return float(tpr[ok].max()) if ok.any() else 0.0


def f1_at(y, s, t):
    y = np.asarray(y)
    p = np.asarray(s) >= t
    tp = int((p & (y == 1)).sum())
    fp = int((p & (y == 0)).sum())
    fn = int((~p & (y == 1)).sum())
    return 2 * tp / max(1, 2 * tp + fp + fn)


def best_threshold(y, s):
    """Threshold with the max F1 (positive = 1) on the given scores; midpoint between scores."""
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y)
    u = np.unique(s)
    if len(u) == 1:
        return float(u[0])
    cand = np.concatenate([[u[0] - 1e-9], (u[1:] + u[:-1]) / 2])
    best, bt = -1.0, float(cand[0])
    for t in cand:
        f = f1_at(y, s, t)
        if f > best + 1e-12:
            best, bt = f, float(t)
    return bt


def bin_report(y, s, t):
    y = np.asarray(y)
    s = np.asarray(s)
    p = s >= t
    neg = y == 0
    return {"n": int(len(y)), "n_pos": int(y.sum()), "F1": r4(f1_at(y, s, t)), "AUROC": r4(auroc(y, s)),
            "TPR@1%FPR": r4(tpr_at_fpr(y, s)), "recall": r4(p[y == 1].mean()) if (y == 1).any() else None,
            "FPR_at_t": r4(p[neg].mean()) if neg.any() else None, "threshold": r4(t)}


def multi_report(y, pred, classes):
    from sklearn.metrics import accuracy_score, f1_score
    if not len(y):
        return {"n": 0}
    labs = [c for c in classes if c in set(y)]
    f = f1_score(y, pred, labels=labs, average=None, zero_division=0)
    return {"n": int(len(y)), "macroF1": r4(f1_score(y, pred, labels=labs, average="macro", zero_division=0)),
            "acc": r4(accuracy_score(y, pred)), "per_class_F1": {c: r4(v) for c, v in zip(labs, f)},
            "support": {c: int(n) for c, n in sorted(Counter(y).items())}}


# ---------------------------------------------------------------- data
def val_half(nd_group: str) -> str:
    import hashlib
    return "cal" if int(hashlib.sha1(nd_group.encode()).hexdigest()[:8], 16) % 2 == 0 else "test"


class Data:
    def __init__(self, run: Path, eval_on: str = "test"):
        self.units = [json.loads(x) for x in open(run / "units.jsonl")]
        S = np.load(run / "emb_static.npy")
        N = np.load(run / "emb_net.npy")
        si = {u: i for i, u in enumerate(json.load(open(run / "ids_static.json")))}
        ni = {u: i for i, u in enumerate(json.load(open(run / "ids_net.json")))}
        self.S = [u for u in self.units if u["view"] == "static" and u["unit"] in si]
        self.N = [u for u in self.units if u["view"] == "network" and u["unit"] in ni]
        self.XS = S[[si[u["unit"]] for u in self.S]] if self.S else np.zeros((0, S.shape[1]), np.float32)
        self.XN = N[[ni[u["unit"]] for u in self.N]] if self.N else np.zeros((0, N.shape[1]), np.float32)
        for u in self.S + self.N:
            u["p"] = "fit" if u["part"] == "train" else u["half"]
            if eval_on == "val" and u["part"] != "train":  # model choice on val: val halves, test closed
                u["p"] = val_half(u["nd_group"]) if u["part"] == "val" else "closed"

    def sel(self, view, pred):
        U = self.S if view == "static" else self.N
        X = self.XS if view == "static" else self.XN
        idx = [i for i, u in enumerate(U) if pred(u)]
        return [U[i] for i in idx], X[idx]


OPEN_SET = ("hajime",)  # no train member in S-rand v2 / S-camp: open set, left out of every label set


def fam5(u):
    f = u.get("family")
    return f if f in FAM5 and f not in OPEN_SET else ""


def merged_classes(test_units):
    c = Counter(fam5(u) for u in test_units if fam5(u))
    keep = sorted(f for f in FAM5 if f != "other" and c.get(f, 0) >= MIN_TEST)
    return keep + ["other"], {f: (f if f in keep else "other") for f in FAM5}


LABEL_SETS = {"fam5": None, "fam3": ("gafgyt", "mirai", "tsunami"), "fam2": ("gafgyt", "mirai")}


def labeler(ls: str):
    """Unit -> family label of a label set ('' = not in the set). fam5: family5 (merge rule below); fam3:
    gafgyt, mirai, tsunami (tsunami its own class, no merge); fam2: gafgyt vs mirai."""
    if LABEL_SETS[ls] is None:
        return fam5
    keep = LABEL_SETS[ls]
    return lambda u: u["family"] if u.get("family") in keep else ""


def classes_of(ls: str, test_units):
    """(classes, map label -> class) of a label set; fam5 merges classes with < 30 test units into other."""
    if LABEL_SETS[ls] is None:
        return merged_classes(test_units)
    return list(LABEL_SETS[ls]), {f: f for f in LABEL_SETS[ls]}


def tname(task: str, ls: str) -> str:
    return task if ls == "fam5" else f"{task}@{ls}"


# ---------------------------------------------------------------- tasks
class Eval:
    def __init__(self, D: Data, out: Path, jobs: int, log, preds: str = "preds.jsonl.gz"):
        self.D, self.out, self.jobs, self.log = D, out, jobs, log
        self.M = {}
        self.det = {}  # D-ss: model -> (cal threshold, test units, test scores); read by the E14 VT bins
        self.dps = None  # D-ps proto-q100: (threshold, test units, test scores)
        self.preds = gzip.open(out / preds, "wt")

    def save_preds(self, task, model, part, units, y, score=None, proba=None, classes=None, pred=None):
        for i, u in enumerate(units):
            r = {"task": task, "model": model, "part": part, "unit": u["unit"], "y": y[i] if y is not None else None}
            if score is not None:
                r["score"] = r4(score[i])
            if proba is not None:
                r["proba"] = [r4(x) for x in proba[i]]
                r["classes"] = classes
            if pred is not None:
                r["pred"] = pred[i]
            self.preds.write(json.dumps(r) + "\n")

    def put(self, task, model, val):
        self.M.setdefault(task, {})[model] = val

    # D-ss, D-sp, matched, source holdout
    def detection(self):
        D = self.D
        isdet = lambda u: u["corpus"] in ("paired", "iotmal", "msrc", "iotfw")  # noqa: E731
        fu, fX = D.sel("static", lambda u: u["p"] == "fit" and isdet(u))
        cu, cX = D.sel("static", lambda u: u["p"] == "cal" and isdet(u))
        tu, tX = D.sel("static", lambda u: u["p"] == "test" and isdet(u))
        pu, pX = D.sel("network", lambda u: u["p"] == "test")
        yf, yc, yt = ([u["label"] for u in U] for U in (fu, cu, tu))
        matched = self.matched(tu)
        ct = cu + tu
        matched_ct = sorted(self.matched(ct))
        for m in models():
            cls, (sc, st, sp) = fit_predict(m, fX, yf, [cX, tX, pX], self.jobs)
            j = cls.index(1)
            sc, st, sp = sc[:, j], st[:, j], sp[:, j]
            t = best_threshold(yc, sc)
            rep = bin_report(yt, st, t)
            rep["cal_F1"] = r4(f1_at(yc, sc, t))
            mi = [i for i in range(len(tu)) if i in matched]
            rep["matched"] = {"n": len(mi), "AUROC": r4(auroc([yt[i] for i in mi], st[mi])),
                              "F1": r4(f1_at([yt[i] for i in mi], st[mi], t))}
            sct = np.concatenate([sc, st])
            rep["matched_caltest"] = {"n": len(matched_ct), "AUROC": r4(auroc([ct[i]["label"] for i in matched_ct],
                                                                              sct[matched_ct]))}
            rep["by_isa"], rep["by_corpus"] = self.breakdown(tu, yt, st, t)
            both = sorted({u["isa"] for u in tu if u["label"] == 1} & {u["isa"] for u in tu if u["label"] == 0})
            si = np.array([u["isa"] in both for u in tu])
            rep["shared_isa"] = {**bin_report(np.asarray(yt)[si], st[si], t), "isas": both,
                                 "note": "test ISAs with both malware and iotfw units; the others (iotfw has no m68k "
                                         "or sh4; in S-rand v2 test iotfw has no x86_64) are malware-only"}
            self.put("D-ss", m, rep)
            self.det[m] = (t, tu, st)
            act = np.array([u["active"] == 1 for u in pu], bool)
            dsp = {}
            for name, msk in (("all_runs", np.ones(len(pu), bool)), ("active_runs", act)):
                R = float((sp[msk] >= t).mean()) if msk.any() else None
                dsp[name] = {"n": int(msk.sum()), "recall": r4(R), "F1": r4(2 * R / (1 + R)) if R is not None else None}
            dsp["threshold"] = r4(t)
            dsp["D-ss_FPR_at_t"] = rep["FPR_at_t"]
            dsp["note"] = D_SP_NOTE
            self.put("D-sp", m, dsp)
            self.save_preds("D-ss", m, "cal", cu, yc, score=sc)
            self.save_preds("D-ss", m, "test", tu, yt, score=st)
            self.save_preds("D-sp", m, "test", pu, [1] * len(pu), score=sp)
            self.log(f"D-ss {m}: F1 {rep['F1']} AUROC {rep['AUROC']} matched AUROC {rep['matched']['AUROC']}; "
                     f"D-sp recall all {dsp['all_runs']['recall']} active {dsp['active_runs']['recall']}")
        self.holdout(fu, fX, tu, tX)
        self.detection_paired()

    @staticmethod
    def breakdown(tu, yt, st, t):
        """D-ss at the cal threshold per ISA (both classes) and per corpus (a malware corpus vs all test iotfw)."""
        yt = np.asarray(yt)
        by_isa = {}
        for isa in sorted({u["isa"] for u in tu}):
            i = np.array([u["isa"] == isa for u in tu])
            by_isa[isa] = {"n": int(i.sum()), "n_pos": int(yt[i].sum()), "F1": r4(f1_at(yt[i], st[i], t)),
                           "AUROC": r4(auroc(yt[i], st[i])),
                           "FPR": r4((st[i & (yt == 0)] >= t).mean()) if (i & (yt == 0)).any() else None}
        by_corpus = {}
        ben = np.array([u["corpus"] == "iotfw" for u in tu])
        for c in sorted({u["corpus"] for u in tu}):
            i = np.array([u["corpus"] == c for u in tu])
            if c == "iotfw":
                by_corpus[c] = {"n": int(i.sum()), "FPR": r4((st[i] >= t).mean())}
                continue
            j = i | ben
            by_corpus[c] = {"n": int(i.sum()), "recall": r4((st[i] >= t).mean()), "F1_vs_iotfw": r4(f1_at(yt[j], st[j], t)),
                            "AUROC_vs_iotfw": r4(auroc(yt[j], st[j]))}
        return by_isa, by_corpus

    def detection_paired(self):
        """D-ss with paired malware only (vs iotfw) in fit, cal and test: does detection rest on the corpus?"""
        D = self.D
        ok = lambda u: u["corpus"] in ("paired", "iotfw")  # noqa: E731
        fu, fX = D.sel("static", lambda u: u["p"] == "fit" and ok(u))
        cu, cX = D.sel("static", lambda u: u["p"] == "cal" and ok(u))
        tu, tX = D.sel("static", lambda u: u["p"] == "test" and ok(u))
        yf, yc, yt = ([u["label"] for u in U] for U in (fu, cu, tu))
        for m in models():
            cls, (sc, st) = fit_predict(m, fX, yf, [cX, tX], self.jobs)
            j = cls.index(1)
            t = best_threshold(yc, sc[:, j])
            rep = bin_report(yt, st[:, j], t)
            rep["by_isa"], _ = self.breakdown(tu, yt, st[:, j], t)
            self.put("D-ss-paired", m, rep)
            self.save_preds("D-ss-paired", m, "test", tu, yt, score=st[:, j])
            self.log(f"D-ss-paired {m}: F1 {rep['F1']} AUROC {rep['AUROC']} TPR@1%FPR {rep['TPR@1%FPR']}")

    def matched(self, tu):
        rng = np.random.default_rng(0)
        cell = defaultdict(lambda: ([], []))
        for i, u in enumerate(tu):
            cell[(u["isa"], u["linkage"], u["stripped"], u["sizebin"])][u["label"]].append(i)
        out = []
        for k in sorted(cell):
            b, m = cell[k]
            n = min(len(b), len(m))
            if n:
                out += list(rng.choice(sorted(b), n, replace=False)) + list(rng.choice(sorted(m), n, replace=False))
        return set(int(i) for i in out)

    def holdout(self, fu, fX, tu, tX):
        D = self.D
        srcs = sorted({u["fw_source"] for u in D.S if u["corpus"] == "iotfw" and u["fw_source"]})
        for m in models():
            per = {}
            for s in srcs:
                keep = [i for i, u in enumerate(fu) if not (u["corpus"] == "iotfw" and u["fw_source"] == s)]
                bu, bX = D.sel("static", lambda u: u["corpus"] == "iotfw" and u["fw_source"] == s
                               and u["p"] != "closed")
                mi = [i for i, u in enumerate(tu) if u["label"] == 1]
                if len(bu) < 10:
                    continue
                cls, (pb, pm) = fit_predict(m, fX[keep], [fu[i]["label"] for i in keep], [bX, tX[mi]], self.jobs)
                j = cls.index(1)
                y = [0] * len(bu) + [1] * len(mi)
                per[s] = {"n_benign": len(bu), "AUROC": r4(auroc(y, np.concatenate([pb[:, j], pm[:, j]])))}
            vals = [v["AUROC"] for v in per.values() if v["AUROC"] is not None]
            self.M["D-ss"][m]["source_holdout"] = {"mean_AUROC": r4(np.mean(vals)) if vals else None, "per_source": per}

    # D-ps, D-ps+
    def pcap_to_static(self):
        D = self.D
        fp, fpX = D.sel("network", lambda u: u["p"] == "fit" and u["active"] == 1)
        cp, cpX = D.sel("network", lambda u: u["p"] == "cal" and u["active"] == 1)
        isdet = lambda u: u["corpus"] in ("paired", "iotmal", "msrc", "iotfw")  # noqa: E731
        cu, cX = D.sel("static", lambda u: u["p"] == "cal" and isdet(u))
        tu, tX = D.sel("static", lambda u: u["p"] == "test" and isdet(u))
        yc, yt = [u["label"] for u in cu], [u["label"] for u in tu]
        proto = fpX.mean(0)
        proto = proto / max(1e-12, np.linalg.norm(proto))
        for m in ["proto"] + [f"k{k}" for k in KNN]:
            def score(X):
                if m == "proto":
                    return X @ proto
                k = int(m[1:])
                S = X @ fpX.T
                return np.sort(S, axis=1)[:, -k:].mean(1)
            s_cp, s_c, s_t = score(cpX), score(cX), score(tX)
            t = float(np.quantile(s_cp, 0.05))
            rep = bin_report(yt, s_t, t)
            t2 = best_threshold(yc, s_c)
            rep["F1_static_cal_threshold"] = r4(f1_at(yt, s_t, t2))
            self.put("D-ps-staticval", m, {**bin_report(yt, s_t, t2), "note": "threshold fixed on the cal static "
                                           "units (malware + iotfw), not on pcaps: not a pcap-only model"})
            self.save_preds("D-ps-staticval", m, "test", tu, yt, score=s_t)
            rep["threshold_note"] = "threshold keeps 95 % of the cal active pcaps (pcap-only); F1_static_cal_threshold uses cal static labels"
            self.put("D-ps", m, rep)
            self.save_preds("D-ps", m, "test", tu, yt, score=s_t)
            self.log(f"D-ps {m}: F1 {rep['F1']} AUROC {rep['AUROC']} (static-cal F1 {rep['F1_static_cal_threshold']})")
        # pcap-only variants: the threshold keeps q of the cal active pcaps (q 99, 99.5, 100 %), and a Ledoit-Wolf
        # shrunk-covariance (Mahalanobis) distance to the pcap mean
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf().fit(fpX)
        scores = {"proto": lambda X: X @ proto, "lw": lambda X: -lw.mahalanobis(X)}
        for base, f in scores.items():
            s_cp, s_t = f(cpX), f(tX)
            for q in (0.95, 0.99, 0.995, 1.0):
                m = f"{base}-q{q * 100:g}"
                if m == "proto-q95":
                    continue  # = proto above
                t = float(np.quantile(s_cp, 1 - q)) if q < 1 else float(s_cp.min())
                rep = bin_report(yt, s_t, t)
                if m == "proto-q100":
                    self.dps = (t, tu, s_t)
                rep["threshold_note"] = f"pcap-only: the threshold keeps {q * 100:g} % of the cal active pcaps"
                self.put("D-ps", m, rep)
                self.save_preds("D-ps", m, "test", tu, yt, score=s_t)
                self.log(f"D-ps {m}: F1 {rep['F1']} AUROC {rep['AUROC']}")
        bu, bX = D.sel("static", lambda u: u["p"] == "fit" and u["corpus"] == "iotfw")
        Xtr = np.concatenate([fpX, bX])
        ytr = [1] * len(fp) + [0] * len(bu)
        for m in models():
            cls, (sc, st) = fit_predict(m, Xtr, ytr, [cX, tX], self.jobs)
            j = cls.index(1)
            t = best_threshold(yc, sc[:, j])
            rep = bin_report(yt, st[:, j], t)
            self.put("D-ps+", m, rep)
            self.save_preds("D-ps+", m, "test", tu, yt, score=st[:, j])
            self.log(f"D-ps+ {m}: F1 {rep['F1']} AUROC {rep['AUROC']}")

    # F-*
    def family(self, ls="fam5"):
        D = self.D
        fam5 = labeler(ls)  # noqa: F811  (the label set of this call)
        mal = lambda u: u["corpus"] in ("paired", "iotmal", "msrc") and fam5(u)  # noqa: E731
        sets = {
            "static": {p: D.sel("static", lambda u, p=p: u["p"] == p and mal(u)) for p in ("fit", "test")},
            "network": {p: D.sel("network", lambda u, p=p: u["p"] == p and u["active"] == 1 and fam5(u))
                        for p in ("fit", "test")},
        }
        sets["paired"] = {p: D.sel("static", lambda u, p=p: u["p"] == p and u["corpus"] == "paired" and fam5(u))
                          for p in ("fit", "test")}
        for task, tr, te in (("F-ss", "static", "static"), ("F-ss-paired", "paired", "paired"),
                             ("F-pp", "network", "network"), ("F-sp", "static", "network"),
                             ("F-ps", "network", "static")):
            task = tname(task, ls)
            fu, fX = sets[tr]["fit"]
            tu, tX = sets[te]["test"]
            classes, mp = classes_of(ls, tu)
            yf = [mp[fam5(u)] for u in fu]
            yt = [mp[fam5(u)] for u in tu]
            if len(set(yf)) < 2 or not tu:  # e.g. LOAO: no family with >= 30 test units -> one class
                self.M.setdefault("skipped", {})[task] = f"fit classes {sorted(set(yf))}, test units {len(tu)}"
                self.log(f"{task}: skipped (fit classes {sorted(set(yf))}, test units {len(tu)})")
                continue
            for m in fam_models():
                cls, (P,) = fit_predict(m, fX, yf, [tX], self.jobs)
                pred = [cls[i] for i in P.argmax(1)] if len(P) else []
                rep = multi_report(yt, pred, classes)
                rep["classes"] = classes
                rep["fit_support"] = dict(sorted(Counter(yf).items()))
                if task.startswith("F-ps"):
                    pi = [i for i, u in enumerate(tu) if u["corpus"] == "paired"]
                    rep["paired_only"] = multi_report([yt[i] for i in pi], [pred[i] for i in pi], classes)
                self.put(task, m, rep)
                self.save_preds(task, m, "test", tu, yt, proba=P, classes=cls, pred=pred)
                self.log(f"{task} {m}: macroF1 {rep.get('macroF1')} per class {rep.get('per_class_F1')}")

    def family_mix(self, ls="fam5"):
        """View-mixed family head (reported apart from the one-view transfer): train on the static and the active pcap
        embeddings of the fit part together, test on each view (F-mix-s: static test, F-mix-p: pcap test)."""
        D = self.D
        lab = labeler(ls)
        mal = lambda u: u["corpus"] in ("paired", "iotmal", "msrc") and lab(u)  # noqa: E731
        fs, fsX = D.sel("static", lambda u: u["p"] == "fit" and mal(u))
        fn, fnX = D.sel("network", lambda u: u["p"] == "fit" and u["active"] == 1 and lab(u))
        ts, tsX = D.sel("static", lambda u: u["p"] == "test" and mal(u))
        tn, tnX = D.sel("network", lambda u: u["p"] == "test" and u["active"] == 1 and lab(u))
        for name, tu, tX in (("F-mix-s", ts, tsX), ("F-mix-p", tn, tnX)):
            task = tname(name, ls)
            classes, mp = classes_of(ls, tu)
            Xtr = np.concatenate([fsX, fnX])
            ytr = [mp[lab(u)] for u in fs] + [mp[lab(u)] for u in fn]
            yt = [mp[lab(u)] for u in tu]
            for m in fam_models():
                cls, (P,) = fit_predict(m, Xtr, ytr, [tX], self.jobs)
                pred = [cls[i] for i in P.argmax(1)] if len(P) else []
                rep = multi_report(yt, pred, classes)
                rep["classes"] = classes
                rep["note"] = "view-mixed train set (static + pcap): not the one-view transfer"
                self.put(task, m, rep)
                self.save_preds(task, m, "test", tu, yt, proba=P, classes=cls, pred=pred)
                self.log(f"{task} {m}: macroF1 {rep.get('macroF1')}")

    def family_xfit(self, folds=5, ls="fam5"):
        """Family tasks on cal + test pooled, 5-fold grouped cross-fitting of the downstream model: fold = hash of
        nd_group (a binary and its runs share the fold); train = fit part + the other folds (train view), test =
        the fold (test view). The encoder never saw val. Out-of-fold predictions -> macro-F1, per-class F1."""
        import hashlib
        D = self.D
        fam5 = labeler(ls)  # noqa: F811
        fold = lambda u: int(hashlib.md5(("xfit|" + u["nd_group"]).encode()).hexdigest()[:8], 16) % folds  # noqa: E731
        mal = lambda u: u["corpus"] in ("paired", "iotmal", "msrc") and fam5(u)  # noqa: E731
        sets = {"static": {p: D.sel("static", lambda u, p=p: (u["p"] == "fit") == (p == "fit") and mal(u))
                           for p in ("fit", "pool")},
                "network": {p: D.sel("network", lambda u, p=p: (u["p"] == "fit") == (p == "fit") and u["active"] == 1
                                     and fam5(u)) for p in ("fit", "pool")},
                "paired": {p: D.sel("static", lambda u, p=p: (u["p"] == "fit") == (p == "fit") and u["corpus"] == "paired"
                                    and fam5(u)) for p in ("fit", "pool")}}
        out = {}
        for task, tr, te in (("F-ss", "static", "static"), ("F-ss-paired", "paired", "paired"),
                             ("F-pp", "network", "network"), ("F-sp", "static", "network"),
                             ("F-ps", "network", "static")):
            fu, fX = sets[tr]["fit"]
            pu, pX = sets[tr]["pool"]
            qu, qX = sets[te]["pool"]
            task = tname(task, ls)
            classes, mp = classes_of(ls, qu)
            fq = np.array([fold(u) for u in qu])
            fp = np.array([fold(u) for u in pu])
            yq = [mp[fam5(u)] for u in qu]
            for m in models():
                pred = [None] * len(qu)
                for f in range(folds):
                    tri = np.where(fp != f)[0]
                    tei = np.where(fq == f)[0]
                    if not len(tei):
                        continue
                    Xtr = np.concatenate([fX, pX[tri]])
                    ytr = [mp[fam5(u)] for u in fu] + [mp[fam5(pu[i])] for i in tri]
                    cls, (P,) = fit_predict(m, Xtr, ytr, [qX[tei]], self.jobs)
                    for k, i in enumerate(tei):
                        pred[i] = cls[int(P[k].argmax())]
                rep = multi_report(yq, pred, classes)
                rep["classes"] = classes
                if task.split("@")[0] in ("F-ss", "F-ps"):
                    pi = [i for i, u in enumerate(qu) if u["corpus"] == "paired"]
                    rep["paired_only"] = multi_report([yq[i] for i in pi], [pred[i] for i in pi], classes)
                out.setdefault(task, {})[m] = rep
                self.save_preds(f"{task}-xfit", m, "pool", qu, yq, pred=pred)
                self.log(f"{task} xfit {m}: macroF1 {rep.get('macroF1')} per class {rep.get('per_class_F1')} "
                         f"support {rep.get('support')}")
        self.M.setdefault("family_xfit", {}).update(out)

    # R + L3
    def retrieval(self, l3: bool):
        D = self.D
        tn, tnX = D.sel("network", lambda u: u["p"] == "test" and u["active"] == 1)
        bins = {u["bin"] for u in tn}
        ts, tsX = D.sel("static", lambda u: u["p"] == "test" and u["corpus"] == "paired" and u["unit"] in bins)
        sk, nk = [u["unit"] for u in ts], [u["bin"] for u in tn]
        sa, na = [u["isa"] for u in ts], [u["isa"] for u in tn]
        out = {}
        for scope, args1, args2 in (("same_isa", (sa, na), (na, sa)), ("full", (), ())):
            r1 = retrieval(tsX, sk, tnX, nk, *args1)
            r2 = retrieval(tnX, nk, tsX, sk, *args2)
            for name, r in (("s2p", r1), ("p2s", r2)):
                out[f"{name}|{scope}"] = {k: r4(v) for k, v in r.items() if k != "ranks"}
                self.save_preds("R", f"{name}|{scope}", "test", ts if name == "s2p" else tn, None,
                                score=r["ranks"])
        if l3:
            out["L3"] = self.l3(ts, tn)
        self.M["R"] = out
        self.log("R " + json.dumps({k: v.get("MRR") for k, v in out.items() if isinstance(v, dict) and "MRR" in v}))

    def l3(self, ts, tn):
        from full.study import leakutil as U
        from full.study import xview as XV
        st = {u["unit"]: XV.variant(XV.static_tokens(U.load_static(u["unit"]) or {}), "raw") for u in ts}
        nt = {u["unit"]: XV.variant(XV.net_tokens(U.load_net(u["unit"]) or {}), "raw") for u in tn}
        S = np.array([[XV.jacc(st[q["unit"]], nt[g["unit"]]) for g in tn] for q in ts], np.float32)
        qk, gk = [u["unit"] for u in ts], [u["bin"] for u in tn]
        qa, ga = [u["isa"] for u in ts], [u["isa"] for u in tn]
        res = {}
        for scope, s2p_args, p2s_args in (("same_isa", (qa, ga), (ga, qa)), ("full", (), ())):
            res[f"s2p|{scope}"] = XV.summ(XV.ranks(S, qk, gk, *s2p_args))
            res[f"p2s|{scope}"] = XV.summ(XV.ranks(S.T.copy(), gk, qk, *p2s_args))
        res["note"] = "L3 string match (xview.py variant raw: IPs, domains, ports; Jaccard), no learning, no masks"
        return res

    # shortcut probes
    def shortcuts(self):
        D = self.D
        isdet = lambda u: u["corpus"] in ("paired", "iotmal", "msrc", "iotfw")  # noqa: E731
        fu, fX = D.sel("static", lambda u: u["p"] == "fit" and isdet(u))
        cu, _ = D.sel("static", lambda u: u["p"] == "cal" and isdet(u))
        tu, tX = D.sel("static", lambda u: u["p"] == "test" and isdet(u))
        out = {}
        for name, key in (("link_type_only", "linkage"), ("size_only", "sizebin")):
            vals = sorted({str(u[key]) for u in fu + cu + tu})

            def oh(U):
                X = np.zeros((len(U), len(vals)), np.float32)
                for i, u in enumerate(U):
                    X[i, vals.index(str(u[key]))] = 1
                return X
            cls, (pc, pt) = fit_predict("lr", oh(fu), [u["label"] for u in fu], [oh(cu), oh(tu)], self.jobs)
            j = cls.index(1)
            t = best_threshold([u["label"] for u in cu], pc[:, j])
            out[name] = bin_report([u["label"] for u in tu], pt[:, j], t)
            self.save_preds(f"probe-{name}", "lr", "test", tu, [u["label"] for u in tu], score=pt[:, j])
        from sklearn.metrics import roc_auc_score
        for name, corp in (("corpus_id_malware", ("paired", "iotmal", "msrc")),
                           ("corpus_id_all", ("paired", "iotmal", "msrc", "iotfw"))):
            fi = [i for i, u in enumerate(fu) if u["corpus"] in corp]
            ti = [i for i, u in enumerate(tu) if u["corpus"] in corp]
            cls, (P,) = fit_predict("lr", fX[fi], [fu[i]["corpus"] for i in fi], [tX[ti]], self.jobs)
            yt = [tu[i]["corpus"] for i in ti]
            per = {c: r4(roc_auc_score([y == c for y in yt], P[:, k])) for k, c in enumerate(cls)
                   if 0 < sum(y == c for y in yt) < len(yt)}
            out[name] = {"macro_ovr_AUROC": r4(np.mean(list(per.values()))), "per_corpus": per, "n": len(ti),
                         "chance": 0.5}
            self.save_preds(f"probe-{name}", "lr", "test", [tu[i] for i in ti], yt, proba=P, classes=cls)
        self.M["shortcuts"] = out
        self.log("shortcuts " + json.dumps({k: v.get("AUROC", v.get("macro_ovr_AUROC")) for k, v in out.items()}))

    # ------------------------------------------------ F3/F5 additions (each off by default)
    def prevalence(self, pool: Path, prevs=(0.01, 0.001), fprs=(1e-3, 1e-4)):
        """E11: D-ss at realistic prevalence. Negatives = the iotfw exec-pool embeddings of this run (xembed.py dir)
        minus every unit of the run's train and val parts; positives = the test malware. Precision at prevalence
        pi = TPR*pi / (TPR*pi + FPR*(1-pi)) at the cal threshold and at the pool thresholds with FPR 1e-3 / 1e-4."""
        from sklearn.metrics import average_precision_score
        D = self.D
        ids = json.load(open(pool / "ids_static.json"))
        B = np.load(pool / "emb_static.npy", mmap_mode="r")
        drop = {u["unit"] for u in D.S if u["part"] in ("train", "val")}
        keep = [i for i, u in enumerate(ids) if u not in drop]
        bX = np.asarray(B[keep], dtype=np.float32)
        bu = [{"unit": ids[i]} for i in keep]
        isdet = lambda u: u["corpus"] in ("paired", "iotmal", "msrc", "iotfw")  # noqa: E731
        fu, fX = D.sel("static", lambda u: u["p"] == "fit" and isdet(u))
        cu, cX = D.sel("static", lambda u: u["p"] == "cal" and isdet(u))
        tu, tX = D.sel("static", lambda u: u["p"] == "test" and u["label"] == 1 and isdet(u))
        yf, yc = [u["label"] for u in fu], [u["label"] for u in cu]
        chunks = [bX[i:i + 4096] for i in range(0, len(bX), 4096)]
        out = {"n_pool": len(ids), "n_neg": len(bX), "n_dropped_trainval": len(ids) - len(bX), "n_pos": len(tu),
               "note": "negatives: iotfw exec pool minus the run's train/val units; positives: test malware"}
        for m in models():
            cls, P = fit_predict(m, fX, yf, [cX, tX] + chunks, self.jobs)
            j = cls.index(1)
            sc, sp = P[0][:, j], P[1][:, j]
            sb = np.concatenate([x[:, j] for x in P[2:]])
            t = best_threshold(yc, sc)
            srt = np.sort(sb)[::-1]
            thr = {"cal": t}
            for f in fprs:
                k = max(1, int(np.floor(f * len(srt))))
                thr[f"fpr{f:g}"] = float(srt[k - 1]) + 1e-12  # strictly above the k-th highest negative
            y = np.r_[np.ones(len(sp)), np.zeros(len(sb))]
            s_all = np.r_[sp, sb]
            rep = {"AUROC": r4(auroc(y, s_all)), "TPR@1%FPR": r4(tpr_at_fpr(y, s_all)),
                   "TPR@0.1%FPR": r4(tpr_at_fpr(y, s_all, 1e-3)), "TPR@0.01%FPR": r4(tpr_at_fpr(y, s_all, 1e-4))}
            for name, th in thr.items():
                tpr, fpr = float((sp >= th).mean()), float((sb >= th).mean())
                r = {"threshold": r4(th), "TPR": r4(tpr), "FPR": r4(fpr), "n_fp": int((sb >= th).sum())}
                for pi in prevs:
                    prec = tpr * pi / max(1e-12, tpr * pi + fpr * (1 - pi))
                    r[f"prec@{pi:g}"] = r4(prec)
                    r[f"F1@{pi:g}"] = r4(2 * prec * tpr / max(1e-12, prec + tpr))
                rep[name] = r
            for pi in prevs:  # AP with the positives weighted to prevalence pi
                w = np.r_[np.full(len(sp), pi / (1 - pi) * len(sb) / max(1, len(sp))), np.ones(len(sb))]
                rep[f"AP@{pi:g}"] = r4(average_precision_score(y, s_all, sample_weight=w))
            out[m] = rep
            self.save_preds("E11-pool", m, "pool", bu, [0] * len(bu), score=sb)
            self.save_preds("E11-pos", m, "test", tu, [1] * len(tu), score=sp)
            self.log(f"E11 {m}: AUROC {rep['AUROC']} cal TPR {rep['cal']['TPR']} FPR {rep['cal']['FPR']} "
                     f"prec@1% {rep['cal']['prec@0.01']} prec@0.1% {rep['cal']['prec@0.001']}; "
                     f"fpr1e-4 TPR {rep['fpr0.0001']['TPR']}")
        self.M["E11"] = out

    def vendor_holdout(self, pool: Path, splits: Path, pattern: str = "fw-vendor-*.json", key: str = "E10-vendor"):
        """E10 vendor holdout (no encoder retraining): see --vendor-holdout. Also the OpenWrt release-series time
        split (pattern fw-owrt-time.json, key E10-owrt-time): the same rule with the newer OpenWrt series held out."""
        D = self.D
        ids = json.load(open(pool / "ids_static.json"))
        pi = {u: i for i, u in enumerate(ids)}
        B = np.load(pool / "emb_static.npy", mmap_mode="r")
        isdet = lambda u: u["corpus"] in ("paired", "iotmal", "msrc", "iotfw")  # noqa: E731
        fu, fX = D.sel("static", lambda u: u["p"] == "fit" and isdet(u))
        cu, cX = D.sel("static", lambda u: u["p"] == "cal" and isdet(u))
        mu, mX = D.sel("static", lambda u: u["p"] == "test" and u["label"] == 1 and isdet(u))
        out = {"note": "fit/cal without the vendor's iotfw units; benign test = iotfw pool ELF only in the vendor's "
                       "images; positives = test malware; encoder not retrained", "n_pos": len(mu), "per_vendor": {}}
        for f in sorted(splits.glob(pattern)):
            v = f.stem[len("fw-vendor-"):] if f.stem.startswith("fw-vendor-") else f.stem[len("fw-"):]
            sp = json.load(open(f))
            held = sorted(set(sp["test"]["iotfw"]))
            touched = set(held) | {x[0] if isinstance(x, list) else x for x in sp["dropped"]["iotfw"]}
            bi = [pi[u] for u in held if u in pi]
            bX = np.asarray(B[sorted(bi)], dtype=np.float32)
            bu = [{"unit": ids[i]} for i in sorted(bi)]
            kf = [i for i, u in enumerate(fu) if not (u["corpus"] == "iotfw" and u["unit"] in touched)]
            kc = [i for i, u in enumerate(cu) if not (u["corpus"] == "iotfw" and u["unit"] in touched)]
            r = {"n_benign": len(bu), "n_benign_missing_in_pool": len(held) - len(bi),
                 "n_fit_removed": len(fu) - len(kf), "n_cal_removed": len(cu) - len(kc)}
            y = np.r_[np.ones(len(mu)), np.zeros(len(bu))]
            for m in CLF:  # the D-ss model choice (paper) is among the classifiers; kNN on the pool is slow
                rep = {}
                for name, ff, cc in (("holdout", kf, kc), ("reference", list(range(len(fu))), list(range(len(cu))))):
                    cls, (sc, sm, sb) = fit_predict(m, fX[ff], [fu[i]["label"] for i in ff], [cX[cc], mX, bX],
                                                    self.jobs)
                    j = cls.index(1)
                    sc, sm, sb = sc[:, j], sm[:, j], sb[:, j]
                    t = best_threshold([cu[i]["label"] for i in cc], sc)
                    s_all = np.r_[sm, sb]
                    rep[name] = {"AUROC": r4(auroc(y, s_all)), "TPR@1%FPR": r4(tpr_at_fpr(y, s_all)),
                                 "threshold": r4(t), "TPR": r4((sm >= t).mean()), "FPR": r4((sb >= t).mean())}
                    if name == "holdout":
                        self.save_preds(f"{key}:{v}", m, "benign", bu, [0] * len(bu), score=sb)
                        self.save_preds(f"{key}:{v}", m, "test", mu, [1] * len(mu), score=sm)
                r[m] = rep
                self.log(f"{key} {v} {m}: AUROC {rep['holdout']['AUROC']} (reference {rep['reference']['AUROC']}) "
                         f"FPR {rep['holdout']['FPR']} n_benign {len(bu)}")
            out["per_vendor"][v] = r
        self.M[key] = out

    def open_set(self, extra: Path | None, left_out: tuple = (), known=("gafgyt", "mirai", "tsunami")):
        """E12: open-set family detection. Score = 1 - max cosine to the known-family prototypes (normalized mean of
        the fit malware of each known family; 'proto') or 1 - mean cosine to the 10 nearest fit known units ('k10').
        Known test = test malware of a known family; unknown groups = test units of hajime, of each left-out
        family (LOFO), of 'other', and (extra = xembed dir, static) msrc units per raw family name (pnscan,
        redmenshen, lightaidra, standalone). AUROC and AUPR with unknown = positive, per view."""
        from sklearn.metrics import average_precision_score
        D = self.D
        known = tuple(f for f in known if f not in left_out)
        ex = None
        if extra is not None:
            eu = {json.loads(x)["unit"]: json.loads(x) for x in open(extra / "units.jsonl")}
            eids = json.load(open(extra / "ids_static.json"))
            ex = ([eu[u] for u in eids], np.load(extra / "emb_static.npy"))
        mal = lambda u: u["corpus"] in ("paired", "iotmal", "msrc")  # noqa: E731
        out = {"known": list(known), "left_out": list(left_out)}
        for view in ("static", "network"):
            ok = (lambda u: mal(u)) if view == "static" else (lambda u: u["active"] == 1)
            fu, fX = D.sel(view, lambda u: u["p"] == "fit" and ok(u) and u["family"] in known)
            if not len(fu):
                continue
            yf = np.array([u["family"] for u in fu])
            C = np.stack([fX[yf == c].mean(0) for c in known if (yf == c).any()])
            C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)

            def score(X, how):
                if not len(X):
                    return np.zeros(0)
                if how == "proto":
                    return 1 - (X @ C.T).max(1)
                return np.concatenate([1 - np.sort(X[i:i + 2048] @ fX.T, axis=1)[:, -10:].mean(1)
                                       for i in range(0, len(X), 2048)])
            ku, kX = D.sel(view, lambda u: u["p"] == "test" and ok(u) and u["family"] in known)
            groups = {"hajime": D.sel(view, lambda u: u["p"] == "test" and ok(u) and u["family"] == "hajime")}
            for f in left_out:
                groups[f"lofo:{f}"] = D.sel(view, lambda u, f=f: u["p"] == "test" and ok(u) and u["family"] == f)
            if view == "static":
                groups["other"] = D.sel(view, lambda u: u["p"] == "test" and ok(u) and u["family"] == "other")
                if ex is not None:
                    for fam in sorted({u.get("family", "") for u in ex[0] if u.get("corpus") == "msrc"
                                       and u.get("family5") not in known}):
                        i = [k for k, u in enumerate(ex[0]) if u.get("corpus") == "msrc" and u.get("family") == fam
                             and u.get("family5") not in known]
                        groups[f"msrc:{fam}"] = ([ex[0][k] for k in i], ex[1][i])
            res = {"n_fit": len(fu), "n_known_test": len(ku)}
            for how in ("proto", "k10"):
                sk = score(kX, how)
                self.save_preds(f"E12-{view}", how, "test", ku, [0] * len(ku), score=sk)
                for g, (gu, gX) in groups.items():
                    if not len(gu):
                        continue
                    sg = score(gX, how)
                    y = np.r_[np.zeros(len(sk)), np.ones(len(sg))]
                    s_ = np.r_[sk, sg]
                    res.setdefault(how, {})[g] = {"n": len(gu), "AUROC": r4(auroc(y, s_)),
                                                  "AUPR": r4(average_precision_score(y, s_)) if len(sk) else None,
                                                  "median_score": r4(np.median(sg)), "known_median": r4(np.median(sk))}
                    self.save_preds(f"E12-{view}", how, f"unknown:{g}", gu, [1] * len(gu), score=sg)
            out[view] = res
            self.log(f"E12 {view}: " + json.dumps({h: {g: v["AUROC"] for g, v in res.get(h, {}).items()}
                                                   for h in ("proto", "k10")}))
        self.M["E12"] = out

    def fewshot(self, shots=(1, 5, 10, 50), draws=10, classes=("gafgyt", "mirai", "tsunami")):
        """E13: few-shot family classification on the frozen embeddings. Per draw: n fit units per family
        (fam3), sampled with rng(1000 * draw + n); test = all test units of the label set. Models: k1 (1-NN),
        cproto (class prototype), lr. Tasks F-ss, F-pp, F-sp, F-ps (fit view -> test view). Mean and SD of macro-F1
        over the draws; predictions of draw 0 are saved, the shot ids of every draw are in metrics."""
        D = self.D
        mal = lambda u: u["corpus"] in ("paired", "iotmal", "msrc") and u["family"] in classes  # noqa: E731
        act = lambda u: u["active"] == 1 and u["family"] in classes  # noqa: E731
        sets = {"static": {p: D.sel("static", lambda u, p=p: u["p"] == p and mal(u)) for p in ("fit", "test")},
                "network": {p: D.sel("network", lambda u, p=p: u["p"] == p and act(u)) for p in ("fit", "test")}}
        out = {"classes": list(classes), "draws": draws}
        for task, tr, te in (("F-ss", "static", "static"), ("F-pp", "network", "network"),
                             ("F-sp", "static", "network"), ("F-ps", "network", "static")):
            fu, fX = sets[tr]["fit"]
            tu, tX = sets[te]["test"]
            yt = [u["family"] for u in tu]
            byc = {c: [i for i, u in enumerate(fu) if u["family"] == c] for c in classes}
            res = {}
            for n in shots:
                vals = defaultdict(list)
                shot_ids = []
                for d in range(draws):
                    rng = np.random.default_rng(1000 * d + n)
                    idx = [int(i) for c in classes if byc[c] for i in rng.choice(byc[c], min(n, len(byc[c])), replace=False)]
                    shot_ids.append([fu[i]["unit"] for i in idx])
                    yf = [fu[i]["family"] for i in idx]
                    for m in ("k1", "cproto", "lr"):
                        if len(set(yf)) < 2:
                            continue
                        cls, (P,) = fit_predict(m, fX[idx], yf, [tX], self.jobs)
                        pred = [cls[i] for i in P.argmax(1)]
                        vals[m].append(multi_report(yt, pred, list(classes))["macroF1"])
                        if d == 0:
                            self.save_preds(f"E13-{task}-n{n}", m, "test", tu, yt, pred=pred)
                res[f"n{n}"] = {m: {"mean": r4(np.mean(v)), "sd": r4(np.std(v)), "values": v} for m, v in vals.items()}
                res[f"n{n}"]["shots"] = shot_ids
                res[f"n{n}"]["n_avail"] = {c: len(byc[c]) for c in classes}
            res["n_test"] = dict(Counter(yt))
            out[task] = res
            self.log(f"E13 {task}: " + json.dumps({k: {m: v["mean"] for m, v in r.items() if isinstance(v, dict)
                                                       and "mean" in v} for k, r in res.items() if k.startswith("n") and k[1:].isdigit()}))
        self.M["E13"] = out

    VT_BINS = ((0, 4), (5, 9), (10, 19), (20, 29), (30, 39), (40, 49), (50, 99))

    def vt_bins(self):
        """E14: recall of the test malware per VirusTotal engine-count bin (manifest vt_malicious; 'vt_unknown' =
        not in VT) at the D-ss cal threshold (every model) and at the D-ps proto-q100 threshold."""
        want = {(u["corpus"], u["id"]) for u in self.D.S}
        from full import paths as P
        vt = {(r["corpus"], r["id"]): (r["vt_known"], r["vt_malicious"])
              for r in csv.DictReader(open(P.BUILD / "manifest.csv")) if (r["corpus"], r["id"]) in want}

        def bin_of(u):
            k, n = vt.get((u["corpus"], u["id"]), ("", ""))
            if k == "0" or n == "":  # paired: vt_known 0/1; iotmal: vt_known empty, vt_malicious from its scan
                return "vt_unknown"
            n = int(float(n))
            for lo, hi in self.VT_BINS:
                if lo <= n <= hi:
                    return f"{lo}-{hi}" if hi < 99 else f"{lo}+"
            return "vt_unknown"

        def per_bin(tu, st, t):
            res = {}
            for i, u in enumerate(tu):
                if u["label"] != 1:
                    continue
                r = res.setdefault(bin_of(u), {"n": 0, "tp": 0, "by_corpus": Counter()})
                r["n"] += 1
                r["tp"] += int(st[i] >= t)
                r["by_corpus"][u["corpus"]] += 1
            return {b: {"n": r["n"], "TPR": r4(r["tp"] / r["n"]), "by_corpus": dict(r["by_corpus"])}
                    for b, r in sorted(res.items())}
        out = {m: per_bin(tu, st, t) for m, (t, tu, st) in self.det.items()}
        if self.dps is not None:
            out["D-ps:proto-q100"] = per_bin(self.dps[1], self.dps[2], self.dps[0])
        out["bins"] = [f"{lo}-{hi}" if hi < 99 else f"{lo}+" for lo, hi in self.VT_BINS] + ["vt_unknown"]
        out["note"] = "TPR of the test malware per VT engine-count bin at the D-ss cal threshold (and D-ps proto-q100)"
        self.M["E14"] = out
        self.log("E14 lr: " + json.dumps({b: v["TPR"] for b, v in out.get("lr", {}).items()}))

    def close(self):
        self.preds.close()


# ---------------------------------------------------------------- table
def table(M):
    rows = []
    ftasks = sorted(t for t in M if t.startswith("F-"))
    for task in ["D-ss", "D-sp", "D-ps", "D-ps+"] + ftasks:
        for m, v in M.get(task, {}).items():
            md = "knn" if m.startswith("k") else "clf"
            if task == "D-sp":
                for sub in ("all_runs", "active_runs"):
                    rows.append({"task": task, "mode": md, "model": m, "metric": f"F1[{sub}]*", "value": v[sub]["F1"]})
                    rows.append({"task": task, "mode": md, "model": m, "metric": f"recall[{sub}]", "value": v[sub]["recall"]})
                continue
            if task.startswith("D-"):
                for k in ("F1", "AUROC", "TPR@1%FPR"):
                    rows.append({"task": task, "mode": md, "model": m, "metric": k, "value": v.get(k)})
                if task == "D-ss":
                    for k in ("F1", "AUROC", "TPR@1%FPR"):
                        rows.append({"task": task, "mode": md, "model": m, "metric": f"shared_isa_{k}",
                                     "value": v.get("shared_isa", {}).get(k)})
                    rows.append({"task": task, "mode": md, "model": m, "metric": "matched_AUROC",
                                 "value": v["matched"]["AUROC"]})
                    rows.append({"task": task, "mode": md, "model": m, "metric": "matched_caltest_AUROC",
                                 "value": v["matched_caltest"]["AUROC"]})
                    rows.append({"task": task, "mode": md, "model": m, "metric": "source_holdout_AUROC",
                                 "value": v.get("source_holdout", {}).get("mean_AUROC")})
            else:
                rows.append({"task": task, "mode": md, "model": m, "metric": "macroF1", "value": v.get("macroF1")})
                for c, f in (v.get("per_class_F1") or {}).items():
                    rows.append({"task": task, "mode": md, "model": m, "metric": f"F1[{c}]", "value": f})
    for m, v in M.get("D-ss-paired", {}).items():
        md = "knn" if m.startswith("k") else "clf"
        for k in ("F1", "AUROC", "TPR@1%FPR"):
            rows.append({"task": "D-ss-paired", "mode": md, "model": m, "metric": k, "value": v.get(k)})
    for task, per in M.get("family_xfit", {}).items():
        for m, v in per.items():
            md = "knn" if m.startswith("k") else "clf"
            rows.append({"task": task + "-xfit", "mode": md, "model": m, "metric": "macroF1", "value": v.get("macroF1")})
            for c, f in (v.get("per_class_F1") or {}).items():
                rows.append({"task": task + "-xfit", "mode": md, "model": m,
                             "metric": f"F1[{c}] n={v['support'].get(c, 0)}", "value": f})
    for k, v in M.get("R", {}).items():
        if k == "L3":
            for kk, vv in v.items():
                if isinstance(vv, dict):
                    rows.append({"task": "R", "mode": "L3", "model": kk, "metric": "MRR", "value": vv.get("MRR")})
        else:
            rows.append({"task": "R", "mode": "emb", "model": k, "metric": "MRR", "value": v.get("MRR")})
    for k, v in M.get("shortcuts", {}).items():
        rows.append({"task": "probe", "mode": "-", "model": k, "metric": "AUROC",
                     "value": v.get("AUROC", v.get("macro_ovr_AUROC"))})
    rows += table_extra(M)
    return rows


def table_extra(M):
    """Rows of the F3/F5 additions (only present when their flags are on)."""
    rows = []
    md = lambda m: "knn" if m.startswith("k") else "clf"  # noqa: E731
    for m, v in (M.get("E11") or {}).items():
        if isinstance(v, dict):
            rows.append({"task": "E11", "mode": md(m), "model": m, "metric": "AUROC", "value": v["AUROC"]})
            for th in ("cal", "fpr0.001", "fpr0.0001"):
                for k in ("TPR", "FPR", "prec@0.01", "prec@0.001"):
                    rows.append({"task": "E11", "mode": md(m), "model": m, "metric": f"{k}[{th}]", "value": v[th][k]})
    for view in ("static", "network"):
        for how, groups in ((M.get("E12") or {}).get(view) or {}).items():
            if isinstance(groups, dict):
                for g, v in groups.items():
                    rows.append({"task": f"E12-{view}", "mode": "dist", "model": how, "metric": f"AUROC[{g}]",
                                 "value": v["AUROC"]})
    for task, res in (M.get("E13") or {}).items():
        if isinstance(res, dict):
            for n, r in res.items():
                if n.startswith("n") and n[1:].isdigit():
                    for m, v in r.items():
                        if isinstance(v, dict) and "mean" in v:
                            rows.append({"task": f"E13-{task}", "mode": md(m), "model": m, "metric": f"macroF1[{n}]",
                                         "value": v["mean"]})
    for m, per in (M.get("E14") or {}).items():
        if isinstance(per, dict):
            for b, v in per.items():
                rows.append({"task": "E14", "mode": md(m), "model": m, "metric": f"TPR[{b}]", "value": v["TPR"]})
    if M.get("loao"):
        for r in table({k: v for k, v in M["loao"].items() if k not in ("isa", "note", "parts")}):
            rows.append({**r, "task": f"LOAO:{r['task']}"})
    return rows


def git_hash():
    root = Path(__file__).resolve().parents[2]
    try:
        h = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=10).stdout.strip()
        if len(h) == 40:  # "HEAD" when a parent dir without commits holds the code copy (GPU server)
            return h
    except (OSError, subprocess.SubprocessError):
        pass
    p = root / "GIT_COMMIT"
    return p.read_text().strip() if p.exists() else "unknown"


def loao_pass(run: Path, a, out: Path, log) -> dict:
    """LOAO: the same tasks with the test malware (static and runs) of the left-out ISA only; cal, fit and the test
    iotfw stay (the detection FPR is on all test iotfw). No cross-fitting, mix heads or probes in this pass."""
    D = Data(run, a.eval_on)
    for u in D.S + D.N:
        if u["p"] == "test" and u["label"] == 1 and u["isa"] not in a.loao.split(","):
            u["p"] = "loao_out"
    parts = Counter((u["view"], u["p"]) for u in D.S + D.N)
    log(f"LOAO {a.loao}: units {dict(parts)}")
    E = Eval(D, out, a.jobs, lambda *x: log("LOAO", *x), preds="preds_loao.jsonl.gz")
    E.detection()
    E.pcap_to_static()
    for ls in a.label_sets.split(","):
        E.family(ls)
    E.retrieval(not a.no_l3)
    E.close()
    return {"isa": a.loao, "note": "test malware of the left-out ISA only; fit, cal and test iotfw unchanged",
            "parts": {f"{v}|{p}": n for (v, p), n in sorted(parts.items())}, **E.M}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--jobs", type=int, default=8, help="LightGBM threads (deterministic=True: no effect on results)")
    ap.add_argument("--eval-on", default="test", choices=("test", "val"),
                    help="val: cut val in two halves by nd_group (thresholds / report) and keep test closed "
                         "(model choice before the test pass)")
    ap.add_argument("--label-sets", default="fam5,fam3,fam2", help="family label sets (fam5, fam3, fam2)")
    ap.add_argument("--no-xfit", action="store_true", help="skip the cross-fitted family tasks on cal + test")
    ap.add_argument("--no-l3", action="store_true", help="skip the L3 string-match baseline (needs the features)")
    g = ap.add_argument_group("F3/F5 additions (off by default; the default output is unchanged)")
    g.add_argument("--loao", default=None, help="LOAO: also report the tasks with the test malware of this ISA (or comma list) only "
                   "(metrics key 'loao', preds_loao.jsonl.gz); the full-test metrics stay as they are")
    g.add_argument("--pool", default=None, help="E11: xembed.py dir of the iotfw exec pool (this run)")
    g.add_argument("--open-set", action="store_true", help="E12: open-set AUROC (distance to known prototypes)")
    g.add_argument("--open-extra", default=None, help="E12: xembed.py dir with extra static units (msrc val/test)")
    g.add_argument("--left-out", default="", help="E12: comma list of left-out families (LOFO runs)")
    g.add_argument("--fewshot", action="store_true", help="E13: few-shot 1/5/10/50 (k1, cproto, lr)")
    g.add_argument("--vt-bins", action="store_true", help="E14: TPR per VT engine-count bin")
    g.add_argument("--vendor-holdout", action="store_true", help="E10: iotfw vendor holdout (needs --pool)")
    g.add_argument("--splits", default=None, help="E10: dir of the fw-vendor-*.json splits (default WORK/data/build/splits)")
    g.add_argument("--only", action="store_true", help="run only the additions asked for (E14 also runs D-ss/D-ps)")
    a = ap.parse_args()
    run = Path(a.run)
    out, i = run / "xeval", 1
    while True:
        try:
            out.mkdir()
            break
        except FileExistsError:
            i += 1
            out = run / f"xeval-{i}"
    logf = open(out / "log.txt", "a")

    def log(*x):
        m = time.strftime("%H:%M:%S ") + " ".join(map(str, x))
        print(m, flush=True)
        logf.write(m + "\n")
        logf.flush()
    json.dump({"args": vars(a), "git": git_hash(), "out": str(out), "host": os.uname().nodename,
               "threads": os.environ.get("OMP_NUM_THREADS"), "started": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(out / "config.json", "w"), indent=1)
    t0 = time.time()
    D = Data(run, a.eval_on)
    parts = Counter((u["view"], u["p"]) for u in D.S + D.N)
    log(f"units {dict(parts)}")
    E = Eval(D, out, a.jobs, log)
    if not a.only or a.vt_bins:
        E.detection()
        E.pcap_to_static()
    if not a.only:
        for ls in a.label_sets.split(","):
            E.family(ls)
            E.family_mix(ls)
            if not a.no_xfit:
                E.family_xfit(ls=ls)
        E.retrieval(not a.no_l3)
        E.shortcuts()
    if a.pool and not a.vendor_holdout:
        E.prevalence(Path(a.pool))
    if a.vendor_holdout:
        from full import paths as PATHS
        sp = Path(a.splits) if a.splits else PATHS.SPLITS
        E.vendor_holdout(Path(a.pool), sp)
        E.vendor_holdout(Path(a.pool), sp, "fw-owrt-time.json", "E10-owrt-time")
    if a.open_set:
        E.open_set(Path(a.open_extra) if a.open_extra else None, tuple(x for x in a.left_out.split(",") if x))
    if a.fewshot:
        E.fewshot()
    if a.vt_bins:
        E.vt_bins()
    E.close()
    if a.loao:
        E.M["loao"] = loao_pass(run, a, out, log)
    E.M["parts"] = {f"{v}|{p}": n for (v, p), n in sorted(parts.items())}
    json.dump(E.M, open(out / "metrics.json", "w"), indent=1, sort_keys=True)
    rows = table(E.M)
    with open(out / "table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["task", "mode", "model", "metric", "value"])
        w.writeheader()
        w.writerows(rows)
    prev = run / ("xeval" if i == 2 else f"xeval-{i - 1}")
    first = prev / "metrics.json"  # the previous call
    if out.name != "xeval" and first.exists():
        same = json.load(open(first)) == json.load(open(out / "metrics.json"))
        json.dump({"identical": same, "compared_with": str(first)}, open(out / "compare.json", "w"), indent=1)
        log(f"rerun identical to {first}: {same}")
    log(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
