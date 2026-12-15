"""Stage 2 analysis of the frozen embeddings (no model): heads, cross-view CCA, shortcut audit.

Inputs: the newest run dir runs/*-s2-<spec>/ for each spec in <data>/specs.json (embed_frozen.py
--views ...), and <data>/meta.jsonl + tokstats.json (stage2_build.py).
All numbers are on the VAL split (train = reference / fit set). The test split stays for Stage 4.

Per static spec (S groups alone, "all" formats x budgets):
  det     malware (paired + static_only) vs benign: logistic probe (lr) and cosine kNN (k=10); AUROC, F1
          + slices UPX / no-UPX malware vs all benign, + det_noupx (UPX binaries removed from fit and val)
  famS    C family (mirai/gafgyt/tsunami/other) on static_only: lr + kNN, macro-F1
  campS   C2 campaign 1-NN on paired binaries (query campaign must have a train member)
  srcB    benign source (bg14k/iotben/iotfw) from static, lr acc vs majority, also without x86_64
  corpus  3-way corpus (paired/static_only/benign) lr acc, vs the UPX flag alone
  ndup    max cosine val->train (benign->benign, malware->malware, all), raw and centered (train mean
          removed); det AUROC after dropping val samples with centered max cosine to any train sample > 0.99
Per network spec (active runs only = >= 1 non-noise packet):
  famN    weak family (weak_labels.csv) lr + kNN, macro-F1
  campN   campaign 1-NN (note: the campaign keys are the N2 raw IPs/domains, so N2raw is a label leak)
  arch    architecture group from the network embedding, lr acc vs majority
Cross-view (static spec x network spec):
  zs      zero-shot cosine retrieval of the frozen embeddings (s2n, n2s; R@1/5/10, MRR)
  cca     regularized CCA fit on train pairs (static of the binary, each active run); PCA dim and k
          chosen on an inner 80/20 binary split of train; R@1/5/10, MRR on val
  Pairs: every single group x every single group (+ all), and each serialization spec x the default
  text of the other view. all x all also: same-arch gallery and noise-only binaries (all runs).
S8 probe (Ghidra subset, all splits): 5-fold CV of det (lr, kNN) and C family, S8 vs S5 on the same binaries.

Outputs (a new run dir runs/<date>-<name>/): config.json (git, seed, input runs), metrics.json,
scores/<variant>/scores.npz (compare.py format, part "val"), compare/*.json (paired bootstrap),
log.txt, split.json (copy), meta.jsonl and tokstats.json (copies).

Run:  $PY src/feas/stage2_eval.py --data $WORK/data/stage2 --runs-dir $RUNS --name stage2-eval --jobs 24
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare as CMP  # noqa: E402
import model as M  # noqa: E402
from evaluate import bin_metrics, knn_vote, logreg, multi_metrics, retrieval, summarize_ranks  # noqa: E402

PART = "val"
NDUP_T = 0.99
MIN_SUP = 5
DEF_S, DEF_N = "sall-kv-1024", "nall-kv-512"


# ------------------------------------------------------------------ data
class Meta:
    def __init__(self, path):
        self.rows = [json.loads(x) for x in open(path) if x.strip()]
        self.bin = {}
        self.runs_of = defaultdict(list)
        for r in self.rows:
            k = M.binary_key(r)
            self.bin.setdefault(k, r)
            if r["corpus"] == "paired":
                self.runs_of[k].append(r)
        self.row = {r["id"]: r for r in self.rows}
        for k, b in self.bin.items():
            b["_any_active"] = any(x["active"] for x in self.runs_of.get(k, []))


def find_run(runs_dir, name):
    ds = sorted(d for d in glob.glob(os.path.join(runs_dir, f"????-??-??-????-{name}*"))
                if os.path.basename(d).split("-", 4)[4] in (name,) or
                os.path.basename(d).split("-", 4)[4].rsplit("-", 1)[0] == name and
                os.path.basename(d).rsplit("-", 1)[1].isdigit())
    ds = [d for d in ds if os.path.exists(os.path.join(d, "done.json"))]
    return ds[-1] if ds else None


def load_emb(run, view):
    E = np.load(os.path.join(run, f"emb_{view}.npy"))
    ids = json.load(open(os.path.join(run, f"ids_{view}.json")))
    nt = json.load(open(os.path.join(run, f"ntok_{view}.json")))
    return E, {k: i for i, k in enumerate(ids)}, nt, ids


def take(E, idx, keys):
    return E[[idx[k] for k in keys]] if keys else np.zeros((0, E.shape[1]), np.float32)


# ------------------------------------------------------------------ heads
def det_block(Xtr, ytr, Xte, yte, ids, scores, name):
    out = {}
    for m, fn in (("lr", logreg), ("knn", knn_vote)):
        cl, P = fn(Xtr, ytr.tolist() if m == "knn" else ytr, Xte)
        p = P[:, cl.index(1)]
        out[m] = bin_metrics(yte, p)
        if scores is not None:
            scores[f"{PART}__det__{name}{m}__ids"] = np.array(ids, dtype=str)
            scores[f"{PART}__det__{name}{m}__y"] = yte
            scores[f"{PART}__det__{name}{m}__score"] = p
        out[m + "_p"] = p
    return out


def cls_block(Xtr, ytr, Xte, yte, ids, scores, tag):
    out = {}
    if len(set(ytr)) < 2 or not len(yte):
        return {"skipped": True}
    for m, fn in (("lr", logreg), ("knn", knn_vote)):
        cl, P = fn(Xtr, list(ytr), Xte)
        pred = [cl[j] for j in P.argmax(1)]
        out[m] = multi_metrics(list(yte), pred)
        # macro-F1 over the classes with >= MIN_SUP val samples (one tsunami run decides the plain macro-F1)
        main = sorted(c for c, n in Counter(yte).items() if n >= MIN_SUP)
        out[m]["macroF1_main"] = float(np.mean([out[m]["per_class_F1"][c] for c in main])) if main else None
        out[m]["main_classes"] = main
        if scores is not None:
            scores[f"{PART}__{tag}__{m}__ids"] = np.array(ids, dtype=str)
            scores[f"{PART}__{tag}__{m}__y"] = np.array(yte, dtype=str)
            scores[f"{PART}__{tag}__{m}__pred"] = np.array(pred, dtype=str)
    return out


def nn1(Xtr, ytr, Xq, yq, qids, scores, tag):
    """1-NN label (campaign). Queries whose label has no train member are dropped."""
    have = set(ytr)
    sel = [i for i, y in enumerate(yq) if y in have]
    if not sel or not len(Xtr):
        return {"n": 0}
    Q = Xq[sel]
    j = (Q @ Xtr.T).argmax(1)
    pred = [ytr[x] for x in j]
    y = [yq[i] for i in sel]
    acc = float(np.mean([a == b for a, b in zip(pred, y)]))
    maj = Counter(ytr).most_common(1)[0][0]
    if scores is not None:
        scores[f"{PART}__{tag}__nn1__ids"] = np.array([qids[i] for i in sel], dtype=str)
        scores[f"{PART}__{tag}__nn1__y"] = np.array(y, dtype=str)
        scores[f"{PART}__{tag}__nn1__pred"] = np.array(pred, dtype=str)
    return {"n": len(sel), "acc": acc, "majority_acc": float(np.mean([maj == t for t in y])),
            "n_labels": len(set(y))}


def lr_acc(Xtr, ytr, Xte, yte):
    cl, P = logreg(Xtr, list(ytr), Xte)
    pred = [cl[j] for j in P.argmax(1)]
    maj = Counter(ytr).most_common(1)[0][0]
    return {"n": len(yte), "acc": float(np.mean([a == b for a, b in zip(pred, yte)])),
            "majority_acc": float(np.mean([maj == t for t in yte])),
            "macroF1": multi_metrics(list(yte), pred)["macroF1"], "n_classes": len(set(yte))}


# ------------------------------------------------------------------ static tasks
def static_tasks(md, E, idx, scores, full=True):
    B = md.bin
    out = {}
    split = lambda s: [k for k in idx if B[k]["split"] == s]  # noqa: E731
    tr, va = split("train"), split(PART)
    mal = lambda k: 0 if B[k]["corpus"] == "benign" else 1  # noqa: E731
    Xtr, Xva = take(E, idx, tr), take(E, idx, va)
    ytr, yva = np.array([mal(k) for k in tr]), np.array([mal(k) for k in va])
    d = det_block(Xtr, ytr, Xva, yva, va, scores, "")
    sl = {}
    upx = np.array([bool(B[k]["upx"]) for k in va])
    for m in ("lr", "knn"):
        p = d.pop(m + "_p")
        sl[m] = {"upx_malware": bin_metrics(yva[(yva == 0) | upx], p[(yva == 0) | upx]),
                 "noupx_malware": bin_metrics(yva[(yva == 0) | ~upx], p[(yva == 0) | ~upx])}
        for c in ("paired", "static_only"):
            s = (yva == 0) | np.array([B[k]["corpus"] == c for k in va])
            sl[m][c] = bin_metrics(yva[s], p[s])
        d[m + "_p"] = p
    out["det"] = {k: v for k, v in d.items() if not k.endswith("_p")}
    out["det_slices"] = sl
    # fit and evaluate without UPX binaries
    tr2 = [k for k in tr if not B[k]["upx"]]
    va2 = [k for k in va if not B[k]["upx"]]
    d2 = det_block(take(E, idx, tr2), np.array([mal(k) for k in tr2]), take(E, idx, va2),
                   np.array([mal(k) for k in va2]), va2, scores, "noupx_")
    out["det_noupx"] = {k: v for k, v in d2.items() if not k.endswith("_p")}
    # family (C labels)
    ftr = [k for k in tr if B[k]["corpus"] == "static_only"]
    fva = [k for k in va if B[k]["corpus"] == "static_only"]
    out["famS"] = cls_block(take(E, idx, ftr), [B[k]["family_c"] for k in ftr], take(E, idx, fva),
                            [B[k]["family_c"] for k in fva], fva, scores, "famS")
    # campaign 1-NN (paired binaries)
    ctr = [k for k in tr if B[k]["corpus"] == "paired" and B[k]["campaign"]]
    cva = [k for k in va if B[k]["corpus"] == "paired" and B[k]["campaign"]]
    out["campS"] = nn1(take(E, idx, ctr), [B[k]["campaign"] for k in ctr], take(E, idx, cva),
                       [B[k]["campaign"] for k in cva], cva, scores, "campS")
    if not full:
        return out
    # benign source
    btr = [k for k in tr if B[k]["corpus"] == "benign"]
    bva = [k for k in va if B[k]["corpus"] == "benign"]
    out["srcB"] = lr_acc(take(E, idx, btr), [B[k]["source"] for k in btr], take(E, idx, bva),
                         [B[k]["source"] for k in bva])
    btr2 = [k for k in btr if B[k]["arch"] != "x86_64"]
    bva2 = [k for k in bva if B[k]["arch"] != "x86_64"]
    out["srcB_no_x86_64"] = lr_acc(take(E, idx, btr2), [B[k]["source"] for k in btr2], take(E, idx, bva2),
                                   [B[k]["source"] for k in bva2])
    # corpus 3-way, and the UPX flag alone
    out["corpus"] = lr_acc(Xtr, [B[k]["corpus"] for k in tr], Xva, [B[k]["corpus"] for k in va])
    out["corpus_noupx"] = lr_acc(take(E, idx, tr2), [B[k]["corpus"] for k in tr2], take(E, idx, va2),
                                 [B[k]["corpus"] for k in va2])
    # near-duplicates. The frozen embeddings are anisotropic (raw cosine of unrelated texts ~0.97), so the
    # dedup rule uses the centered cosine (train mean removed, renormalized); raw values are kept for reference.
    q = lambda x: {f"p{p}": float(np.percentile(x, p)) for p in (1, 10, 50, 90)} | {  # noqa: E731
        f"gt{t}": float((x > t).mean()) for t in (0.9, 0.95, 0.99, 0.995, 0.999)}
    ben_v = yva == 0
    ben_t = ytr == 0
    mu = Xtr.mean(0)
    nrm = lambda X: (X - mu) / np.maximum(np.linalg.norm(X - mu, axis=1, keepdims=True), 1e-9)  # noqa: E731
    nd = {"threshold": NDUP_T, "rule": "centered cosine"}
    for tag, (A, T) in (("raw", (Xva, Xtr)), ("centered", (nrm(Xva), nrm(Xtr)))):
        nd[tag] = {"maxcos_benign_to_benign": q((A[ben_v] @ T[ben_t].T).max(1)),
                   "maxcos_malware_to_malware": q((A[~ben_v] @ T[~ben_t].T).max(1)),
                   "maxcos_all": q((A @ T.T).max(1))}
        if tag == "centered":
            mx = (A @ T.T).max(1)
    keep = mx <= NDUP_T
    nd |= {"n_kept": int(keep.sum()), "n_dropped_benign": int((~keep & ben_v).sum()),
           "n_dropped_malware": int((~keep & ~ben_v).sum())}
    for m in ("lr", "knn"):
        nd[m] = bin_metrics(yva[keep], d[m + "_p"][keep])
    # benign group overlap (build variants of one package / firmware)
    gtr = {B[k]["group"] for k in btr if B[k]["group"]}
    gin = np.array([B[k]["group"] in gtr for k in va])
    keep_g = ~(ben_v & gin)
    nd["benign_val_in_train_group"] = int((ben_v & gin).sum())
    nd["n_benign_val"] = int(ben_v.sum())
    for m in ("lr", "knn"):
        nd[m + "_group_dedup"] = bin_metrics(yva[keep_g], d[m + "_p"][keep_g])
    out["ndup"] = nd
    return out


def upx_flag_audit(md):
    B = md.bin
    out = {"upx_rate": {}}
    for c in ("paired", "static_only", "benign"):
        ks = [k for k, b in B.items() if b["corpus"] == c]
        out["upx_rate"][c] = {"n": len(ks), "upx": int(sum(B[k]["upx"] for k in ks)),
                              "rate": float(np.mean([B[k]["upx"] for k in ks]))}
    va = [k for k, b in B.items() if b["split"] == PART]
    y = np.array([0 if B[k]["corpus"] == "benign" else 1 for k in va])
    f = np.array([float(B[k]["upx"]) for k in va])
    out["det_by_upx_flag_alone"] = bin_metrics(y, f)
    # corpus from the UPX flag alone: best rule = majority corpus per flag value (fit on train)
    tr = [k for k, b in B.items() if b["split"] == "train"]
    rule = {}
    for v in (False, True):
        cs = [B[k]["corpus"] for k in tr if bool(B[k]["upx"]) == v]
        rule[v] = Counter(cs).most_common(1)[0][0]
    pred = [rule[bool(B[k]["upx"])] for k in va]
    out["corpus_by_upx_flag_alone_acc"] = float(np.mean([p == B[k]["corpus"] for p, k in zip(pred, va)]))
    out["corpus_majority_acc"] = float(np.mean([B[k]["corpus"] == Counter(B[x]["corpus"] for x in tr)
                                                .most_common(1)[0][0] for k in va]))
    return out


# ------------------------------------------------------------------ network tasks
def net_tasks(md, E, idx, scores):
    R = md.row
    out = {}
    act = lambda s: [i for i in idx if R[i]["split"] == s and R[i]["active"]]  # noqa: E731
    tr, va = act("train"), act(PART)
    Xtr, Xva = take(E, idx, tr), take(E, idx, va)
    ftr = [i for i in tr if R[i]["weak_family"]]
    fva = [i for i in va if R[i]["weak_family"]]
    out["famN"] = cls_block(take(E, idx, ftr), [R[i]["weak_family"] for i in ftr], take(E, idx, fva),
                            [R[i]["weak_family"] for i in fva], fva, scores, "famN")
    ctr = [i for i in tr if R[i]["campaign"]]
    cva = [i for i in va if R[i]["campaign"]]
    out["campN"] = nn1(take(E, idx, ctr), [R[i]["campaign"] for i in ctr], take(E, idx, cva),
                       [R[i]["campaign"] for i in cva], cva, scores, "campN")
    out["arch"] = lr_acc(Xtr, [R[i]["arch"] for i in tr], Xva, [R[i]["arch"] for i in va])
    # distinct texts are not visible here; count distinct embeddings as a degeneracy check
    out["n_distinct_val_emb"] = int(len({tuple(np.round(x, 4)) for x in Xva}))
    out["n_val_active_runs"] = len(va)
    return out


# ------------------------------------------------------------------ cross-view
def inv_sqrt(C):
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, 1e-8)
    return (V / np.sqrt(w)) @ V.T


def cca_pre(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    return (mx, my, np.linalg.svd(X - mx, full_matrices=False)[2], np.linalg.svd(Y - my, full_matrices=False)[2])


def cca_fit(X, Y, pdim, k, reg=0.1, pre=None):
    mx, my, Vx, Vy = pre if pre is not None else cca_pre(X, Y)
    Xc, Yc = X - mx, Y - my
    pdim = min(pdim, len(X) - 1, X.shape[1])
    Ux, Uy = Vx[:pdim].T, Vy[:pdim].T
    A, Bm = Xc @ Ux, Yc @ Uy
    n = len(A)
    Caa, Cbb, Cab = A.T @ A / n, Bm.T @ Bm / n, A.T @ Bm / n
    Caa += reg * np.trace(Caa) / pdim * np.eye(pdim)
    Cbb += reg * np.trace(Cbb) / pdim * np.eye(pdim)
    Wa, Wb = inv_sqrt(Caa), inv_sqrt(Cbb)
    U, s, Vt = np.linalg.svd(Wa @ Cab @ Wb)
    k = min(k, pdim)
    return {"mx": mx, "my": my, "Px": Ux @ Wa @ U[:, :k], "Py": Uy @ Wb @ Vt.T[:, :k], "rho": s[:k]}


def cca_apply(m, X, view):
    Z = (X - m["mx"]) @ m["Px"] if view == "s" else (X - m["my"]) @ m["Py"]
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)


def pairs_of(md, sidx, nidx, split, active_only=True):
    R = md.row
    runs = [i for i in nidx if R[i]["split"] == split and (R[i]["active"] or not active_only)]
    keys = [M.binary_key(R[i]) for i in runs]
    return runs, keys


def ret_both(Qs, skeys, Gn, nkeys, sarch=None, narch=None):
    s2n = retrieval(Qs, skeys, Gn, nkeys, sarch, narch)
    n2s = retrieval(Gn, nkeys, Qs, skeys, narch, sarch)
    return s2n, n2s


def strip(m):
    r = dict(m)
    r.pop("ranks", None)
    return r


def cross(md, Es, sidx, En, nidx, scores=None, extra=False, seed=0):
    out = {}
    R, B = md.row, md.bin
    trr, trk = pairs_of(md, sidx, nidx, "train")
    var, vak = pairs_of(md, sidx, nidx, PART)
    vbin = sorted(set(vak), key=vak.index)
    Svb, Nva = take(Es, sidx, vbin), take(En, nidx, var)
    # zero-shot
    s2n, n2s = ret_both(Svb, vbin, Nva, vak)
    out["zs"] = {"s2n": strip(s2n), "n2s": strip(n2s)}
    # CCA: choose (pdim, k) on an inner split of the train binaries
    rng = np.random.default_rng(seed)
    tb = sorted(set(trk))
    rng.shuffle(tb)
    inner = set(tb[: int(0.2 * len(tb))])
    Xs, Yn = take(Es, sidx, trk), take(En, nidx, trr)
    fit = np.array([k not in inner for k in trk])
    ib = sorted(inner)
    irr = [r for r, k in zip(trr, trk) if k in inner]
    irk = [k for k in trk if k in inner]
    best, grid = None, {}
    pre = cca_pre(Xs[fit], Yn[fit])
    for pdim in (64, 128, 256):
        for k in (8, 16, 32, 64):
            if k > pdim:
                continue
            m = cca_fit(Xs[fit], Yn[fit], pdim, k, pre=pre)
            a, _ = ret_both(cca_apply(m, take(Es, sidx, ib), "s"), ib, cca_apply(m, take(En, nidx, irr), "n"), irk)
            grid[f"{pdim}/{k}"] = a["MRR"]
            if best is None or a["MRR"] > best[0]:
                best = (a["MRR"], pdim, k)
    m = cca_fit(Xs, Yn, best[1], best[2])
    Zs, Zn = cca_apply(m, Svb, "s"), cca_apply(m, Nva, "n")
    s2n, n2s = ret_both(Zs, vbin, Zn, vak)
    out["cca"] = {"s2n": strip(s2n), "n2s": strip(n2s), "pdim": best[1], "k": best[2],
                  "inner_MRR": best[0], "rho_top5": [float(x) for x in m["rho"][:5]], "n_train_pairs": len(trr)}
    if scores is not None:
        for tag, (a, b) in (("zs", ret_both(Svb, vbin, Nva, vak)), ("cca", (s2n, n2s))):
            scores[f"{PART}__ret__{tag}s2n__ids"] = np.array(vbin, dtype=str)
            scores[f"{PART}__ret__{tag}s2n__rank"] = a["ranks"]
            scores[f"{PART}__ret__{tag}n2s__ids"] = np.array(var, dtype=str)
            scores[f"{PART}__ret__{tag}n2s__rank"] = b["ranks"]
    if extra:
        sa = [B[k]["arch"] for k in vbin]
        na = [R[i]["arch"] for i in var]
        for tag, (Q, G) in (("zs", (Svb, Nva)), ("cca", (Zs, Zn))):
            a, b = ret_both(Q, vbin, G, vak, sa, na)
            out[tag]["s2n_same_arch"], out[tag]["n2s_same_arch"] = strip(a), strip(b)
        # all runs (active + silent) of all val paired binaries; slices by binary activity
        allr, allk = pairs_of(md, sidx, nidx, PART, active_only=False)
        ab = sorted(set(allk), key=allk.index)
        for tag in ("zs", "cca"):
            Q = take(Es, sidx, ab)
            G = take(En, nidx, allr)
            if tag == "cca":
                Q, G = cca_apply(m, Q, "s"), cca_apply(m, G, "n")
            a = retrieval(Q, ab, G, allk)
            ranks = a.pop("ranks")
            act = np.array([B[k]["bin_activity"] for k in ab])
            sl = {}
            for v in ("active", "noise"):
                s = strip(summarize_ranks(ranks[act == v]))
                sl[v] = s
            out[tag]["s2n_all_runs"] = a | {"by_bin_activity": sl, "gallery": len(allr)}
        out["chance_R@10_s2n"] = float(min(1.0, 10 / max(1, len(var))))
    out["n_val_queries_s"] = len(vbin)
    out["n_val_runs"] = len(var)
    return out


# ------------------------------------------------------------------ S8 probe
def probe_cv(md, E, idx, scores, folds=5, seed=0):
    from sklearn.model_selection import StratifiedKFold
    B = md.bin
    keys = sorted(idx)
    y = np.array([0 if B[k]["corpus"] == "benign" else 1 for k in keys])
    X = take(E, idx, keys)
    out = {"n": len(keys), "n_by_corpus": dict(Counter(B[k]["corpus"] for k in keys))}
    oof = {"lr": np.zeros(len(keys)), "knn": np.zeros(len(keys))}
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        for m, fn in (("lr", logreg), ("knn", knn_vote)):
            cl, P = fn(X[tr], y[tr].tolist() if m == "knn" else y[tr], X[te])
            oof[m][te] = P[:, cl.index(1)]
    for m in ("lr", "knn"):
        out["det_" + m] = bin_metrics(y, oof[m])
        scores[f"{PART}__det__{m}__ids"] = np.array(keys, dtype=str)
        scores[f"{PART}__det__{m}__y"] = y
        scores[f"{PART}__det__{m}__score"] = oof[m]
    fk = [k for k in keys if B[k]["corpus"] == "static_only"]
    fy = np.array([B[k]["family_c"] for k in fk])
    keepc = {c for c, n in Counter(fy).items() if n >= folds}
    fk = [k for k, c in zip(fk, fy) if c in keepc]
    fy = np.array([B[k]["family_c"] for k in fk])
    Xf = take(E, idx, fk)
    pred = {"lr": np.empty(len(fk), dtype=object), "knn": np.empty(len(fk), dtype=object)}
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(Xf, fy):
        for m, fn in (("lr", logreg), ("knn", knn_vote)):
            cl, P = fn(Xf[tr], list(fy[tr]), Xf[te])
            pred[m][te] = [cl[j] for j in P.argmax(1)]
    for m in ("lr", "knn"):
        out["famS_" + m] = multi_metrics(list(fy), list(pred[m]))
        scores[f"{PART}__famS__{m}__ids"] = np.array(fk, dtype=str)
        scores[f"{PART}__famS__{m}__y"] = fy.astype(str)
        scores[f"{PART}__famS__{m}__pred"] = pred[m].astype(str)
    return out


# ------------------------------------------------------------------ workers
G = {}


def _init(data, runs):
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    G["md"] = Meta(os.path.join(data, "meta.jsonl"))
    G["runs"] = runs


def _emb(spec, view):
    key = (spec, view)
    if key not in G:
        G[key] = load_emb(G["runs"][spec], view)
    return G[key]


def hard_trunc(nt, maxlen):
    return float(np.mean([n >= maxlen for n in nt]))


def w_static(args):
    spec, outdir, full = args
    E, idx, nt, _ = _emb(spec, "static")
    sc = {}
    cfg = json.load(open(os.path.join(G["runs"][spec], "config.json")))
    res = static_tasks(G["md"], E, idx, sc, full)
    En, nidx, _, _ = _emb(DEF_N, "net")
    res["cross_default"] = cross(G["md"], E, idx, En, nidx, sc)
    res["ntok"] = {"p50": float(np.median(nt)), "max_len": cfg["args"]["max_static"],
                   "hard_trunc_rate": hard_trunc(nt, cfg["args"]["max_static"])}
    os.makedirs(os.path.join(outdir, "scores", spec), exist_ok=True)
    np.savez_compressed(os.path.join(outdir, "scores", spec, "scores.npz"), **sc)
    return spec, res


def w_net(args):
    spec, outdir = args
    E, idx, nt, _ = _emb(spec, "net")
    sc = {}
    cfg = json.load(open(os.path.join(G["runs"][spec], "config.json")))
    res = net_tasks(G["md"], E, idx, sc)
    Es, sidx, _, _ = _emb(DEF_S, "static")
    res["cross_default"] = cross(G["md"], Es, sidx, E, idx, sc, extra=(spec == DEF_N))
    res["ntok"] = {"p50": float(np.median(nt)), "max_len": cfg["args"]["max_net"],
                   "hard_trunc_rate": hard_trunc(nt, cfg["args"]["max_net"])}
    os.makedirs(os.path.join(outdir, "scores", spec), exist_ok=True)
    np.savez_compressed(os.path.join(outdir, "scores", spec, "scores.npz"), **sc)
    return spec, res


def w_pair(args):
    s, n = args
    Es, sidx, _, _ = _emb(s, "static")
    En, nidx, _, _ = _emb(n, "net")
    return (s, n), cross(G["md"], Es, sidx, En, nidx)


def w_probe(args):
    spec, outdir = args
    E, idx, _, _ = _emb(spec, "static")
    sc = {}
    res = probe_cv(G["md"], E, idx, sc)
    os.makedirs(os.path.join(outdir, "scores", spec), exist_ok=True)
    np.savez_compressed(os.path.join(outdir, "scores", spec, "scores.npz"), **sc)
    return spec, res


# Paired bootstrap comparisons (A, B): close calls for the Stage 3 shortlist.
def comparisons(specs):
    c = []
    for f in ("kv", "json", "sent"):
        c += [(f"sall-{f}-512", f"sall-{f}-1024"), (f"sall-{f}-1024", f"sall-{f}-2048")]
        c += [(f"nall-{f}-256", f"nall-{f}-512")]
    for b in (512, 1024, 2048):
        c += [(f"sall-kv-{b}", f"sall-json-{b}"), (f"sall-kv-{b}", f"sall-sent-{b}"),
              (f"sall-json-{b}", f"sall-sent-{b}")]
    for b in (256, 512):
        c += [(f"nall-kv-{b}", f"nall-json-{b}"), (f"nall-kv-{b}", f"nall-sent-{b}"),
              (f"nall-json-{b}", f"nall-sent-{b}")]
    c += [(f"s{g}", DEF_S) for g in ("S1", "S2", "S3", "S4", "S5", "S6", "S7")]
    c += [(n, DEF_N) for n in specs if n.startswith("nN")]
    c += [("pS5", "pS8")]
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs-dir", default=os.environ.get("RUNS", "runs"))
    ap.add_argument("--name", default="stage2-eval")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    sp = json.load(open(os.path.join(a.data, "specs.json")))
    names = list(sp["static"]) + list(sp["net"]) + list(sp["probe"])
    runs = {n: find_run(a.runs_dir, "s2-" + n) for n in names}
    miss = [n for n, d in runs.items() if d is None]
    if miss:
        sys.exit(f"missing runs: {miss}")
    out = M.new_run_dir(a.runs_dir, a.name)
    log = M.Tee(os.path.join(out, "log.txt"))
    json.dump({"kind": "stage2-eval", "args": vars(a), "git": M.git_hash(), "seed": a.seed, "part": PART,
               "input_runs": {n: os.path.basename(d) for n, d in runs.items()},
               "input_git": {n: json.load(open(os.path.join(d, "config.json")))["git"] for n, d in runs.items()}},
              open(os.path.join(out, "config.json"), "w"), indent=1)
    for f in ("meta.jsonl", "tokstats.json", "specs.json"):
        shutil.copy(os.path.join(a.data, f), os.path.join(out, f))
    shutil.copy(os.path.join(runs[DEF_S], "split.json"), os.path.join(out, "split.json"))
    log(f"run {out}; {len(runs)} input runs")
    md = Meta(os.path.join(a.data, "meta.jsonl"))
    metrics = {"part": PART, "static": {}, "net": {}, "pairs": {}, "probe": {}, "upx": upx_flag_audit(md)}
    sgroups = [n for n in sp["static"] if n.startswith("sS")] + [DEF_S]
    ngroups = [n for n in sp["net"] if n.startswith("nN")] + [DEF_N]
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.data, runs)) as ex:
        futs = [ex.submit(w_static, (s, out, s.startswith("sall") or s.startswith("sS"))) for s in sp["static"]]
        futs += [ex.submit(w_net, (n, out)) for n in sp["net"]]
        futs += [ex.submit(w_probe, (p, out)) for p in sp["probe"]]
        pf = [ex.submit(w_pair, (s, n)) for s in sgroups for n in ngroups]
        for f in futs:
            r = f.result()
            spec, res = r
            kind = "static" if spec in sp["static"] else "net" if spec in sp["net"] else "probe"
            metrics[kind][spec] = res
            log(f"done {spec} ({time.time() - t0:.0f} s)")
        for f in pf:
            (s, n), res = f.result()
            metrics["pairs"][f"{s}|{n}"] = res
        log(f"pairs done ({time.time() - t0:.0f} s)")
    # bootstrap comparisons
    os.makedirs(os.path.join(out, "compare"), exist_ok=True)
    metrics["compare"] = {}
    for A, Bn in comparisons(names):
        r = CMP.compare(os.path.join(out, "scores", A), os.path.join(out, "scores", Bn), PART, a.n_boot, a.seed)
        json.dump({"A": A, "B": Bn, "part": PART, "n_boot": a.n_boot, "metrics": r},
                  open(os.path.join(out, "compare", f"{A}__vs__{Bn}.json"), "w"), indent=1)
        metrics["compare"][f"{A}|{Bn}"] = r
    log(f"compare done ({time.time() - t0:.0f} s)")
    metrics["tokens"] = json.load(open(os.path.join(a.data, "tokstats.json")))
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=1, sort_keys=True)
    with open(os.path.join(out, "done.json"), "w") as f:
        json.dump({"runtime_s": round(time.time() - t0, 1)}, f)
    log(f"wrote {out}/metrics.json")
    print(out)


if __name__ == "__main__":
    main()
