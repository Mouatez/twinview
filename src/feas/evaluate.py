"""Metrics from saved embeddings only (no model): reads a run dir of train.py or embed_frozen.py.

Inputs in the run dir: meta.jsonl, emb_static.npy + ids_static.json (binary key per row),
emb_net.npy + ids_net.json (row id per run). Embeddings are L2-normalized.

Tasks per evaluation part (default: val and test; the reference set is always the train split):
  retrieval    s2n / n2s R@1/5/10 + MRR, binary level (any run of the binary is a hit);
               same-arch gallery; n2s with static-only + benign distractors; slices by arch, UPX,
               active, weak family; act_* = active runs only (queries and gallery, as Stage 2).
  detection    static view, malware (paired + static_only) vs benign: logistic probe and kNN;
               AUROC, macro-F1, FPR@95TPR; slices by corpus, arch, UPX, family;
               benign-source holdout (train without --holdout-source, test on it).
  family_static  C labels (static_only), logistic + kNN, macro-F1, accuracy, per-class F1.
  family_net   weak labels (paired runs), logistic + kNN.
  clustering   KMeans (k = number of labels) ARI / NMI vs weak_family and campaign, per view.
  label_transfer  n -> s kNN over labelled static-only binaries; agreement with weak_family.
  campaign     C2 campaign 1-NN from train, network view (active runs) and static view.
  shortcut     arch predicted from network embeddings (logistic), vs majority baseline.
Outputs: metrics.json and scores.npz (per-query ranks, per-sample scores and predictions, for
compare.py). If metrics.json exists, writes metrics.rerun.json and reports if it is identical.

Run:  $PY src/feas/evaluate.py RUN_DIR [--parts val,test]
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

KS = (1, 5, 10)
TIE_EPS = 1e-4  # score tie tolerance in retrieval(): fp16 noise of identical texts in different batches


# ---------------------------------------------------------------- retrieval
def retrieval(Q, qk, G, gk, q_arch=None, g_arch=None):
    """Binary-level retrieval. Q [nq,d], G [ng,d] normalized; qk/gk binary keys.
    Rank = 1 + number of non-positive gallery items scored above the best positive
    + half of the non-positive items tied with it (|diff| <= TIE_EPS; the expected rank under a random
    tie order). Without the tie term, identical gallery texts (e.g. "dns: none") give rank 1.
    Queries with no positive in the gallery are skipped (rank -1).
    q_arch/g_arch: if given, the gallery of each query is restricted to its architecture."""
    Q = np.asarray(Q, dtype=np.float32)
    G = np.asarray(G, dtype=np.float32)
    gk = np.asarray(gk, dtype=object)
    ranks = np.full(len(qk), -1.0, dtype=np.float64)
    if len(Q) and len(G):
        S = Q @ G.T
        if q_arch is not None:
            ga = np.asarray(g_arch, dtype=object)
        for i, k in enumerate(qk):
            s = S[i]
            ok = np.ones(len(gk), dtype=bool) if q_arch is None else (ga == q_arch[i])
            pos = (gk == k) & ok
            if not pos.any():
                continue
            best = s[pos].max()
            neg = ~pos & ok
            ranks[i] = 1 + int(((s > best + TIE_EPS) & neg).sum()) + 0.5 * int(((np.abs(s - best) <= TIE_EPS) & neg).sum())
    return summarize_ranks(ranks)


def summarize_ranks(ranks):
    r = ranks[ranks > 0]
    out = {"n": int(len(r))}
    for k in KS:
        out[f"R@{k}"] = float((r <= k).mean()) if len(r) else None
    out["MRR"] = float((1.0 / r).mean()) if len(r) else None
    out["ranks"] = ranks
    return out


# ---------------------------------------------------------------- classification helpers
def fpr_at_tpr(y, p, tpr_target=0.95):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    i = np.searchsorted(tpr, tpr_target, side="left")
    return float(fpr[min(i, len(fpr) - 1)])


def bin_metrics(y, p):
    from sklearn.metrics import f1_score, roc_auc_score
    y = np.asarray(y)
    p = np.asarray(p)
    if len(set(y.tolist())) < 2:
        return {"n": int(len(y)), "AUROC": None, "macroF1": None, "FPR@95TPR": None,
                "TPR@0.5": float((p[y == 1] >= 0.5).mean()) if (y == 1).any() else None}
    return {"n": int(len(y)), "n_pos": int(y.sum()), "AUROC": float(roc_auc_score(y, p)),
            "macroF1": float(f1_score(y, (p >= 0.5).astype(int), average="macro")),
            "FPR@95TPR": fpr_at_tpr(y, p)}


def multi_metrics(y, pred):
    from sklearn.metrics import accuracy_score, f1_score
    if not len(y):
        return {"n": 0}
    labs = sorted(set(y))
    f1s = f1_score(y, pred, labels=labs, average=None, zero_division=0)
    return {"n": int(len(y)), "acc": float(accuracy_score(y, pred)),
            "macroF1": float(f1_score(y, pred, labels=labs, average="macro", zero_division=0)),
            "per_class_F1": {lab: float(f) for lab, f in zip(labs, f1s)},
            "support": dict(Counter(y))}


def logreg(Xtr, ytr, Xte):
    """Standardized logistic probe; returns (classes, proba [n_te, n_classes])."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    clf.fit(Xtr, ytr)
    return list(clf.classes_), clf.predict_proba(Xte)


def knn_vote(Xtr, ytr, Xte, k=10):
    """Cosine kNN, similarity-weighted vote. Returns (classes, score matrix [n_te, n_classes])."""
    classes = sorted(set(ytr))
    ci = {c: j for j, c in enumerate(classes)}
    yi = np.array([ci[c] for c in ytr])
    S = Xte @ Xtr.T
    k = min(k, Xtr.shape[0])
    idx = np.argsort(-S, axis=1, kind="stable")[:, :k]
    out = np.zeros((len(Xte), len(classes)))
    for i in range(len(Xte)):
        w = np.maximum(S[i, idx[i]], 0) + 1e-6
        np.add.at(out[i], yi[idx[i]], w)
    out /= out.sum(1, keepdims=True)
    return classes, out


# ---------------------------------------------------------------- run loading
class Run:
    def __init__(self, d):
        self.d = d
        self.meta = [json.loads(x) for x in open(os.path.join(d, "meta.jsonl")) if x.strip()]
        self.S = np.load(os.path.join(d, "emb_static.npy"))
        self.N = np.load(os.path.join(d, "emb_net.npy"))
        self.sk = json.load(open(os.path.join(d, "ids_static.json")))
        self.nk = json.load(open(os.path.join(d, "ids_net.json")))
        key = lambda r: r.get("sha256") or r["md5"]  # noqa: E731
        self.bin = {}
        self.runs_of = defaultdict(list)
        for r in self.meta:
            self.bin.setdefault(key(r), dict(r, any_active=False))
            if r["has_net"]:
                self.runs_of[key(r)].append(r)
                if r.get("active") is not False:
                    self.bin[key(r)]["any_active"] = True
        self.row = {r["id"]: dict(r, key=key(r)) for r in self.meta}
        self.si = {k: i for i, k in enumerate(self.sk)}
        self.ni = {k: i for i, k in enumerate(self.nk)}

    def static(self, pred):
        keys = [k for k in self.sk if pred(self.bin[k])]
        return keys, self.S[[self.si[k] for k in keys]] if keys else np.zeros((0, self.S.shape[1]), np.float32)

    def net(self, pred):
        ids = [i for i in self.nk if pred(self.row[i])]
        return ids, self.N[[self.ni[i] for i in ids]] if ids else np.zeros((0, self.N.shape[1]), np.float32)


# ---------------------------------------------------------------- tasks
def task_retrieval(R, part, scores):
    out = {}
    paired = lambda r: r["corpus"] == "paired" and r["split"] == part  # noqa: E731
    nids, N = R.net(lambda r: paired(r))
    nkey = [R.row[i]["key"] for i in nids]
    skeys, S = R.static(lambda b: paired(b) and len(R.runs_of[b.get("sha256") or b["md5"]]) > 0)
    sarch = [R.bin[k]["arch"] for k in skeys]
    narch = [R.row[i]["arch"] for i in nids]
    res = {
        "s2n": (retrieval(S, skeys, N, nkey), skeys),
        "n2s": (retrieval(N, nkey, S, skeys), nids),
        "s2n_same_arch": (retrieval(S, skeys, N, nkey, sarch, narch), skeys),
        "n2s_same_arch": (retrieval(N, nkey, S, skeys, narch, sarch), nids),
    }
    # n2s with static-only and benign binaries of the same part as distractors.
    dkeys, Dm = R.static(lambda b: b["split"] == part and b["corpus"] != "paired")
    res["n2s_with_distractors"] = (retrieval(N, nkey, np.concatenate([S, Dm]), skeys + dkeys), nids)
    # Active runs only (>= 1 non-noise packet), as in Stage 2: gallery and queries without silent runs.
    aids, Na = R.net(lambda r: paired(r) and r.get("active") is not False)
    akey = [R.row[i]["key"] for i in aids]
    aarch = [R.row[i]["arch"] for i in aids]
    abins = set(akey)
    ask = [k for k in skeys if k in abins]
    Sa = S[[skeys.index(k) for k in ask]] if ask else S[:0]
    asa = [R.bin[k]["arch"] for k in ask]
    res["act_s2n"] = (retrieval(Sa, ask, Na, akey), ask)
    res["act_n2s"] = (retrieval(Na, akey, Sa, ask), aids)
    res["act_s2n_same_arch"] = (retrieval(Sa, ask, Na, akey, asa, aarch), ask)
    res["act_n2s_same_arch"] = (retrieval(Na, akey, Sa, ask, aarch, asa), aids)
    for name, (m, qids) in res.items():
        ranks = m.pop("ranks")
        out[name] = m
        scores[f"{part}__ret__{name}__ids"] = np.array(qids, dtype=str)
        scores[f"{part}__ret__{name}__rank"] = ranks
        # slices
        if name in ("s2n", "n2s"):
            if name == "s2n":
                attrs = {"arch": [R.bin[k]["arch"] for k in qids], "upx": [R.bin[k].get("upx") for k in qids],
                         "active": [R.bin[k]["any_active"] for k in qids],
                         "weak_family": [R.bin[k].get("weak_family") for k in qids]}
            else:
                attrs = {"arch": [R.row[i]["arch"] for i in qids], "upx": [R.row[i].get("upx") for i in qids],
                         "active": [R.row[i].get("active") for i in qids],
                         "weak_family": [R.row[i].get("weak_family") for i in qids]}
            sl = {}
            for an, vals in attrs.items():
                for v in sorted({str(x) for x in vals}):
                    sel = np.array([str(x) == v for x in vals])
                    s = summarize_ranks(ranks[sel])
                    s.pop("ranks")
                    sl[f"{an}={v}"] = s
            out[name + "_slices"] = sl
    return out


def is_mal(b):
    return 0 if b["corpus"] == "benign" else 1


def task_detection(R, part, scores, holdout_source):
    out = {}
    trk, Xtr = R.static(lambda b: b["split"] == "train")
    tek, Xte = R.static(lambda b: b["split"] == part)
    ytr = np.array([is_mal(R.bin[k]) for k in trk])
    yte = np.array([is_mal(R.bin[k]) for k in tek])
    if len(set(ytr.tolist())) < 2 or not len(tek):
        return {"skipped": "need both classes in train and a non-empty part"}
    preds = {}
    cl, P = logreg(Xtr, ytr, Xte)
    preds["lr"] = P[:, cl.index(1)]
    cl, P = knn_vote(Xtr, ytr.tolist(), Xte)
    preds["knn"] = P[:, cl.index(1)]
    for mname, p in preds.items():
        out[mname] = bin_metrics(yte, p)
        scores[f"{part}__det__{mname}__ids"] = np.array(tek, dtype=str)
        scores[f"{part}__det__{mname}__y"] = yte
        scores[f"{part}__det__{mname}__score"] = p
        # slices: malware subset vs all benign of the part
        sl = {}
        ben = yte == 0
        for an in ("corpus", "arch", "upx", "family"):
            vals = [str(R.bin[k].get(an)) for k in tek]
            for v in sorted({x for x, y in zip(vals, yte) if y == 1}):
                sel = ben | (np.array([x == v for x in vals]) & (yte == 1))
                if an == "arch":  # same-arch benign only: no arch shortcut
                    sel = np.array([x == v for x in vals])
                sl[f"{an}={v}"] = bin_metrics(yte[sel], p[sel])
        out[mname + "_slices"] = sl
    # Benign-source holdout: train without that source, test on it (all splits) + malware of the part.
    src = lambda b: b.get("source")  # noqa: E731
    if holdout_source and any(src(R.bin[k]) == holdout_source for k in R.sk if R.bin[k]["corpus"] == "benign"):
        trk2, Xtr2 = R.static(lambda b: b["split"] == "train" and not (b["corpus"] == "benign"
                                                                       and src(b) == holdout_source))
        tek2, Xte2 = R.static(lambda b: (b["corpus"] == "benign" and src(b) == holdout_source)
                              or (b["corpus"] != "benign" and b["split"] == part))
        ytr2 = np.array([is_mal(R.bin[k]) for k in trk2])
        yte2 = np.array([is_mal(R.bin[k]) for k in tek2])
        ho = {"source": holdout_source}
        if len(set(ytr2.tolist())) == 2:
            cl, P = logreg(Xtr2, ytr2, Xte2)
            ho["lr"] = bin_metrics(yte2, P[:, cl.index(1)])
            cl, P = knn_vote(Xtr2, ytr2.tolist(), Xte2)
            ho["knn"] = bin_metrics(yte2, P[:, cl.index(1)])
        out["source_holdout"] = ho
    return out


def task_family(R, part, scores, view):
    """view static: C labels of static_only binaries; view net: weak labels of paired runs."""
    if view == "static":
        lab = lambda b: b.get("family") if b["corpus"] == "static_only" else None  # noqa: E731
        trk, Xtr = R.static(lambda b: b["split"] == "train" and lab(b))
        tek, Xte = R.static(lambda b: b["split"] == part and lab(b))
        ytr = [lab(R.bin[k]) for k in trk]
        yte = [lab(R.bin[k]) for k in tek]
    else:
        lab = lambda r: r.get("weak_family") if r["corpus"] == "paired" else None  # noqa: E731
        trk, Xtr = R.net(lambda r: r["split"] == "train" and lab(r))
        tek, Xte = R.net(lambda r: r["split"] == part and lab(r))
        ytr = [lab(R.row[i]) for i in trk]
        yte = [lab(R.row[i]) for i in tek]
    if len(set(ytr)) < 2 or not yte:
        return {"skipped": f"train classes {len(set(ytr))}, test n {len(yte)}"}
    out = {}
    for mname, fn in (("lr", logreg), ("knn", knn_vote)):
        cl, P = fn(Xtr, ytr, Xte)
        pred = [cl[j] for j in P.argmax(1)]
        out[mname] = multi_metrics(yte, pred)
        scores[f"{part}__fam_{view}__{mname}__ids"] = np.array(tek, dtype=str)
        scores[f"{part}__fam_{view}__{mname}__y"] = np.array(yte, dtype=str)
        scores[f"{part}__fam_{view}__{mname}__pred"] = np.array(pred, dtype=str)
    return out


def task_campaign(R, part, scores):
    """C2 campaign, 1-NN (cosine) from the train split: network view (active runs) and static view
    (paired binaries); queries whose campaign has a train member. Campaign keys are shared C2 IPs/domains, so raw N2 IPs leak the label."""
    out = {}
    for view in ("net", "static"):
        if view == "net":
            ok = lambda r, s: r["corpus"] == "paired" and r["split"] == s and r.get("campaign") \
                and r.get("active") is not False  # noqa: E731
            trk, Xtr = R.net(lambda r: ok(r, "train"))
            tek, Xte = R.net(lambda r: ok(r, part))
            ytr = [R.row[i]["campaign"] for i in trk]
            yte = [R.row[i]["campaign"] for i in tek]
        else:
            ok = lambda b, s: b["corpus"] == "paired" and b["split"] == s and b.get("campaign")  # noqa: E731
            trk, Xtr = R.static(lambda b: ok(b, "train"))
            tek, Xte = R.static(lambda b: ok(b, part))
            ytr = [R.bin[k]["campaign"] for k in trk]
            yte = [R.bin[k]["campaign"] for k in tek]
        # Queries only for campaigns with a train member (as Stage 2).
        n_all = len(tek)
        keep = [j for j, t in enumerate(yte) if t in set(ytr)]
        tek, Xte, yte = [tek[j] for j in keep], Xte[keep], [yte[j] for j in keep]
        if not trk or not tek:
            out[view] = {"skipped": f"train {len(trk)}, test {len(tek)}"}
            continue
        S = Xte @ Xtr.T
        pred = [ytr[j] for j in S.argmax(1)]
        out[view] = {"n": len(yte), "acc": float(np.mean([p == t for p, t in zip(pred, yte)])),
                     "n_with_campaign": n_all}
        scores[f"{part}__camp_{view}__nn1__ids"] = np.array(tek, dtype=str)
        scores[f"{part}__camp_{view}__nn1__y"] = np.array(yte, dtype=str)
        scores[f"{part}__camp_{view}__nn1__pred"] = np.array(pred, dtype=str)
    return out


def task_clustering(R, part):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    out = {}
    paired = lambda r: r["corpus"] == "paired" and r["split"] == part  # noqa: E731
    for view in ("static", "net"):
        for lab in ("weak_family", "campaign"):
            if view == "static":
                ks, X = R.static(lambda b: paired(b) and b.get(lab))
                y = [R.bin[k][lab] for k in ks]
            else:
                ks, X = R.net(lambda r: paired(r) and r.get(lab))
                y = [R.row[i][lab] for i in ks]
            nl = len(set(y))
            if nl < 2 or len(y) <= nl:
                out[f"{view}_{lab}"] = {"skipped": f"labels {nl}, n {len(y)}"}
                continue
            c = KMeans(n_clusters=nl, n_init=10, random_state=0).fit_predict(X)
            out[f"{view}_{lab}"] = {"n": len(y), "k": nl, "ARI": float(adjusted_rand_score(y, c)),
                                    "NMI": float(normalized_mutual_info_score(y, c))}
    return out


def task_label_transfer(R, part, scores, k=10):
    rk, Xr = R.static(lambda b: b["corpus"] == "static_only" and b.get("family"))
    qk, Xq = R.net(lambda r: r["corpus"] == "paired" and r["split"] == part and r.get("weak_family"))
    if not rk or not qk:
        return {"skipped": f"reference {len(rk)}, queries {len(qk)}"}
    yr = [R.bin[x]["family"] for x in rk]
    cl, P = knn_vote(Xr, yr, Xq, k)
    pred = [cl[j] for j in P.argmax(1)]
    y = [R.row[i]["weak_family"] for i in qk]
    scores[f"{part}__transfer__knn__ids"] = np.array(qk, dtype=str)
    scores[f"{part}__transfer__knn__y"] = np.array(y, dtype=str)
    scores[f"{part}__transfer__knn__pred"] = np.array(pred, dtype=str)
    return {"knn": multi_metrics(y, pred), "k": k, "n_reference": len(rk)}


def task_shortcut(R, part):
    trk, Xtr = R.net(lambda r: r["split"] == "train")
    tek, Xte = R.net(lambda r: r["split"] == part)
    ytr = [R.row[i]["arch"] for i in trk]
    yte = [R.row[i]["arch"] for i in tek]
    if len(set(ytr)) < 2 or not yte:
        return {"skipped": True}
    cl, P = logreg(Xtr, ytr, Xte)
    pred = [cl[j] for j in P.argmax(1)]
    maj = Counter(ytr).most_common(1)[0][0]
    return {"arch_from_net_acc": float(np.mean([p == t for p, t in zip(pred, yte)])),
            "majority_acc": float(np.mean([maj == t for t in yte])), "n": len(yte)}


def evaluate(run_dir, parts, holdout_source="iotfw"):
    R = Run(run_dir)
    metrics, scores = {"run": os.path.basename(os.path.normpath(run_dir)),
                       "n_static": len(R.sk), "n_net": len(R.nk)}, {}
    for part in parts:
        metrics[part] = {
            "retrieval": task_retrieval(R, part, scores),
            "detection": task_detection(R, part, scores, holdout_source),
            "family_static": task_family(R, part, scores, "static"),
            "family_net": task_family(R, part, scores, "net"),
            "campaign": task_campaign(R, part, scores),
            "clustering": task_clustering(R, part),
            "label_transfer": task_label_transfer(R, part, scores),
            "shortcut": task_shortcut(R, part),
        }
    return metrics, scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--parts", default="val,test")
    ap.add_argument("--holdout-source", default="iotfw", help="benign source for the detection holdout")
    ap.add_argument("--force", action="store_true", help="overwrite metrics.json")
    a = ap.parse_args()
    m, sc = evaluate(a.run_dir, a.parts.split(","), a.holdout_source)
    txt = json.dumps(m, indent=1, sort_keys=True)
    path = os.path.join(a.run_dir, "metrics.json")
    if os.path.exists(path) and not a.force:
        rp = os.path.join(a.run_dir, "metrics.rerun.json")
        open(rp, "w").write(txt)
        same = open(path).read() == txt
        print(f"metrics.json exists; wrote {rp}; identical: {same}")
        sys.exit(0 if same else 3)
    open(path, "w").write(txt)
    np.savez_compressed(os.path.join(a.run_dir, "scores.npz"), **sc)
    for part in a.parts.split(","):
        r = m[part]["retrieval"]
        d = m[part]["detection"]
        print(f"{part}: s2n MRR {r['s2n']['MRR']} R@1 {r['s2n']['R@1']} R@10 {r['s2n']['R@10']} | "
              f"n2s MRR {r['n2s']['MRR']} | same-arch s2n MRR {r['s2n_same_arch']['MRR']} | "
              f"det LR AUROC {d.get('lr', {}).get('AUROC')}")


if __name__ == "__main__":
    main()
