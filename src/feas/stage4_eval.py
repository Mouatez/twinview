"""Stage 4 evaluation of one source run on the TEST split, written to a NEW run dir.

The source run dir (train.py, embed_frozen.py or stage3_cca.py) is not changed.
New dir runs/<date>-s4ev-<name>/: source.json (source dir, its config, git hash), metrics.json, scores.npz, log.txt.
compare.py works on the new dir (scores.npz).

metrics.json["test"] = evaluate.evaluate() tasks (retrieval, detection, family, campaign, clustering KMeans,
label transfer, shortcut) + Stage 4 extras in metrics.json["test"]["s4"]:
  ret_arch       per-arch R@k / MRR for every retrieval key (from the saved ranks)
  noise_only     s->n for binaries with only silent runs: MRR, R@1, a chance MRR, share of top-1 hits that are
                 silent runs, share of silent runs with the same text
  clustering     agglomerative (average linkage, cosine, k = number of labels) and HDBSCAN
                 (min_cluster_size 5, on L2-normalized vectors; noise points count as one cluster)
                 vs weak family and campaign, static and network view
  transfer_cov   n->s label transfer (kNN k=10 over set C train+val+test static) with coverage and accuracy at
                 vote-share thresholds; all runs and active runs
  det_holdout    the benign-source holdout of evaluate.py again, with per-sample scores saved (det__ho_lr, det__ho_knn)
                 for compare.py
  unknown_family family --unknown (default gafgyt) as "unknown": score = 1 - max cosine to the train reference
                 of the other families; AUROC (static: set C labels; net: weak labels, active runs)
Run:  $PY src/feas/stage4_eval.py SRC_RUN_DIR --name s4ev-<name> [--runs-dir $RUNS] [--part test]
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as EV  # noqa: E402
import model as M  # noqa: E402


def ret_by_arch(R, scores, part):
    """Per-arch slices of every retrieval key, from the saved ranks."""
    arch = {k: b["arch"] for k, b in R.bin.items()}
    arch.update({i: r["arch"] for i, r in R.row.items()})
    out = {}
    for k in scores:
        if not (k.startswith(f"{part}__ret__") and k.endswith("__ids")):
            continue
        name = k.split("__")[2]
        ids, ranks = scores[k], scores[k.replace("__ids", "__rank")]
        a = np.array([arch[str(x)] for x in ids])
        sl = {}
        for v in sorted(set(a.tolist())):
            s = EV.summarize_ranks(ranks[a == v])
            s.pop("ranks")
            sl[v] = s
        out[name] = sl
    return out


def noise_only(R, part):
    """s->n for binaries whose runs are all silent (no active run), full gallery of the part."""
    paired = lambda r: r["corpus"] == "paired" and r["split"] == part  # noqa: E731
    nids, N = R.net(paired)
    nkey = [R.row[i]["key"] for i in nids]
    silent = np.array([R.row[i].get("active") is False for i in nids])
    qk, Q = R.static(lambda b: paired(b) and not b["any_active"] and len(R.runs_of[b.get("sha256") or b["md5"]]) > 0)
    if not qk:
        return {"skipped": "no noise-only binaries"}
    m = EV.retrieval(Q, qk, N, nkey)
    ranks = m.pop("ranks")
    S = Q @ N.T
    top = S.argmax(1)
    # Silent runs with the same text give the same vector: count the size of the largest group.
    Ns = np.round(N[silent], 4)
    _, cnt = np.unique(Ns, axis=0, return_counts=True)
    n_sil = int(silent.sum())
    # Chance: the positive is one of n_sil identical silent vectors -> expected rank (n_sil + 1) / 2.
    chance = float(np.mean(1.0 / np.arange(1, len(nids) + 1)))  # random rank over the whole gallery
    return {**m, "n_gallery": len(nids), "n_silent_runs": n_sil, "largest_identical_silent_group": int(cnt.max()),
            "chance_MRR_uniform": chance, "chance_MRR_silent_tie": float(2.0 / (n_sil + 1)),
            "top1_is_silent_run": float(silent[top].mean()),
            "mean_rank": float(ranks[ranks > 0].mean())}


def clustering(R, part):
    from sklearn.cluster import HDBSCAN, AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    out = {}
    paired = lambda r: r["corpus"] == "paired" and r["split"] == part  # noqa: E731
    for view in ("static", "net"):
        for lab in ("weak_family", "campaign"):
            if view == "static":
                ks, X = R.static(lambda b: paired(b) and b.get(lab))
                y = [R.bin[k][lab] for k in ks]
            else:
                ks, X = R.net(lambda r: paired(r) and r.get(lab) and r.get("active") is not False)
                y = [R.row[i][lab] for i in ks]
            nl = len(set(y))
            if nl < 2 or len(y) <= nl:
                out[f"{view}_{lab}"] = {"skipped": f"labels {nl}, n {len(y)}"}
                continue
            res = {"n": len(y), "n_labels": nl}
            c = AgglomerativeClustering(n_clusters=nl, metric="cosine", linkage="average").fit_predict(X)
            res["agglo"] = {"k": nl, "ARI": float(adjusted_rand_score(y, c)),
                            "NMI": float(normalized_mutual_info_score(y, c))}
            c = HDBSCAN(min_cluster_size=5).fit_predict(X.astype(np.float64))
            res["hdbscan"] = {"k": int(len(set(c.tolist()) - {-1})), "noise_frac": float((c == -1).mean()),
                              "ARI": float(adjusted_rand_score(y, c)),
                              "NMI": float(normalized_mutual_info_score(y, c))}
            out[f"{view}_{lab}"] = res
    return out


def transfer_cov(R, part, scores, k=10, ths=(0.0, 0.5, 0.7, 0.9)):
    rk, Xr = R.static(lambda b: b["corpus"] == "static_only" and b.get("family"))
    out = {"k": k, "n_reference": len(rk)}
    yr = [R.bin[x]["family"] for x in rk]
    for sub, pred_fn in (("all", lambda r: True), ("active", lambda r: r.get("active") is not False)):
        qk, Xq = R.net(lambda r: r["corpus"] == "paired" and r["split"] == part and pred_fn(r))
        if not qk:
            continue
        cl, P = EV.knn_vote(Xr, yr, Xq, k)
        pred = np.array([cl[j] for j in P.argmax(1)])
        conf = P.max(1)
        y = np.array([R.row[i].get("weak_family") or "" for i in qk])
        lab = y != ""
        res = {"n_queries": len(qk), "n_weak_labelled": int(lab.sum()),
               "pred_dist": dict(Counter(pred.tolist()))}
        for t in ths:
            sel = conf >= t
            s2 = sel & lab
            res[f"conf>={t}"] = {"coverage": float(sel.mean()), "n": int(s2.sum()),
                                 "agree_weak": float((pred[s2] == y[s2]).mean()) if s2.any() else None,
                                 **({"macroF1": EV.multi_metrics(y[s2].tolist(), pred[s2].tolist())["macroF1"]}
                                    if s2.sum() > 1 else {})}
        out[sub] = res
        scores[f"{part}__transferc_{sub}__knn__ids"] = np.array(qk, dtype=str)
        scores[f"{part}__transferc_{sub}__knn__conf"] = conf
        scores[f"{part}__transferc_{sub}__knn__pred"] = pred
    return out


def det_holdout(R, part, source, scores):
    """Same sets as evaluate.task_detection source_holdout; saves scores for the paired bootstrap."""
    src = lambda b: b.get("source")  # noqa: E731
    _, Xtr = R.static(lambda b: b["split"] == "train" and not (b["corpus"] == "benign" and src(b) == source))
    trk = [k for k in R.sk if R.bin[k]["split"] == "train" and not (R.bin[k]["corpus"] == "benign"
                                                                     and src(R.bin[k]) == source)]
    tek, Xte = R.static(lambda b: (b["corpus"] == "benign" and src(b) == source)
                        or (b["corpus"] != "benign" and b["split"] == part))
    ytr = np.array([EV.is_mal(R.bin[k]) for k in trk])
    yte = np.array([EV.is_mal(R.bin[k]) for k in tek])
    out = {"source": source}
    for mname, fn in (("lr", EV.logreg), ("knn", EV.knn_vote)):
        cl, P = fn(Xtr, ytr if mname == "lr" else ytr.tolist(), Xte)
        p = P[:, cl.index(1)]
        out[mname] = EV.bin_metrics(yte, p)
        scores[f"{part}__det__ho_{mname}__ids"] = np.array(tek, dtype=str)
        scores[f"{part}__det__ho_{mname}__y"] = yte
        scores[f"{part}__det__ho_{mname}__score"] = p
    return out


def unknown_family(R, part, fam, scores):
    from sklearn.metrics import roc_auc_score
    out = {"family": fam}
    for view in ("static", "net"):
        if view == "static":
            lab = lambda b: b.get("family") if b["corpus"] == "static_only" else None  # noqa: E731
            rk, Xr = R.static(lambda b: b["split"] == "train" and lab(b) and lab(b) != fam)
            qk, Xq = R.static(lambda b: b["split"] == part and lab(b))
            yr = [lab(R.bin[k]) for k in rk]
            yq = [lab(R.bin[k]) for k in qk]
        else:
            lab = lambda r: r.get("weak_family") if r["corpus"] == "paired" and r.get("active") is not False else None  # noqa: E731,E501
            rk, Xr = R.net(lambda r: r["split"] == "train" and lab(r) and lab(r) != fam)
            qk, Xq = R.net(lambda r: r["split"] == part and lab(r))
            yr = [lab(R.row[i]) for i in rk]
            yq = [lab(R.row[i]) for i in qk]
        if not rk or not qk:
            out[view] = {"skipped": True}
            continue
        S = Xq @ Xr.T
        dist = 1.0 - S.max(1)
        u = np.array([t == fam for t in yq]).astype(int)
        res = {"n": len(yq), "n_unknown": int(u.sum()), "n_reference": len(rk)}
        if 0 < u.sum() < len(u):
            res["AUROC_dist"] = float(roc_auc_score(u, dist))
            res["FPR@95TPR"] = EV.fpr_at_tpr(u, dist)
        # Closed-set kNN on the known families only.
        known = u == 0
        if known.sum() and len(set(yr)) > 1:
            cl, P = EV.knn_vote(Xr, yr, Xq[known])
            pred = [cl[j] for j in P.argmax(1)]
            res["known_knn"] = EV.multi_metrics([t for t, kn in zip(yq, known) if kn], pred)
        out[view] = res
        scores[f"{part}__unk_{view}__dist__ids"] = np.array(qk, dtype=str)
        scores[f"{part}__unk_{view}__dist__y"] = u
        scores[f"{part}__unk_{view}__dist__score"] = dist
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs-dir", default=os.environ.get("RUNS", "runs"))
    ap.add_argument("--part", default="test")
    ap.add_argument("--unknown", default="gafgyt")
    ap.add_argument("--holdout-source", default="iotfw")
    a = ap.parse_args()
    t0 = time.time()
    run = M.new_run_dir(a.runs_dir, a.name)
    src = os.path.abspath(a.src)
    cfg = json.load(open(os.path.join(src, "config.json")))
    json.dump({"kind": "s4eval", "src": src, "part": a.part, "unknown": a.unknown, "git": M.git_hash(),
               "src_config": cfg, "src_done": json.load(open(os.path.join(src, "done.json")))
               if os.path.exists(os.path.join(src, "done.json")) else None},
              open(os.path.join(run, "source.json"), "w"), indent=1)
    m, sc = EV.evaluate(src, [a.part], a.holdout_source)
    R = EV.Run(src)
    m[a.part]["s4"] = {
        "ret_arch": ret_by_arch(R, sc, a.part),
        "noise_only": noise_only(R, a.part),
        "clustering": clustering(R, a.part),
        "transfer_cov": transfer_cov(R, a.part, sc),
        "unknown_family": unknown_family(R, a.part, a.unknown, sc),
        "det_holdout": det_holdout(R, a.part, a.holdout_source, sc),
    }
    m["src"] = src
    open(os.path.join(run, "metrics.json"), "w").write(json.dumps(m, indent=1, sort_keys=True, default=float))
    np.savez_compressed(os.path.join(run, "scores.npz"), **sc)
    r = m[a.part]["retrieval"]
    msg = (f"{a.part}: act SA s2n {r['act_s2n_same_arch']['MRR']:.4f} n2s {r['act_n2s_same_arch']['MRR']:.4f} | "
           f"act full s2n {r['act_s2n']['MRR']:.4f} | {time.time() - t0:.0f} s")
    open(os.path.join(run, "log.txt"), "w").write(msg + "\n")
    print(msg)
    print(run)


if __name__ == "__main__":
    main()
