"""E5/E6 cluster structure and E29 in-the-wild linking from saved embeddings (CPU; raw outputs, no plots).

    nix-shell nix/cpu.nix --run 'python -I src/full/cluster.py <run dir> [--src frozen=<X0 run dir>] \
        [--src handcrafted=<npz>] [--msrc <xembed dir>] [--unseen <xembed dir>] [--part test] [--umap-max 20000]'

Sources: "ours" = the run (emb_static.npy / emb_net.npy + ids). --src name=path adds a source: a run dir (same
layout) or an .npz with X_static + ids_static (and X_net + ids_net), or X + ids (static). Feature vectors of
an .npz are standardized and L2-normalized. Units and labels come from the run's units.jsonl; a source unit not
in it is ignored.
Sets (part = --part, default test; "val" = the cal half): static = malware of the part (+ an iotfw sample of
the same size for UMAP and the malware-vs-benign silhouette); network = active runs of the part.
Per source and view:
  UMAP 2-D coords (umap-learn, cosine, seed 0) -> umap_<src>_<view>.npy + ids
  silhouette (cosine) for family (gafgyt, mirai, tsunami), campaign (>= 5 members) and malware vs benign
  Davies-Bouldin index (family), kNN accuracy (leave-one-out 1-NN, 5-NN family vote)
  HDBSCAN (min_cluster_size 10, Euclidean on the L2-normalized vectors) and agglomerative (average, cosine,
  k = number of classes) -> ARI / NMI vs family and vs campaign (noise of HDBSCAN = own cluster each)
  family similarity matrix: cosine between the family centroids
C2 matrix (labels only): Jaccard of the C2 campaign sets between families (paired units of the part).
Static vs network agreement (paired binaries with an active run in the part; first active run): ARI / NMI of
  the agglomerative clusters (k = campaigns with >= 5 binaries) of the two views, and the share of binaries
  whose static 1-NN binary and network 1-NN run come from the same campaign.
msrc variant 1-NN (--msrc, an xembed dir of msrc units, e.g. the val + test units): query = each msrc unit,
  gallery = all other msrc units (run + --msrc, other ISA or opt only); hit = same variant (source project).
E29 (--unseen, an xembed dir of the iotmal unseen pool): nearest known-campaign centroid (paired static units
  of all parts with a campaign) per unseen unit, cosine and campaign id; threshold = the lowest cosine at which
  the part's paired binaries link to their own campaign with precision >= 0.9; histogram of the cosines.
Output (new dir, never reused): <run>/cluster[-2, ...]/ config.json, metrics.json, umap_*.npy + umap_*_ids.json,
famsim_<src>_<view>.json, c2_matrix.json, e29_links.jsonl.gz, e29_hist.json, log.txt.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("NUMBA_NUM_THREADS", "8")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full import paths as P  # noqa: E402
from full.xeval import git_hash, r4  # noqa: E402

FAM3 = ("gafgyt", "mirai", "tsunami")
MAL = ("paired", "iotmal", "msrc")


def l2(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def load_source(path: str) -> dict:
    """view -> (ids, X) of a run dir / xembed dir or an .npz."""
    p = Path(path)
    out = {}
    if p.is_dir():
        for v in ("static", "net"):
            if (p / f"emb_{v}.npy").exists():
                out[v] = (json.load(open(p / f"ids_{v}.json")), l2(np.load(p / f"emb_{v}.npy")))
        return out
    z = np.load(p, allow_pickle=True)
    keys = set(z.files)
    for v in ("static", "net"):
        if f"X_{v}" in keys:
            X = z[f"X_{v}"].astype(np.float32)
            out[v] = ([str(x) for x in z[f"ids_{v}"]], X)
    if not out and "X" in keys:
        out["static"] = ([str(x) for x in z["ids"]], z["X"].astype(np.float32))
    for v, (ids, X) in out.items():
        mu, sd = X.mean(0), X.std(0)
        out[v] = (ids, l2((X - mu) / np.where(sd > 0, sd, 1)))
    return out


def sub(src: dict, view: str, units: list) -> tuple[list, np.ndarray]:
    ids, X = src.get(view, ([], np.zeros((0, 1), np.float32)))
    ix = {u: i for i, u in enumerate(ids)}
    U = [u for u in units if u["unit"] in ix]
    return U, X[[ix[u["unit"]] for u in U]] if U else np.zeros((0, X.shape[1]), np.float32)


def knn_acc(X, y, k):
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    idx = np.argsort(-S, axis=1, kind="stable")[:, :k]
    y = np.asarray(y)
    pred = [Counter(y[r]).most_common(1)[0][0] for r in idx]
    return float(np.mean(np.asarray(pred) == y))


def cluster_scores(X, labels: dict, seed=0) -> dict:
    """labels: name -> list (None = not labelled). Silhouette, DBI, kNN acc, HDBSCAN / agglomerative ARI / NMI."""
    from sklearn.cluster import HDBSCAN, AgglomerativeClustering
    from sklearn.metrics import (adjusted_rand_score, davies_bouldin_score, normalized_mutual_info_score,
                                 silhouette_score)
    out = {}
    hd = HDBSCAN(min_cluster_size=10).fit_predict(X) if len(X) >= 20 else np.zeros(len(X), int)
    hd2 = np.where(hd < 0, np.arange(len(hd)) + hd.max() + 1, hd)  # noise points: own cluster each
    out["hdbscan"] = {"n_clusters": int(len(set(hd[hd >= 0]))), "noise_share": r4(float((hd < 0).mean()))}
    for name, lab in labels.items():
        i = np.array([x is not None for x in lab])
        if i.sum() < 10 or len({x for x in lab if x is not None}) < 2:
            continue
        y = np.array([x for x in lab if x is not None])
        Xi = X[i]
        r = {"n": int(i.sum()), "n_classes": int(len(set(y)))}
        r["silhouette_cos"] = r4(silhouette_score(Xi, y, metric="cosine", sample_size=min(5000, len(y)),
                                                  random_state=seed))
        r["DBI"] = r4(davies_bouldin_score(Xi, y))
        if len(y) <= 20000:
            r["knn1_acc"] = r4(knn_acc(Xi, y, 1))
            r["knn5_acc"] = r4(knn_acc(Xi, y, 5))
        ag = AgglomerativeClustering(n_clusters=r["n_classes"], metric="cosine", linkage="average").fit_predict(Xi) \
            if len(y) <= 20000 else None
        r["hdbscan_ARI"] = r4(adjusted_rand_score(y, hd2[i]))
        r["hdbscan_NMI"] = r4(normalized_mutual_info_score(y, hd2[i]))
        if ag is not None:
            r["agglo_ARI"] = r4(adjusted_rand_score(y, ag))
            r["agglo_NMI"] = r4(normalized_mutual_info_score(y, ag))
        out[name] = r
    return out


def famsim(X, fam) -> dict:
    cls = [c for c in FAM3 + ("hajime", "other") if sum(f == c for f in fam) >= 3]
    fam = np.asarray(fam)
    C = l2(np.stack([X[fam == c].mean(0) for c in cls])) if cls else np.zeros((0, X.shape[1]))
    return {"classes": cls, "cos": [[r4(v) for v in row] for row in (C @ C.T)],
            "n": {c: int((fam == c).sum()) for c in cls}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--src", action="append", default=[], help="name=path (run dir, xembed dir or .npz)")
    ap.add_argument("--part", default="test", choices=("test", "val"))
    ap.add_argument("--msrc", default=None, help="xembed dir with msrc units (variant 1-NN)")
    ap.add_argument("--unseen", default=None, help="xembed dir of the iotmal unseen pool (E29)")
    ap.add_argument("--umap-max", type=int, default=20000, help="max points per UMAP (random subsample, seed 0)")
    ap.add_argument("--no-umap", action="store_true")
    ap.add_argument("--min-camp", type=int, default=5)
    a = ap.parse_args()
    run = Path(a.run).resolve()
    out, i = run / "cluster", 1
    while True:
        try:
            out.mkdir()
            break
        except FileExistsError:
            i += 1
            out = run / f"cluster-{i}"
    logf = open(out / "log.txt", "a")

    def log(*x):
        m = time.strftime("%H:%M:%S ") + " ".join(map(str, x))
        print(m, flush=True)
        logf.write(m + "\n")
        logf.flush()
    json.dump({"kind": "cluster", "args": vars(a), "run": str(run), "git": git_hash(), "seed": 0,
               "host": os.uname().nodename, "started": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(out / "config.json", "w"), indent=1)
    t0 = time.time()
    units = [json.loads(x) for x in open(run / "units.jsonl")]
    inpart = (lambda u: u["part"] == "test") if a.part == "test" else (lambda u: u["part"] == "val" and u["half"] == "cal")
    srcs = {"ours": load_source(str(run))}
    for s in a.src:
        name, path = s.split("=", 1)
        srcs[name] = load_source(path)
    rng = np.random.default_rng(0)
    mal_s = [u for u in units if u["view"] == "static" and inpart(u) and u["corpus"] in MAL]
    ben_s = [u for u in units if u["view"] == "static" and inpart(u) and u["corpus"] == "iotfw"]
    ben_s = [ben_s[j] for j in sorted(rng.choice(len(ben_s), min(len(ben_s), len(mal_s)), replace=False))] if ben_s else []
    runs = [u for u in units if u["view"] == "network" and inpart(u) and u["active"] == 1]
    camp_n = Counter(u["campaign"] for u in units if u["view"] == "static" and inpart(u) and u["corpus"] == "paired"
                     and u["campaign"] != "none")
    camp_ok = {c for c, n in camp_n.items() if n >= a.min_camp}
    fam = lambda u: u["family"] if u["family"] in FAM3 else None  # noqa: E731
    camp = lambda u: u["campaign"] if u.get("campaign") in camp_ok else None  # noqa: E731
    M = {"part": a.part, "n": {"static_malware": len(mal_s), "static_benign_sample": len(ben_s), "runs_active": len(runs),
                               "campaigns_ge_min": len(camp_ok)}}
    for name, src in srcs.items():
        for view, key, U0 in (("static", "static", mal_s), ("network", "net", runs)):
            U, X = sub(src, key, U0)
            if not len(U):
                continue
            res = {"n": len(U)}
            res.update(cluster_scores(X, {"family": [fam(u) for u in U], "campaign": [camp(u) for u in U]}))
            if view == "static":
                Ub, Xb = sub(src, key, ben_s)
                if len(Ub):
                    from sklearn.metrics import silhouette_score
                    XX = np.concatenate([X, Xb])
                    yy = np.r_[np.ones(len(X)), np.zeros(len(Xb))]
                    res["mal_vs_benign_silhouette_cos"] = r4(silhouette_score(XX, yy, metric="cosine",
                                                                              sample_size=min(5000, len(yy)), random_state=0))
            json.dump(famsim(X, [u["family"] or "none" for u in U]), open(out / f"famsim_{name}_{view}.json", "w"), indent=1)
            if not a.no_umap:
                import umap
                Ua, Xa = (U + Ub, np.concatenate([X, Xb])) if view == "static" and len(Ub) else (U, X)
                if len(Ua) > a.umap_max:
                    j = np.sort(rng.choice(len(Ua), a.umap_max, replace=False))
                    Ua, Xa = [Ua[k] for k in j], Xa[j]
                Y = umap.UMAP(n_components=2, metric="cosine", random_state=0, n_neighbors=15, min_dist=0.1).fit_transform(Xa)
                np.save(out / f"umap_{name}_{view}.npy", Y.astype(np.float32))
                json.dump([{"unit": u["unit"], "corpus": u.get("corpus", "paired"), "family": u["family"], "campaign": u.get("campaign"),
                            "isa": u["isa"]} for u in Ua], open(out / f"umap_{name}_{view}_ids.json", "w"))
            M.setdefault(name, {})[view] = res
            log(f"{name} {view}: n {len(U)} fam {json.dumps(res.get('family', {}))[:300]}")
        M.setdefault(name, {})["agreement"] = agreement(src, mal_s, runs, camp_ok)
        log(f"{name} agreement: {M[name]['agreement']}")
    M["c2_matrix"] = c2_matrix([u for u in units if u["view"] == "static" and inpart(u) and u["corpus"] == "paired"])
    json.dump(M["c2_matrix"], open(out / "c2_matrix.json", "w"), indent=1)
    if a.msrc:
        M["msrc_variant_1nn"] = msrc_1nn(run, units, Path(a.msrc))
        log(f"msrc 1-NN: {M['msrc_variant_1nn']}")
    if a.unseen:
        M["E29"] = e29(units, srcs["ours"], Path(a.unseen), out, inpart)
        log(f"E29: {json.dumps(M['E29'])[:400]}")
    json.dump(M, open(out / "metrics.json", "w"), indent=1, sort_keys=True)
    log(f"done in {time.time() - t0:.0f}s -> {out}")


def agreement(src, mal_s, runs, camp_ok) -> dict:
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    first = {}
    for u in sorted(runs, key=lambda u: u["unit"]):
        first.setdefault(u["bin"], u)
    pb = [u for u in mal_s if u["corpus"] == "paired" and u["unit"] in first]
    Us, Xs = sub(src, "static", pb)
    Un, Xn = sub(src, "net", [first[u["unit"]] for u in Us])
    keep = {u["bin"] for u in Un}
    si = [i for i, u in enumerate(Us) if u["unit"] in keep]
    Us, Xs = [Us[i] for i in si], Xs[si]
    if len(Us) < 20:
        return {"n": len(Us)}
    k = max(2, len({u["campaign"] for u in Us if u["campaign"] in camp_ok}))
    cs = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(Xs)
    cn = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(Xn)
    c = np.array([u["campaign"] for u in Us])

    def nn_camp(X):
        S = X @ X.T
        np.fill_diagonal(S, -np.inf)
        return c[S.argmax(1)]
    has = c != "none"
    ns, nn = nn_camp(Xs), nn_camp(Xn)
    return {"n": len(Us), "k": k, "ARI_static_vs_network": r4(adjusted_rand_score(cs, cn)),
            "NMI_static_vs_network": r4(normalized_mutual_info_score(cs, cn)),
            "same_campaign_1nn_both": r4(float(((ns == c) & (nn == c))[has].mean())) if has.any() else None,
            "same_campaign_1nn_static": r4(float((ns == c)[has].mean())) if has.any() else None,
            "same_campaign_1nn_network": r4(float((nn == c)[has].mean())) if has.any() else None}


def c2_matrix(pu) -> dict:
    by = defaultdict(set)
    for u in pu:
        if u["campaign"] != "none":
            by[u["family"] or "none"].add(u["campaign"])
    fams = sorted(by)
    return {"families": fams, "n_campaigns": {f: len(by[f]) for f in fams},
            "jaccard": [[r4(len(by[f] & by[g]) / max(1, len(by[f] | by[g]))) for g in fams] for f in fams],
            "shared": [[len(by[f] & by[g]) for g in fams] for f in fams]}


def manifest_field(keys: set, field: str) -> dict:
    return {(r["corpus"], r["id"]): r[field] for r in csv.DictReader(open(P.BUILD / "manifest.csv"))
            if (r["corpus"], r["id"]) in keys}


def msrc_1nn(run, units, xd: Path) -> dict:
    mu = [u for u in units if u["view"] == "static" and u["corpus"] == "msrc"]
    eu = [json.loads(x) for x in open(xd / "units.jsonl")]
    eu = [u for u in eu if u.get("corpus") == "msrc" and u.get("view", "static") == "static"]
    var = manifest_field({(u["corpus"], u["id"]) for u in mu + eu}, "variant")
    opt = manifest_field({(u["corpus"], u["id"]) for u in mu + eu}, "opt")
    rs = load_source(str(run))["static"]
    es = load_source(str(xd))["static"]
    G, GX = [], []
    for U, (ids, X) in ((mu, rs), (eu, es)):
        ix = {u: i for i, u in enumerate(ids)}
        for u in U:
            if u["unit"] in ix:
                G.append(u)
                GX.append(X[ix[u["unit"]]])
    GX = np.stack(GX)
    q = [i for i, u in enumerate(G) if u in eu]
    S = GX[q] @ GX.T
    hits, n = 0, 0
    for r, i in enumerate(q):
        vi, isa, oi = var[(G[i]["corpus"], G[i]["id"])], G[i]["isa"], opt[(G[i]["corpus"], G[i]["id"])]
        ok = np.array([j != i and (G[j]["isa"] != isa or opt[(G[j]["corpus"], G[j]["id"])] != oi) for j in range(len(G))])
        s = np.where(ok, S[r], -np.inf)
        j = int(s.argmax())
        hits += int(var[(G[j]["corpus"], G[j]["id"])] == vi)
        n += 1
    return {"n_query": n, "n_gallery": len(G), "variant_1nn_acc": r4(hits / max(1, n)),
            "note": "query = msrc units of the extra dir; gallery = all msrc units, same ISA + opt excluded"}


def e29(units, src, xd: Path, out: Path, inpart) -> dict:
    """iotmal unseen -> nearest known-campaign centroid of the paired static units (all parts)."""
    pu = [u for u in units if u["view"] == "static" and u["corpus"] == "paired" and u["campaign"] != "none"]
    U, X = sub(src, "static", pu)
    camps = sorted({u["campaign"] for u in U})
    ci = {c: k for k, c in enumerate(camps)}
    y = np.array([ci[u["campaign"]] for u in U])
    C = l2(np.stack([X[y == k].mean(0) for k in range(len(camps))]))
    # calibration on the part's paired binaries (leave-own-binary-out centroid would be exact; the part units
    # are part of the centroids, so the threshold is optimistic; reported as such)
    te = np.array([inpart(u) for u in U])
    St = X[te] @ C.T
    best, cos_t = St.argmax(1), St.max(1)
    corr = best == y[te]
    order = np.argsort(-cos_t)
    prec = np.cumsum(corr[order]) / np.arange(1, len(order) + 1)
    ok = np.where(prec >= 0.9)[0]
    thr = float(cos_t[order][ok.max()]) if len(ok) else 1.0
    ids = json.load(open(xd / "ids_static.json"))
    E = l2(np.load(xd / "emb_static.npy"))
    eu = {json.loads(x)["unit"]: json.loads(x) for x in open(xd / "units.jsonl")}
    S = E @ C.T
    nb, ns = S.argmax(1), S.max(1)
    with gzip.open(out / "e29_links.jsonl.gz", "wt") as fh:
        for k, u in enumerate(ids):
            m = eu.get(u, {})
            fh.write(json.dumps({"unit": u, "isa": m.get("isa"), "family5": m.get("family5"), "campaign": camps[nb[k]],
                                 "cos": r4(ns[k]), "linked": bool(ns[k] >= thr)}) + "\n")
    hist, edges = np.histogram(ns, bins=40, range=(-1, 1))
    json.dump({"edges": edges.tolist(), "unseen": hist.tolist(),
               "calib_correct": np.histogram(cos_t[corr], bins=40, range=(-1, 1))[0].tolist(),
               "calib_wrong": np.histogram(cos_t[~corr], bins=40, range=(-1, 1))[0].tolist()},
              open(out / "e29_hist.json", "w"))
    linked = ns >= thr
    top = Counter(camps[nb[k]] for k in np.where(linked)[0]).most_common(20)
    return {"n_unseen": len(ids), "n_campaigns": len(camps), "threshold_prec90": r4(thr),
            "calib_n": int(te.sum()), "calib_top1_acc": r4(float(corr.mean())) if len(corr) else None,
            "n_linked": int(linked.sum()), "share_linked": r4(float(linked.mean())), "top_campaigns": top,
            "note": "threshold: precision >= 0.9 of nearest-centroid campaign links on the part's paired binaries "
                    "(their units are in the centroids: optimistic)"}


if __name__ == "__main__":
    main()
