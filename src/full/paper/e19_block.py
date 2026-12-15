"""E19 VirusTotal-unknown block U1-U4 from the raw outputs of the S-unk runs (embeddings, preds; no training).

U1 novelty: 1 - max cosine to the train malware (static); share of VT-unknown test binaries in a campaign with train members.
U2 attribution: kNN (k 10) family vote from the labelled train paired binaries; precision-coverage on the VT-known test
   binaries; coverage of the VT-unknown binaries at the vote threshold with precision >= 0.95 on VT-known; agreement
   with the majority family of the shared C2 campaign (spec v1 masks the C2 strings, so the check is not circular).
U3 detection: TPR at the D-ss (lr) cal threshold, VT-unknown vs VT-known test binaries.
U4 retrieval: p->s MRR (same-ISA gallery, ties = half rank) of the active test runs, VT-unknown vs VT-known.
Cache: <PAPER_OUT>/data/e19_<run>.json.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import OUT, fam3, group, jload, jsonl, manifest, metrics, xeval_dir  # noqa: E402


def norm(X):
    return X / np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))


def compute(run: Path) -> dict:
    cache = OUT / "data" / f"e19_{run.name}.json"
    if cache.exists():
        return json.load(open(cache))
    man = manifest()
    U = list(jsonl(run / "units.jsonl"))
    S = {u["unit"]: u for u in U if u["view"] == "static"}
    N = {u["unit"]: u for u in U if u["view"] == "network"}
    ids_s, ids_n = jload(run / "ids_static.json"), jload(run / "ids_net.json")
    Xs, Xn = norm(np.load(run / "emb_static.npy")), norm(np.load(run / "emb_net.npy"))
    si = {u: i for i, u in enumerate(ids_s)}
    vk = lambda u: man.get(u.get("md5") or u.get("id"), {}).get("vt_known") == "1"  # noqa: E731
    test = [u for u in S.values() if u["part"] == "test" and u["corpus"] == "paired"]
    tr_mal = [u for u in S.values() if u["part"] == "train" and u["label"] == 1 and u["unit"] in si]
    tr_lab = [u for u in tr_mal if u["corpus"] == "paired" and fam3(u["family"]) in ("gafgyt", "mirai", "tsunami")]
    G = Xs[[si[u["unit"]] for u in tr_mal]]
    GL = Xs[[si[u["unit"]] for u in tr_lab]]
    yl = np.array([fam3(u["family"]) for u in tr_lab])
    T = Xs[[si[u["unit"]] for u in test]]
    known = np.array([vk(u) for u in test])
    out = {"run": run.name, "n_test_known": int(known.sum()), "n_test_unknown": int((~known).sum())}
    # U1
    nn = 1 - (T @ G.T).max(1)
    out["U1"] = {"nn_dist_median_known": float(np.median(nn[known])), "nn_dist_median_unknown": float(np.median(nn[~known])),
                 "hist_bins": np.linspace(0, 0.6, 31).tolist(),
                 "hist_known": np.histogram(nn[known], np.linspace(0, 0.6, 31))[0].tolist(),
                 "hist_unknown": np.histogram(nn[~known], np.linspace(0, 0.6, 31))[0].tolist()}
    camp_train = {u["campaign"] for u in tr_mal if u.get("campaign", "none") != "none"}
    cu = [u.get("campaign", "none") for u, k in zip(test, known) if not k]
    out["U1"]["share_unknown_in_train_campaign"] = float(np.mean([c in camp_train for c in cu])) if cu else None
    ck = [u.get("campaign", "none") for u, k in zip(test, known) if k]
    out["U1"]["share_known_in_train_campaign"] = float(np.mean([c in camp_train for c in ck])) if ck else None
    # U2 kNN vote
    S2 = T @ GL.T
    top = np.argsort(-S2, axis=1)[:, :10]
    pred, conf = [], []
    for row in top:
        c = Counter(yl[row])
        f, n = c.most_common(1)[0]
        pred.append(f)
        conf.append(n / 10)
    pred, conf = np.array(pred), np.array(conf)
    yt = np.array([fam3(u["family"]) for u in test])
    lab = known & np.isin(yt, ["gafgyt", "mirai", "tsunami"])
    curve = []
    for t in np.round(np.arange(0.3, 1.01, 0.1), 2):
        sel = lab & (conf >= t - 1e-9)
        curve.append({"thr": float(t), "coverage": float(sel.sum() / max(1, lab.sum())),
                      "precision": float((pred[sel] == yt[sel]).mean()) if sel.any() else None,
                      "coverage_unknown": float(((~known) & (conf >= t - 1e-9)).sum() / max(1, (~known).sum()))})
    ok = [c for c in curve if c["precision"] is not None and c["precision"] >= 0.95]
    thr95 = ok[0]["thr"] if ok else None
    out["U2"] = {"curve": curve, "thr_prec95": thr95,
                 "coverage_unknown_at_prec95": ok[0]["coverage_unknown"] if ok else None,
                 "pred_unknown_at_prec95": dict(Counter(pred[(~known) & (conf >= (thr95 or 2) - 1e-9)]))}
    camp_fam = {}
    for u in tr_lab:
        camp_fam.setdefault(u.get("campaign", "none"), Counter())[fam3(u["family"])] += 1
    agree = [pred[i] == camp_fam[u["campaign"]].most_common(1)[0][0] for i, u in enumerate(test)
             if not known[i] and u.get("campaign", "none") in camp_fam and u["campaign"] != "none"]
    out["U2"]["campaign_agree"] = float(np.mean(agree)) if agree else None
    out["U2"]["campaign_n"] = len(agree)
    # U3 detection (D-ss lr, test preds, cal threshold)
    xd = xeval_dir(str(run), "test")
    M = metrics(str(run), "test")
    thr = M["D-ss"]["lr"]["threshold"]
    sc = {r["unit"]: r["score"] for r in jsonl(xd / "preds.jsonl.gz")
          if r["task"] == "D-ss" and r["model"] == "lr" and r["part"] == "test"}
    hit = np.array([sc.get(u["unit"], np.nan) >= thr for u in test])
    out["U3"] = {"TPR_known": float(hit[known].mean()), "TPR_unknown": float(hit[~known].mean()),
                 "FPR_iotfw": M["D-ss"]["lr"].get("by_corpus", {}).get("iotfw", {}).get("FPR")}
    # U4 p->s MRR, same-ISA gallery of the test paired binaries
    ni = {u: i for i, u in enumerate(ids_n)}
    gal = [u for u in test]
    gX = T
    rr = {True: [], False: []}
    for q in N.values():
        if q["part"] != "test" or not q.get("active") or q["unit"] not in ni or q["bin"] not in si:
            continue
        cand = [j for j, g in enumerate(gal) if g["isa"] == q["isa"]]
        own = [j for j in cand if gal[j]["unit"] == q["bin"]]
        if not own:
            continue
        s = gX[cand] @ Xn[ni[q["unit"]]]
        so = float(gX[own[0]] @ Xn[ni[q["unit"]]])
        rank = 1 + (s > so).sum() + 0.5 * ((s == so).sum() - 1)
        rr[vk(S[q["bin"]])].append(1 / rank)
    out["U4"] = {"MRR_p2s_known": float(np.mean(rr[True])) if rr[True] else None, "n_known": len(rr[True]),
                 "MRR_p2s_unknown": float(np.mean(rr[False])) if rr[False] else None, "n_unknown": len(rr[False])}
    cache.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(cache, "w"), indent=1)
    return out


def all_runs() -> list[dict]:
    return [compute(r) for r in group("xv-f-sunk-jv3", range(3))]


if __name__ == "__main__":
    for d in all_runs():
        print(json.dumps({k: v for k, v in d.items() if k != "U1"}, indent=1)[:2000])
