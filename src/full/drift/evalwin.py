"""E30 per-window metrics of one model run (CPU; reads only the run embeddings and the manifest).

    python -I src/full/drift/evalwin.py <run dir> --windows docs/full/e30_windows.json \
        --strategy T3 --cut 2017-12-01 [--out <run>/e30win]

Model run = a train_xv.py run (T0/T2/T3) or a reembed run (T1): units.jsonl, emb_static.npy, emb_net.npy,
ids_*.json. Downstream fixed models, as f3_summary.py: D-ss = standardized LR on the fit static units; family =
cosine 10-NN vote over the fit gallery (fam3 gafgyt, mirai, tsunami); R = same-ISA MRR. The fit and cal parts
are the run's own train and val-cal parts (data <= cut of the run; no tuning on test).
Per test window (paired VT-known test binaries by first_submission_date):
  D-ss  recall at the fixed FPR 1 % threshold (the 99th percentile of the iotfw-test LR score), AUROC
        (window malware vs all iotfw test), recall at the cal max-F1 threshold.
  F-ss  static query, static gallery; F-pp pcap query, pcap gallery; F-ps pcap query, static gallery
        (fam3 macro-F1 over the window units; pcaps = active test runs of the window binaries).
  R     MRR s->p and p->s on the window binaries that have an active run (same-ISA gallery = all active test runs).
Output (new dir): <run>/e30win[-2,...]/ metrics.json (per window: n, the metrics above), config.json (with the
commit of GIT_COMMIT), preds.jsonl.gz (raw per-unit outputs for recompute and the group bootstrap of drift/agg.py:
k=s static window unit {unit, g nd_group, w, ds D-ss score, fam, pf family pred}; k=n pcap run {unit, bin, g, w, fam,
pp F-pp pred, ps F-ps pred}; k=r retrieval query {d s2p|p2s, q, g, w, rank}; k=b the iotfw test D-ss scores).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "8"

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feas"))
from feas.evaluate import TIE_EPS, summarize_ranks  # noqa: E402
from full import paths as P  # noqa: E402
from full.drift.windows import window_of  # noqa: E402
from full.robust.score import Models, Run, auroc, macro_f1, r6  # noqa: E402

FAM3 = ("gafgyt", "mirai", "tsunami")


def ranks_of(Q, qk, G, gk, q_arch, g_arch):
    """Per-query ranks exactly as feas.evaluate.retrieval (same-ISA gallery, tie term); -1 = no positive."""
    Q = np.asarray(Q, dtype=np.float32)
    G = np.asarray(G, dtype=np.float32)
    gk = np.asarray(gk, dtype=object)
    ga = np.asarray(g_arch, dtype=object)
    r = np.full(len(qk), -1.0)
    S = Q @ G.T
    for i, k in enumerate(qk):
        s = S[i]
        ok = ga == q_arch[i]
        pos = (gk == k) & ok
        if not pos.any():
            continue
        best = s[pos].max()
        neg = ~pos & ok
        r[i] = 1 + int(((s > best + TIE_EPS) & neg).sum()) + 0.5 * int(((np.abs(s - best) <= TIE_EPS) & neg).sum())
    return r


def git_commit() -> str:
    f = P.REPO / "GIT_COMMIT"
    if f.exists():
        return f.read_text().strip()
    import subprocess
    return subprocess.run(["git", "-C", str(P.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def new_out(run: Path) -> Path:
    base, i, d = run / "e30win", 1, run / "e30win"
    while d.exists():
        i += 1
        d = run / f"e30win-{i}"
    d.mkdir()
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--windows", required=True)
    ap.add_argument("--strategy", required=True)
    ap.add_argument("--cut", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = Path(a.run).resolve()
    W = json.load(open(a.windows))["windows"]
    man = {r["md5"]: r for r in csv.DictReader(open(P.BUILD / "manifest.csv")) if r["corpus"] == "paired"}
    R = Run(run)
    Mo = Models(R)

    # window of each paired test binary (static unit) by first_submission_date
    win_s = {}
    for u in R.S.values():
        if u["part"] == "test" and u["corpus"] == "paired" and u["unit"] in R.ES:
            d = man.get(u["md5"], {}).get("first_submission_date", "")
            w = window_of(d, W) if d else None
            if w:
                win_s[u["unit"]] = w
    # test iotfw (shared across windows) for the D-ss FPR threshold and AUROC negatives
    bu, bX = R.static(lambda u: u["part"] == "test" and u["corpus"] == "iotfw")
    sb = Mo.det(bX)
    t_fpr = float(np.quantile(sb, 0.99)) if len(sb) else 0.5  # FPR 1 % on iotfw test

    # family galleries (fit) once; test static malware and test active runs per window
    out = {}
    rows = [{"k": "b", "ds": [float(x) for x in sb]}]  # full precision: rounding made false ties (AUROC)
    grp = {u["md5"]: u.get("nd_group") or u["md5"] for u in R.S.values() if u.get("md5")}
    runs_by_bin = defaultdict(list)
    for u in R.N.values():
        if u["part"] == "test" and u.get("active") == 1 and u["unit"] in R.EN and u["bin"] in win_s:
            runs_by_bin[u["bin"]].append(u)
    for w in W:
        wid = w["id"]
        sm = [u for u in R.S.values() if win_s.get(u["unit"]) == wid]
        if not sm:
            continue
        sX = np.stack([R.ES[u["unit"]] for u in sm])
        ds = Mo.det(sX)
        y = np.array([u["label"] for u in sm])  # all 1 (paired malware)
        rec = {"n_static": len(sm), "D-ss": {
            "recall_fpr1": r6(float(np.mean(ds >= t_fpr))),
            "recall_cal": r6(float(np.mean(ds >= Mo.t))),
            "AUROC": auroc(np.concatenate([np.ones(len(sm)), np.zeros(len(bu))]), np.concatenate([ds, sb]))}}
        # family
        fam_sm = [u for u in sm if u.get("family") in FAM3]
        pf = {}
        if fam_sm:
            fsX = np.stack([R.ES[u["unit"]] for u in fam_sm])
            pred = Mo.fam(Mo.fam_s, fsX)
            rec["F-ss"] = macro_f1([u["family"] for u in fam_sm], pred)
            pf = {u["unit"]: p for u, p in zip(fam_sm, pred)}
        for u, x in zip(sm, ds):
            rows.append({"k": "s", "unit": u["unit"], "g": grp.get(u["md5"], u["md5"]), "w": wid,
                         "ds": float(x), "fam": u.get("family") or "", "pf": pf.get(u["unit"])})
        nm = [u for b in runs_by_bin for u in runs_by_bin[b] if win_s.get(b) == wid and u.get("family") in FAM3]
        if nm:
            nX = np.stack([R.EN[u["unit"]] for u in nm])
            pp, ps = Mo.fam(Mo.fam_n, nX), Mo.fam(Mo.fam_s, nX)
            rec["F-pp"] = macro_f1([u["family"] for u in nm], pp)
            rec["F-ps"] = macro_f1([u["family"] for u in nm], ps)
            bmd5 = {u["unit"]: u["md5"] for u in R.S.values()}
            for u, a1, a2 in zip(nm, pp, ps):
                b5 = bmd5.get(u["bin"], u["bin"])
                rows.append({"k": "n", "unit": u["unit"], "bin": u["bin"], "g": grp.get(b5, b5), "w": wid,
                             "fam": u["family"], "pp": a1, "ps": a2})
        # retrieval: window binaries with an active run; gallery = all active test runs (same ISA)
        qb = [u for u in sm if u["unit"] in runs_by_bin]
        gal = [u for b in runs_by_bin for u in runs_by_bin[b]]
        if qb and gal:
            qX = np.stack([R.ES[u["unit"]] for u in qb])
            gX = np.stack([R.EN[u["unit"]] for u in gal])
            qk = [u["unit"] for u in qb]
            gk = [u["bin"] for u in gal]
            qa = [u["isa"] for u in qb]
            ga = [u["isa"] for u in gal]
            rk_s2p = ranks_of(qX, qk, gX, gk, qa, ga)
            rk_p2s = ranks_of(gX, gk, qX, qk, ga, qa)
            r_s2p, r_p2s = summarize_ranks(rk_s2p), summarize_ranks(rk_p2s)
            gq = {u["unit"]: grp.get(u["md5"], u["md5"]) for u in qb}
            for u, r_ in zip(qb, rk_s2p):
                rows.append({"k": "r", "d": "s2p", "q": u["unit"], "g": gq[u["unit"]], "w": wid, "rank": float(r_)})
            for u, r_ in zip(gal, rk_p2s):
                rows.append({"k": "r", "d": "p2s", "q": u["unit"], "g": gq.get(u["bin"], u["bin"]), "w": wid,
                             "rank": float(r_)})
            rec["R"] = {"s2p": r6(r_s2p["MRR"]), "p2s": r6(r_p2s["MRR"]),
                        "mean": r6(0.5 * ((r_s2p["MRR"] or 0) + (r_p2s["MRR"] or 0))), "n_query": len(qb)}
        rec["n_fam_static"], rec["n_fam_pcap"] = len(fam_sm), len(nm)
        out[wid] = rec

    d = Path(a.out) if a.out else new_out(run)
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"kind": "e30-evalwin", "run": str(run), "strategy": a.strategy, "cut": a.cut, "windows": a.windows,
           "fpr1_threshold": t_fpr, "cal_threshold": float(Mo.t), "n_iotfw_test": len(bu),
           "git": git_commit()}
    json.dump(cfg, open(d / "config.json", "w"), indent=1)
    json.dump(out, open(d / "metrics.json", "w"), indent=1)
    with gzip.open(d / "preds.jsonl.gz", "wt") as fh:
        for r_ in rows:
            fh.write(json.dumps(r_) + "\n")
    print(run.name, a.strategy, a.cut, json.dumps({k: {"n": v["n_static"], "D-ss": v["D-ss"]["recall_fpr1"],
          "F-ss": v.get("F-ss"), "R": (v.get("R") or {}).get("mean")} for k, v in out.items()}))


if __name__ == "__main__":
    main()
