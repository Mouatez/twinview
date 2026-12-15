"""E8 / E23 metrics from the embeddings of the robustness units (CPU; reads only saved embeddings).

    python -I src/full/robust/score.py net    <run dir> <xembed dir of a robust-net units.json>
    python -I src/full/robust/score.py static <run dir> <xembed dir of a robust-static units.json>
    python -I src/full/robust/score.py pairs  <run dir> <xembed dir> --pairs <robust-lists>/iotmalx_pairs.json
    python -I src/full/robust/score.py obf    <run dir> <xembed dir> --groups <robust-lists>/obf_groups.json

<run dir> = a train_xv.py run (units.jsonl, emb_static.npy, emb_net.npy): its fit (train) part trains the
downstream models, its cal part (val half cal; with --eval-on val semantics: val) fixes the thresholds.
Models (as xeval.py): D-ss = evaluate.logreg on fit static (malware 1 vs iotfw 0), threshold = max F1 on cal;
family = cosine kNN vote k 10 (evaluate.knn_vote) over fam3 (gafgyt, mirai, tsunami).
  net     per variant (E8 early n<N>/t<T>, E23 edits, base): R p2s and s2p (variant runs vs the run's test paired
          static embeddings; MRR, R@1, R@10; full and same-ISA gallery; active runs), F-sp (fit static -> variant
          runs) and F-pp (fit active runs -> variant runs) macro-F1, mean cosine to the base run embedding.
  static  per variant (base, strip, strip_rc): D-ss AUROC (malware vs iotfw), recall and FPR at the cal threshold,
          F-ss macro-F1 (fit static malware -> variant), mean cosine(variant, run embedding of the original);
          also on the changed files only.
  pairs   iotmalx packed vs unpacked: cosine(packed, unpacked), malware recall of each half at the cal threshold,
          family agreement of the kNN vote; per ISA.
  obf     mollvm / iotobf: cosine(obf, the none member of its group) per pass, malware recall at the cal
          threshold per pass, family (all mirai or gafgyt sources) kNN accuracy per pass.
Output: <xembed dir>/score-<kind>[-2, ...]/ metrics.json, preds.jsonl.gz (per unit: variant, scores), config.json.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "8"

import argparse  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feas"))
from feas.evaluate import knn_vote, retrieval  # noqa: E402
from full.robust.netvar import git_hash  # noqa: E402

FAM3 = ("gafgyt", "mirai", "tsunami")


def r6(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 6)


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return r6(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def best_threshold(y, s):
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[int(np.argmax(f[:-1]))]) if len(t) else 0.5


def macro_f1(y, pred):
    from sklearn.metrics import f1_score
    labs = sorted(set(y))
    return r6(f1_score(y, pred, labels=labs, average="macro", zero_division=0)) if len(y) else None


class Run:
    def __init__(self, run: Path):
        U = [json.loads(x) for x in open(run / "units.jsonl")]
        self.S = {u["unit"]: u for u in U if u["view"] == "static"}
        self.N = {u["unit"]: u for u in U if u["view"] == "network"}
        self.ES = self._emb(run, "static")
        self.EN = self._emb(run, "net")

    @staticmethod
    def _emb(run, key):
        E = np.load(run / f"emb_{key}.npy")
        return {u: E[i] for i, u in enumerate(json.load(open(run / f"ids_{key}.json")))}

    def static(self, pred):
        us = [u for u in self.S.values() if u["unit"] in self.ES and pred(u)]
        return us, np.stack([self.ES[u["unit"]] for u in us]) if us else np.zeros((0, 896), np.float32)

    def net(self, pred):
        us = [u for u in self.N.values() if u["unit"] in self.EN and pred(u)]
        return us, np.stack([self.EN[u["unit"]] for u in us]) if us else np.zeros((0, 896), np.float32)


def cal_part(u):
    return u["part"] == "val" and u.get("half", "cal") in ("cal", "")


class Models:
    """D-ss LR + cal threshold, fam3 kNN galleries (fit static malware, fit active runs)."""

    def __init__(self, R: Run):
        fu, fX = R.static(lambda u: u["part"] == "train" and u["corpus"] in ("paired", "iotmal", "msrc", "iotfw"))
        cu, cX = R.static(lambda u: cal_part(u) and u["corpus"] in ("paired", "iotmal", "msrc", "iotfw"))
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        # = evaluate.logreg (standardized LR, C 1), fitted once
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(fX, [u["label"] for u in fu])
        self.j = list(self.clf.classes_).index(1)
        self.t = best_threshold([u["label"] for u in cu], self.det(cX))
        self.fam_s = R.static(lambda u: u["part"] == "train" and u["label"] == 1 and u.get("family") in FAM3)
        self.fam_n = R.net(lambda u: u["part"] == "train" and u.get("active") == 1 and u.get("family") in FAM3)

    def det(self, X):
        return self.clf.predict_proba(X)[:, self.j] if len(X) else np.zeros(0)

    def fam(self, gallery, X):
        gu, gX = gallery
        cls, P = knn_vote(gX, [u["family"] for u in gu], X, 10)
        return [cls[i] for i in P.argmax(1)] if len(X) else []


def load_xembed(d: Path):
    U = {}
    for x in open(d / "units.jsonl"):
        u = json.loads(x)
        U[(u["view"], u["unit"])] = u
    out = {}
    for view, key in (("static", "static"), ("network", "net")):
        if (d / f"emb_{key}.npy").exists():
            E = np.load(d / f"emb_{key}.npy")
            out[view] = [(U[(view, i)], E[k]) for k, i in enumerate(json.load(open(d / f"ids_{key}.json")))]
    return out


def score_net(R, Mo, X, out):
    tsu, tsX = R.static(lambda u: u["part"] == "test" and u["corpus"] == "paired")
    sk, sa = [u["unit"] for u in tsu], [u["isa"] for u in tsu]
    by = defaultdict(list)
    for u, e in X["network"]:
        by[u["variant"]].append((u, e))
    res = {}
    for v, rows in sorted(by.items()):
        act = [(u, e) for u, e in rows if u.get("active") == 1]
        nu, nX = [u for u, _ in act], np.stack([e for _, e in act]) if act else np.zeros((0, 896), np.float32)
        nk, na = [u["bin"] for u in nu], [u["isa"] for u in nu]
        m = {"n_runs": len(rows), "n_active": len(act)}
        for scope, a1, a2 in (("same_isa", (sa, na), (na, sa)), ("full", (), ())):
            for name, r in (("s2p", retrieval(tsX, sk, nX, nk, *a1)), ("p2s", retrieval(nX, nk, tsX, sk, *a2))):
                m[f"{name}|{scope}"] = {k: r6(x) for k, x in r.items() if k != "ranks"}
        fi = [i for i, u in enumerate(nu) if u.get("family") in FAM3]
        y = [nu[i]["family"] for i in fi]
        if fi:
            m["F-sp_macroF1"] = macro_f1(y, Mo.fam(Mo.fam_s, nX[fi]))
            m["F-pp_macroF1"] = macro_f1(y, Mo.fam(Mo.fam_n, nX[fi]))
            m["n_fam"] = dict(Counter(y))
        cos = [float(e @ R.EN[u["stem"]]) for u, e in rows if u["stem"] in R.EN]
        m["cos_to_run_emb"] = {"mean": r6(np.mean(cos)) if cos else None, "p10": r6(np.quantile(cos, .1)) if cos else None}
        m["n_kept_median"] = r6(np.median([u.get("n_kept") or 0 for u, _ in rows]))
        res[v] = m
        for u, e in act:
            out.write(json.dumps({"variant": v, "unit": u["stem"], "bin": u["bin"]}) + "\n")
    return res


def score_static(R, Mo, X, out):
    by = defaultdict(list)
    for u, e in X["static"]:
        by[u["variant"]].append((u, e))
    res = {}
    for v, rows in sorted(by.items()):
        for sub, keep in (("all", lambda u: True), ("changed", lambda u: u.get("changed"))):
            rr = [(u, e) for u, e in rows if keep(u)]
            if not rr:
                continue
            us, E = [u for u, _ in rr], np.stack([e for _, e in rr])
            y = np.array([u["label"] for u in us])
            s = Mo.det(E)
            m = {"n": len(us), "n_malware": int(y.sum()), "AUROC": auroc(y, s),
                 "recall": r6((s[y == 1] >= Mo.t).mean()) if (y == 1).any() else None,
                 "FPR": r6((s[y == 0] >= Mo.t).mean()) if (y == 0).any() else None, "threshold": r6(Mo.t)}
            fi = [i for i, u in enumerate(us) if u.get("family") in FAM3]
            if fi:
                m["F-ss_macroF1"] = macro_f1([us[i]["family"] for i in fi], Mo.fam(Mo.fam_s, E[fi]))
            cos = [float(e @ R.ES[u["sha256"]]) for u, e in rr if u["sha256"] in R.ES]
            m["cos_to_original"] = r6(np.mean(cos)) if cos else None
            res[f"{v}|{sub}"] = m
            if sub == "all":
                for u, sc in zip(us, s):
                    out.write(json.dumps({"variant": v, "unit": u["sha256"], "y": int(u["label"]), "score": r6(sc)}) + "\n")
    return res


def score_pairs(R, Mo, X, pairs, out):
    E = {u["unit"]: (u, e) for u, e in X["static"]}
    P = [p for p in pairs if p["packed"] in E and p["unpacked"] in E]
    if not P:
        return {"n": 0}
    A = np.stack([E[p["packed"]][1] for p in P])
    B = np.stack([E[p["unpacked"]][1] for p in P])
    sa, sb = Mo.det(A), Mo.det(B)
    fa, fb = Mo.fam(Mo.fam_s, A), Mo.fam(Mo.fam_s, B)
    cos = (A * B).sum(1)
    res = {"n": len(P), "cos_mean": r6(cos.mean()), "cos_p10": r6(np.quantile(cos, .1)),
           "recall_packed": r6((sa >= Mo.t).mean()), "recall_unpacked": r6((sb >= Mo.t).mean()),
           "family_agree": r6(np.mean([x == y for x, y in zip(fa, fb)])), "by_isa": {}}
    for isa in sorted({p["isa"] for p in P}):
        i = np.array([p["isa"] == isa for p in P])
        res["by_isa"][isa] = {"n": int(i.sum()), "cos_mean": r6(cos[i].mean()), "recall_packed": r6((sa[i] >= Mo.t).mean()),
                              "recall_unpacked": r6((sb[i] >= Mo.t).mean())}
    for p, c, x, y in zip(P, cos, sa, sb):
        out.write(json.dumps({"packed": p["packed"], "unpacked": p["unpacked"], "cos": r6(c), "s_packed": r6(x),
                              "s_unpacked": r6(y)}) + "\n")
    return res


def score_obf(R, Mo, X, groups, out):
    E = {u["unit"]: (u, e) for u, e in X["static"]}
    res = {}
    by = defaultdict(list)
    for g, d in groups["groups"].items():
        for ps, ss in d.items():
            for s in ss:
                if s in E:
                    by[(g.split("|")[0], ps)].append(s)
    for (c, ps), ss in sorted(by.items()):
        Xo = np.stack([E[s][1] for s in ss])
        sc = Mo.det(Xo)
        fam = [E[s][0].get("family5", "") for s in ss]
        pred = Mo.fam(Mo.fam_s, Xo)
        fi = [i for i, f in enumerate(fam) if f in FAM3]
        res[f"{c}|{ps}"] = {"n": len(ss), "recall": r6((sc >= Mo.t).mean()),
                            "family_acc": r6(np.mean([pred[i] == fam[i] for i in fi])) if fi else None}
        for s, x in zip(ss, sc):
            out.write(json.dumps({"corpus": c, "pass": ps, "unit": s, "score": r6(x)}) + "\n")
    cos = defaultdict(list)
    for r in groups["reference"]:
        if r["ref"] in E and r["obf"] in E:
            cos[f"{r['group'].split('|')[0]}|{r['pass']}"].append(float(E[r["ref"]][1] @ E[r["obf"]][1]))
    for k, v in cos.items():
        res.setdefault(k, {})["cos_to_none_mean"] = r6(np.mean(v))
        res[k]["n_ref_pairs"] = len(v)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("net", "static", "pairs", "obf"))
    ap.add_argument("run")
    ap.add_argument("xembed")
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--groups", default=None)
    a = ap.parse_args()
    run, xd = Path(a.run), Path(a.xembed)
    out, i = xd / f"score-{a.kind}", 1
    while out.exists():
        i += 1
        out = xd / f"score-{a.kind}-{i}"
    out.mkdir()
    t0 = time.time()
    json.dump({"kind": f"robust-score-{a.kind}", "args": vars(a), "git": git_hash(), "host": os.uname().nodename,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(out / "config.json", "w"), indent=1)
    R = Run(run)
    Mo = Models(R)
    X = load_xembed(xd)
    with gzip.open(out / "preds.jsonl.gz", "wt") as fh:
        if a.kind == "net":
            M = score_net(R, Mo, X, fh)
        elif a.kind == "static":
            M = score_static(R, Mo, X, fh)
        elif a.kind == "pairs":
            M = score_pairs(R, Mo, X, json.load(open(a.pairs)), fh)
        else:
            M = score_obf(R, Mo, X, json.load(open(a.groups)), fh)
    M["_meta"] = {"threshold": r6(Mo.t), "seconds": round(time.time() - t0, 1)}
    json.dump(M, open(out / "metrics.json", "w"), indent=1, sort_keys=True)
    print(json.dumps({k: (v.get("p2s|full", {}).get("MRR"), v.get("F-sp_macroF1")) if a.kind == "net" else v
                      for k, v in M.items()})[:3000])
    print(out)


if __name__ == "__main__":
    main()
