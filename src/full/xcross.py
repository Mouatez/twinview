"""E16 cross-dataset transfer: downstream models fitted on the run's train part, applied to extra static sets
(iotmal 2021-22 "seen" pool, msrc val + test) that were embedded with xembed.py (CPU; reads saved embeddings only).

    python -I src/full/xcross.py <run dir> <xembed emb dir> [<xembed emb dir> ...] [--name e16]

Per extra set (name = xembed list name), per subset "all" and "new" (units not in the run's units.jsonl):
  detection   D-ss LR of robust/score.py (fit static, threshold = max F1 on cal): recall of the extra malware at the
              cal threshold; AUROC and FPR-matched recall against the run's test iotfw (benign) static units.
  family fam3 (gafgyt, mirai, tsunami; family5 of the unit meta), static queries:
              knn10-paired  cosine kNN k 10, gallery = fit static of the paired corpus only (paired-trained)
              knn10-all     gallery = all fit static malware (paired + iotmal + msrc)
              lr-paired     standardized LR (C 1) on the fit paired static units
              knn10-pcap    gallery = fit active runs (pcap view -> static query: cross-view transfer, F-ps)
              cproto-pcap   nearest family prototype (mean of the fit active-run embeddings)
              macro-F1, accuracy, per-class recall, confusion; per scan year when the meta has it.
Output: <run>/xcross[-2, ...]/ config.json, metrics.json, preds.jsonl.gz (unit, set, score, predictions).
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
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "feas"))
from feas.evaluate import knn_vote  # noqa: E402
from full.robust.netvar import git_hash  # noqa: E402
from full.robust.score import FAM3, Models, Run, auroc, load_xembed, macro_f1, r6  # noqa: E402


def set_name(d: Path) -> str:
    """xembed list name of an emb dir (<run>/xembed-<name>[/emb-<run>])."""
    p = d if d.name.startswith("xembed-") else d.parent
    return p.name[len("xembed-"):]


def is_mal(u) -> int:
    """Unit label of the manifest meta ("malware" / "benign") or of a run unit (1 / 0)."""
    v = u.get("label")
    return int(v in (1, "1", "malware")) if v is not None else int(u.get("corpus") != "iotfw")


def fam_report(y, pred):
    from sklearn.metrics import confusion_matrix
    labs = sorted(set(y) | set(pred))
    cm = confusion_matrix(y, pred, labels=labs).tolist() if y else []
    rec = {c: r6(np.mean([p == c for t, p in zip(y, pred) if t == c])) for c in sorted(set(y))}
    return {"n": len(y), "macroF1": macro_f1(y, pred), "acc": r6(np.mean([a == b for a, b in zip(y, pred)])) if y else None,
            "recall": rec, "n_class": dict(Counter(y)), "labels": labs, "confusion": cm}


class Fam:
    def __init__(self, R: Run, Mo: Models):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        fu, fX = Mo.fam_s
        pi = [i for i, u in enumerate(fu) if u["corpus"] == "paired"]
        self.paired = ([fu[i] for i in pi], fX[pi])
        self.all = Mo.fam_s
        self.pcap = Mo.fam_n
        yp = [u["family"] for u in self.paired[0]]
        self.lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(self.paired[1], yp)
        nu, nX = Mo.fam_n
        self.cls = sorted(set(u["family"] for u in nu))
        P = np.stack([nX[[u["family"] == c for u in nu]].mean(0) for c in self.cls])
        self.proto = P / np.linalg.norm(P, axis=1, keepdims=True)
        self.n_gallery = {"paired": len(yp), "all": len(fu), "pcap": len(nu)}

    def predict(self, X) -> dict:
        out = {}
        for name, g in (("knn10-paired", self.paired), ("knn10-all", self.all), ("knn10-pcap", self.pcap)):
            gu, gX = g
            cls, P = knn_vote(gX, [u["family"] for u in gu], X, 10)
            out[name] = [cls[i] for i in P.argmax(1)]
        out["lr-paired"] = list(self.lr.predict(X))
        out["cproto-pcap"] = [self.cls[i] for i in (X @ self.proto.T).argmax(1)]
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("emb", nargs="+", help="xembed emb dirs (static units)")
    ap.add_argument("--name", default="xcross")
    a = ap.parse_args()
    run = Path(a.run)
    out, i = run / a.name, 1
    while out.exists():
        i += 1
        out = run / f"{a.name}-{i}"
    out.mkdir()
    t0 = time.time()
    json.dump({"kind": "xcross-e16", "args": vars(a), "git": git_hash(), "host": os.uname().nodename,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "emb_configs": {d: json.load(open(Path(d) / "embed_config.json")) for d in a.emb
                               if (Path(d) / "embed_config.json").exists()}},
              open(out / "config.json", "w"), indent=1)
    R = Run(run)
    Mo = Models(R)
    F = Fam(R, Mo)
    bu, bX = R.static(lambda u: u["part"] == "test" and u["label"] == 0)
    sb = Mo.det(bX)
    t1 = float(np.quantile(sb, 0.99))  # FPR 1 % on the test iotfw
    M = {"_meta": {"threshold_cal": r6(Mo.t), "threshold_fpr1": r6(t1), "n_test_benign": len(bu),
                   "fpr_cal_test_benign": r6((sb >= Mo.t).mean()), "n_gallery": F.n_gallery}}
    with gzip.open(out / "preds.jsonl.gz", "wt") as fh:
        for d in a.emb:
            d = Path(d)
            nm = set_name(d)
            X = load_xembed(d).get("static", [])
            us, E = [u for u, _ in X], np.stack([e for _, e in X])
            s = Mo.det(E)
            fp = F.predict(E)
            new = np.array([u["unit"] not in R.S for u in us])
            for sub, keep in (("all", np.ones(len(us), bool)), ("new", new)):
                idx = np.where(keep)[0]
                if not len(idx):
                    continue
                y = np.array([is_mal(us[k]) for k in idx])
                mal = idx[y == 1]
                m = {"n": int(len(idx)), "n_malware": int(len(mal)),
                     "recall_cal": r6((s[mal] >= Mo.t).mean()) if len(mal) else None,
                     "recall_fpr1": r6((s[mal] >= t1).mean()) if len(mal) else None,
                     "AUROC_vs_test_iotfw": auroc(np.r_[np.ones(len(mal)), np.zeros(len(sb))], np.r_[s[mal], sb])
                     if len(mal) else None}
                fi = [k for k in idx if (us[k].get("family5") or us[k].get("family")) in FAM3]
                yf = [us[k].get("family5") or us[k].get("family") for k in fi]
                m["family"] = {mn: fam_report(yf, [fp[mn][k] for k in fi]) for mn in fp}
                yrs = Counter(us[k].get("scan_year") for k in fi if us[k].get("scan_year"))
                if len(yrs) > 1:
                    m["family_by_year"] = {}
                    for yr in sorted(yrs):
                        fy = [k for k in fi if us[k].get("scan_year") == yr]
                        m["family_by_year"][str(yr)] = {
                            mn: fam_report([us[k].get("family5") or us[k].get("family") for k in fy],
                                           [fp[mn][k] for k in fy]) for mn in ("knn10-paired", "knn10-pcap")}
                M[f"{nm}|{sub}"] = m
            for k, u in enumerate(us):
                fh.write(json.dumps({"set": nm, "unit": u["unit"], "new": bool(new[k]), "label": is_mal(u),
                                     "family5": u.get("family5"), "isa": u.get("isa"), "score": r6(s[k]),
                                     **{mn: fp[mn][k] for mn in fp}}) + "\n")
    M["_meta"]["seconds"] = round(time.time() - t0, 1)
    json.dump(M, open(out / "metrics.json", "w"), indent=1, sort_keys=True)
    for k, v in M.items():
        if k != "_meta":
            print(k, v["n"], "recall", v["recall_cal"], "AUROC", v["AUROC_vs_test_iotfw"],
                  {mn: v["family"][mn]["macroF1"] for mn in v["family"]})
    print(out)


if __name__ == "__main__":
    main()
