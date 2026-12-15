"""Weak family labels for the paired set from a static family classifier trained on set C labels.

Only a labeller, not a result: logistic regression on hashed tokens of S1 (header), S2 (section and
segment names/flags), S3 (strings, incl. XOR-decoded), S4 (symbol names) and S7 (packer). Classes:
mirai, gafgyt, tsunami, other (all smaller C families). Trained on the C train split, scored on the C
val and test splits, then applied to every paired binary. Labels with probability >= CONF are kept.

    python -I src/feas/weak_labels.py --manifest data/subset/manifest.csv --features data/features/static \
        --out data/subset/weak_labels.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

CONF = 0.9
MAIN = ("mirai", "gafgyt", "tsunami")
RE_TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{2,}")


def tokens(j: dict) -> list[str]:
    t = []
    s1 = j.get("S1") or {}
    t += [f"s1_{k}={s1.get(k)}" for k in ("machine", "endian", "linkage", "stripped", "has_shdr", "osabi")]
    s2 = j.get("S2") or {}
    t += [f"sec_{c['name']}" for c in s2.get("sections", [])]
    t += [f"seg_{c['type']}_{c['flags']}" for c in s2.get("segments", [])]
    s3 = j.get("S3") or {}
    for src, cats in (("s", s3.get("cats", {})), ("x", (s3.get("decoded") or {}).get("cats", {}))):
        for c, vals in cats.items():
            for v in vals:
                t.append(f"{src}{c}:{v[:60]}")
                t += [f"w:{w.lower()}" for w in RE_TOK.findall(v)]
    s4 = j.get("S4") or {}
    t += [f"fn:{f}" for f in s4.get("functions", [])[:400]]
    s7 = j.get("S7") or {}
    t.append(f"upx={bool(s7.get('upx'))}")
    return t


def load(feat_dir, h):
    p = os.path.join(feat_dir, h + ".json")
    return tokens(json.load(open(p))) if os.path.exists(p) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.manifest)))
    c_rows = [r for r in rows if r["corpus"] == "static"]
    p_rows = [r for r in rows if r["corpus"] == "paired"]
    lab = lambda r: r["family_norm"] if r["family_norm"] in MAIN else "other"  # noqa: E731
    hv = HashingVectorizer(analyzer=lambda x: x, n_features=2 ** 20, alternate_sign=False, norm=None)
    docs = {r["hash"]: load(a.features, r["hash"]) for r in c_rows + p_rows}
    tr = [r for r in c_rows if r["split"] == "train"]
    tf = TfidfTransformer(sublinear_tf=True)
    Xtr = tf.fit_transform(hv.transform([docs[r["hash"]] for r in tr]))
    ytr = [lab(r) for r in tr]
    clf = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced")
    clf.fit(Xtr, ytr)
    rep = {"train": dict(Counter(ytr)), "classes": list(clf.classes_)}
    for sp in ("val", "test"):
        ev = [r for r in c_rows if r["split"] == sp]
        X = tf.transform(hv.transform([docs[r["hash"]] for r in ev]))
        y = [lab(r) for r in ev]
        pr = clf.predict(X)
        prob = clf.predict_proba(X).max(1)
        hi = prob >= CONF
        rep[sp] = {"n": len(y), "acc": round(accuracy_score(y, pr), 4),
                   "macro_f1": round(f1_score(y, pr, average="macro"), 4),
                   "acc_upx": round(accuracy_score([v for v, r in zip(y, ev) if r["upx"] == "1"],
                                                   [p for p, r in zip(pr, ev) if r["upx"] == "1"]), 4),
                   "acc_noupx": round(accuracy_score([v for v, r in zip(y, ev) if r["upx"] == "0"],
                                                     [p for p, r in zip(pr, ev) if r["upx"] == "0"]), 4),
                   "coverage_conf": round(float(hi.mean()), 4),
                   "acc_conf": round(accuracy_score(np.array(y)[hi], pr[hi]), 4) if hi.any() else None,
                   "macro_f1_conf": round(f1_score(np.array(y)[hi], pr[hi], average="macro"), 4) if hi.any() else None,
                   "report": classification_report(y, pr, output_dict=True, zero_division=0)}
    X = tf.transform(hv.transform([docs[r["hash"]] for r in p_rows]))
    P = clf.predict_proba(X)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["hash", "split", "isa", "activity", "upx", "pred", "conf", "weak_label"])
        for r, p in zip(p_rows, P):
            k = int(p.argmax())
            w.writerow([r["hash"], r["split"], r["isa"], r["activity"], r["upx"], clf.classes_[k], round(float(p[k]), 4),
                        clf.classes_[k] if p[k] >= CONF else ""])
    conf = P.max(1)
    pred = clf.classes_[P.argmax(1)]
    rep["paired"] = {"n": len(p_rows), "pred": dict(Counter(pred)),
                     "kept_conf": dict(Counter(pred[conf >= CONF])), "kept_frac": round(float((conf >= CONF).mean()), 4),
                     "conf_q": [round(float(x), 3) for x in np.quantile(conf, [0.1, 0.25, 0.5, 0.75, 0.9])],
                     "empty_docs": sum(1 for r in p_rows if not docs[r["hash"]])}
    json.dump(rep, open(os.path.splitext(a.out)[0] + "_report.json", "w"), indent=1)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "report"} if isinstance(v, dict) else v)
                      for k, v in rep.items()}, indent=1))


if __name__ == "__main__":
    main()
