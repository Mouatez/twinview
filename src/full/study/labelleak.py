"""L4 label leakage: family names and aliases in the static features of D-small.

    python -I src/full/study/labelleak.py [--seeds 5]

Regex (case-insensitive) for family names and aliases in S3 (all categories and the xor-decoded copy),
S4 (function, object and needed names) and build paths (S3 path strings with a source-file or a home path).
Outputs: hits.csv.gz (corpus, id, source, alias, family), share per corpus and source, the agreement of the
alias family with the label (paired: vt.avclass_family via manifest family5; iotmal and msrc: manifest
family5), and the family macro-F1 of a probe on the alias tokens only (hashed bag-of-tokens + LR,
StratifiedGroupKFold(5) by nd_group, 5 seeds) on the labelled malware rows (families with >= 10 rows),
against a majority baseline and an all-S3 probe.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402
from full.study import leakutil as U  # noqa: E402
from full.study.leak import static_atoms, hashed  # noqa: E402

# alias -> canonical family (AVClass names of family5). Common words (sora, omni, wicked, katana, hybrid) are left out.
ALIAS = {
    "mirai": "mirai", "satori": "mirai", "okiru": "mirai", "masuta": "mirai", "owari": "mirai",
    "josho": "mirai", "miori": "mirai", "hakai": "mirai", "yowai": "mirai", "echobot": "mirai", "moobot": "mirai", "mukashi": "mirai", "shiina": "mirai",
    "gafgyt": "gafgyt", "bashlite": "gafgyt", "lizkebab": "gafgyt", "qbot": "gafgyt", "torlus": "gafgyt",
    "lizardstresser": "gafgyt", "bashdoor": "gafgyt", 
    "tsunami": "tsunami", "kaiten": "tsunami", "amnesia": "tsunami",
    "hajime": "hajime", "lightaidra": "lightaidra", "aidra": "lightaidra", "darkaidra": "lightaidra",
    "mozi": "mozi", "xorddos": "xorddos", "xor.ddos": "xorddos", "dofloo": "dofloo", "aesddos": "dofloo",
    "pnscan": "pnscan", "redmenshen": "redmenshen", "bpfdoor": "redmenshen", "ballpit": "ballpit",
    "beastmode": "mirai", "fbot": "fbot", "remaiten": "remaiten", "darknexus": "darknexus",
}
# word boundaries on both sides ("mozi" must not match "Mozilla"); an optional "bot" suffix is allowed
RX = re.compile(r"(?<![a-z])(" + "|".join(sorted(map(re.escape, ALIAS), key=len, reverse=True)) + r")(?:bot)?(?![a-z])",
                re.I)
BUILD = re.compile(r"(/home/|/root/|/tmp/|\\|\.c$|\.cpp$|\.h$|/src/|/build/)")
S3C = ["ip", "domain", "url", "user_agent", "shell", "path", "credential", "other"]


def hits(js: dict) -> list[tuple[str, str]]:
    out = []
    s3 = js.get("S3") or {}
    for src, blk in (("S3", s3.get("cats") or {}), ("S3dec", (s3.get("decoded") or {}).get("cats") or {})):
        for c in S3C:
            for x in blk.get(c) or []:
                for m in RX.findall(x):
                    out.append(("build" if src == "S3" and BUILD.search(x) else src, m.lower()))
    s4 = js.get("S4") or {}
    for x in (s4.get("functions") or []) + (s4.get("objects") or []) + (s4.get("needed") or []):
        for m in RX.findall(x):
            out.append(("S4", m.lower()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    run = U.Run("labelleak", vars(a))
    man = {(r["corpus"], r["id"]): r for r in U.manifest()}
    ds = json.load(open(U.STUDY / "dsmall.json"))
    sidx = {(r["corpus"], r["id"]): r["sha256"] for r in csv.DictReader(open(P.BUILD / "static_index.csv"))}
    H, S3tok, rows = {}, {}, []
    for r in ds["rows"]:
        k = (r["corpus"], r["id"])
        m = man[k]
        js = U.load_static(sidx.get(k, m["sha256"])) or {}
        H[k] = hits(js)
        S3tok[k] = static_atoms(js).get("S3", []) if r["corpus"] != "iotfw" else []
        rows.append({"corpus": r["corpus"], "id": r["id"], "part": r["part"], "family5": m["family5"],
                     "family": m["family"], "nd_group": r.get("nd_group") or m["nd_group"]})
    run.log(f"rows {len(rows)}")
    run.write_csv("hits.csv.gz", ({"corpus": k[0], "id": k[1], "source": s, "alias": al, "family": ALIAS[al]}
                                  for k, v in H.items() for s, al in sorted(set(v))),
                  ["corpus", "id", "source", "alias", "family"])
    run.write_csv("ids.csv", rows, ["corpus", "id", "part", "family5", "family", "nd_group"])
    # shares
    share = {}
    for c in sorted({r["corpus"] for r in rows}):
        rs = [r for r in rows if r["corpus"] == c]
        n = len(rs)
        d = {"n": n, "any": round(sum(bool(H[(c, r["id"])]) for r in rs) / n, 4)}
        for src in ("S3", "S3dec", "S4", "build"):
            d[src] = round(sum(any(s == src for s, _ in H[(c, r["id"])]) for r in rs) / n, 4)
        d["top_alias"] = dict(Counter(al for r in rs for al in {x for _, x in H[(c, r["id"])]}).most_common(8))
        share[c] = d
    # agreement: the most frequent alias family vs the label
    agree = {}
    for c in ("paired", "iotmal", "msrc"):
        rs = [r for r in rows if r["corpus"] == c and r["family5"] and H[(c, r["id"])]]
        ok = 0
        conf = Counter()
        for r in rs:
            fam = Counter(ALIAS[al] for _, al in H[(c, r["id"])]).most_common(1)[0][0]
            ok += fam == r["family5"] or (r["family5"] == "other" and fam not in ("mirai", "gafgyt", "tsunami", "hajime"))
            conf[f"{r['family5']}->{fam}"] += 1
        agree[c] = {"n_labelled_with_hit": len(rs), "agree": round(ok / len(rs), 4) if rs else None,
                    "confusion": dict(conf.most_common(12))}
    # probe: family macro-F1 on alias tokens only
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.multiclass import OneVsRestClassifier
    lab = [r for r in rows if r["corpus"] in ("paired", "iotmal", "msrc") and r["family5"]]
    fc = Counter(r["family5"] for r in lab)
    lab = [r for r in lab if fc[r["family5"]] >= 10]
    fams = sorted({r["family5"] for r in lab})
    y = np.array([fams.index(r["family5"]) for r in lab])
    g = np.array([r["nd_group"] or r["id"] for r in lab])
    feats = {"alias": hashed([[f"{s}:{al}" for s, al in H[(r["corpus"], r["id"])]] + [f"fam:{ALIAS[al]}" for _, al in H[(r["corpus"], r["id"])]]
                              for r in lab]),
             "S3_all": hashed([S3tok[(r["corpus"], r["id"])] for r in lab])}
    probe = {"n": len(lab), "families": dict(Counter(r["family5"] for r in lab))}
    preds = {}
    for name, X in feats.items():
        f1s = []
        for s in range(a.seeds):
            pred = np.zeros(len(y), int)
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, g):
                m = OneVsRestClassifier(LogisticRegression(C=1.0, solver="liblinear", max_iter=1000)).fit(X[tr], y[tr])
                pred[te] = m.predict(X[te])
            preds[f"{name}|{s}"] = pred
            f1s.append(f1_score(y, pred, average="macro"))
        probe[name] = {"macro_f1_mean": round(float(np.mean(f1s)), 4), "sd": round(float(np.std(f1s)), 4)}
        run.log(name, probe[name])
    maj = np.full(len(y), np.bincount(y).argmax())
    probe["majority_macro_f1"] = round(float(f1_score(y, maj, average="macro")), 4)
    np.savez_compressed(run.dir / "preds.npz", y=y, families=np.array(fams), **preds)
    run.write_json("metrics.json", {"share": share, "agreement": agree, "probe": probe, "aliases": ALIAS})
    run.log("done")


if __name__ == "__main__":
    main()
