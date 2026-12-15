"""Mirai (or any family) error analysis of xeval test predictions against the label-noise sources (CPU).

    python -I src/full/xerr.py --labelnoise <labelnoise run with --parts train,val,test> [--family mirai] \
        [--tasks F-ss@fam3,F-sp@fam3,F-ps@fam3] [--models lr,k5] <run dir> [<run dir> ...]

Per run, task and model: the test units with AVClass label = family (paired binaries; runs map to their binary),
the misses (prediction != family), and how many of the misses and of all family units have a contradicted
label (at least one of alias / vt / knn disagrees with AVClass) or a strongly contradicted label (two sources
agree on another family, or the only available source disagrees). Clean = no source disagrees. Also the
predicted classes of the misses. Output: JSON on stdout and <run>/<xeval>/xerr-<family>.json.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full.xagg import newest_xeval  # noqa: E402


def noise_table(path: Path) -> dict:
    out = {}
    with gzip.open(path / "per_binary.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            others = [r[s] for s in ("alias", "vt", "knn") if r[s]]
            dis = [x for x in others if x != r["avclass"]]
            strong = (Counter(dis).most_common(1)[0][1] >= 2 if dis else False) or (len(others) == 1 and len(dis) == 1)
            out[r["id"]] = {"contradicted": bool(dis), "strong": bool(strong), "part": r["part"],
                            "sources": {s: r[s] for s in ("alias", "vt", "knn") if r[s]}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labelnoise", required=True)
    ap.add_argument("--family", default="mirai")
    ap.add_argument("--tasks", default="F-ss@fam3,F-ss-paired@fam3,F-sp@fam3,F-ps@fam3")
    ap.add_argument("--models", default="lr,lgbm,k5")
    ap.add_argument("--xeval", default=None)
    a = ap.parse_args()
    nt = noise_table(Path(a.labelnoise))
    res = {}
    for run in map(Path, a.runs):
        xe = newest_xeval(run, a.xeval)
        units = {}
        for ln in open(run / "units.jsonl"):
            u = json.loads(ln)
            units[u["unit"]] = u
        want = {(t, m) for t in a.tasks.split(",") for m in a.models.split(",")}
        rows = {}
        with gzip.open(xe / "preds.jsonl.gz", "rt") as fh:
            for ln in fh:
                r = json.loads(ln)
                if r["part"] == "test" and (r["task"], r["model"]) in want:
                    rows.setdefault((r["task"], r["model"]), []).append(r)
        out = {}
        for (task, model), rs in sorted(rows.items()):
            fam = [r for r in rs if r["y"] == a.family]
            md5 = lambda r: units[r["unit"]].get("md5") or units[r["unit"]].get("id")  # noqa: E731
            fam = [r for r in fam if units[r["unit"]].get("corpus", "paired") == "paired"]
            miss = [r for r in fam if r.get("pred") != a.family]
            info = lambda rr, k: sum(nt.get(md5(r), {}).get(k, False) for r in rr)  # noqa: E731
            known = lambda rr: sum(md5(r) in nt for r in rr)  # noqa: E731
            out[f"{task}|{model}"] = {
                "n_family_paired": len(fam), "n_with_noise_info": known(fam),
                "contradicted_all": info(fam, "contradicted"), "strong_all": info(fam, "strong"),
                "misses": len(miss), "misses_contradicted": info(miss, "contradicted"),
                "misses_strong": info(miss, "strong"),
                "misses_clean": sum(md5(r) in nt and not nt[md5(r)]["contradicted"] for r in miss),
                "miss_pred": dict(Counter(r.get("pred") for r in miss)),
                "miss_sources": dict(Counter(json.dumps(nt.get(md5(r), {}).get("sources", {}), sort_keys=True)
                                             for r in miss if nt.get(md5(r), {}).get("contradicted")).most_common(6))}
        json.dump(out, open(xe / f"xerr-{a.family}.json", "w"), indent=1)
        res[str(run)] = out
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
