"""Label-noise ceiling of the paired family labels (Stage 3 prep). Only S-rand v2 train + val binaries are read
(the test labels stay closed).

    python -I src/full/study/labelnoise.py [--split s-rand-v2]

Reference: AVClass2 family (manifest family5: gafgyt, mirai, tsunami, hajime, other). Other label sources, mapped
to family5 (labelleak.ALIAS; a name outside the four families = other):
  alias  family names and aliases in the static features (labelleak.hits: S3, decoded S3, S4, build paths);
         majority alias family of the binary
  vt     VirusTotal popular threat classification: suggested label `<cat>.<fam>/<fam2>` (first family token
         that maps to a known family, else the first token) and the threat family field
  knn    leave-one-out majority family of the other labelled members of the TLSH near-duplicate group (nd_group;
         paired + iotmal seen, train + val parts)
Per source: coverage, agreement with AVClass, the top confusions. Per binary: contradicted = at least one source
disagrees; strongly contradicted = at least two sources agree on one other family (or the only source that has a
value disagrees, for the 'all available' variant). 1 - strongly contradicted share is a rough ceiling of the
reachable family accuracy (if the majority of the other sources is right).
Outputs: run dir runs/<date>-study-labelnoise/{metrics.json, per_binary.csv.gz, config.json, log.txt}.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402
from full.study import leakutil as U  # noqa: E402
from full.study.labelleak import ALIAS, hits  # noqa: E402

FAM4 = {"gafgyt", "mirai", "tsunami", "hajime"}
EXTRA = {"bashlite": "gafgyt", "qbot": "gafgyt", "kaiten": "tsunami", "mirai": "mirai"}


def f5(name: str) -> str | None:
    if not name:
        return None
    n = name.lower()
    n = ALIAS.get(n, EXTRA.get(n, n))
    return n if n in FAM4 else "other"


def vt_family(label: str, fam: str) -> str | None:
    toks = []
    if label:
        tail = label.split(".", 1)[-1]
        toks += [t for t in tail.replace("/", " ").split() if t]
    if fam:
        toks.append(fam)
    for t in toks:
        t = t.lower()
        if t in ALIAS or t in EXTRA or t in FAM4:
            return f5(t)
    generic = {"ddos", "generica", "generic", "agent", "potentialrisk", "linux", "elf", "trojan", "backdoor"}
    toks = [t for t in toks if t.lower() not in generic]
    return "other" if toks else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="s-rand-v2")
    ap.add_argument("--parts", default="train,val", help="split parts to read (test only after the test pass)")
    a = ap.parse_args()
    run = U.Run("labelnoise", vars(a))
    sp = json.load(open(P.SPLITS / f"{a.split}.json"))
    keep = {(c, i) for p in a.parts.split(",") for c in ("paired", "iotmal") for i in sp[p].get(c, [])}
    rows = {(r["corpus"], r["id"]): r for r in U.manifest() if (r["corpus"], r["id"]) in keep}
    lab = {k: r["family5"] for k, r in rows.items() if r["family5"]}
    grp = defaultdict(list)
    for k, r in rows.items():
        if k in lab and (k[0] == "paired" or r["pool"] == "seen"):
            grp[r["nd_group"]].append(k)
    part_of = {i: p for p in a.parts.split(",") for i in sp[p].get("paired", [])}
    out = []
    for k, r in sorted(rows.items()):
        if k[0] != "paired" or k not in lab:
            continue
        js = U.load_static(r["sha256"]) or {}
        al = Counter(f5(ALIAS[h.lower()]) for _, h in hits(js) if h.lower() in ALIAS)
        al_f = max(sorted(al), key=lambda x: al[x]) if al else None
        vt = vt_family(r["vt_threat_label"], r["vt_threat_family"])
        nb = Counter(lab[x] for x in grp.get(r["nd_group"], []) if x != k)
        kn = max(sorted(nb), key=lambda x: nb[x]) if nb else None
        out.append({"id": k[1], "part": part_of.get(k[1], "?"),
                    "isa": r["isa"], "avclass": lab[k], "alias": al_f, "vt": vt, "knn": kn,
                    "knn_n": sum(nb.values())})
    met = {"n_labelled_paired": len(out), "classes": dict(Counter(o["avclass"] for o in out))}
    for s in ("alias", "vt", "knn"):
        cov = [o for o in out if o[s]]
        agree = sum(o[s] == o["avclass"] for o in cov)
        conf = Counter(f"{o['avclass']}->{o[s]}" for o in cov if o[s] != o["avclass"])
        met[s] = {"coverage": len(cov), "coverage_share": round(len(cov) / max(1, len(out)), 3),
                  "agree": agree, "agree_share": round(agree / max(1, len(cov)), 3), "top_confusions": conf.most_common(8)}
    any_dis = strong = only_dis = 0
    for o in out:
        others = [o[s] for s in ("alias", "vt", "knn") if o[s]]
        dis = [x for x in others if x != o["avclass"]]
        any_dis += bool(dis)
        c = Counter(dis)
        st = any(v >= 2 for v in c.values()) or (len(others) >= 1 and len(dis) == len(others) and
                                                   len(set(dis)) == 1)
        strong += any(v >= 2 for v in c.values())
        only_dis += st
        o["strong"] = int(any(v >= 2 for v in c.values()))
    n = max(1, len(out))
    met["contradicted_any"] = {"n": any_dis, "share": round(any_dis / n, 3)}
    met["contradicted_two_sources"] = {"n": strong, "share": round(strong / n, 3)}
    met["contradicted_all_available"] = {"n": only_dis, "share": round(only_dis / n, 3)}
    met["ceiling_accuracy_estimate"] = {"two_sources": round(1 - strong / n, 3),
                                        "all_available": round(1 - only_dis / n, 3)}
    per_cls = {}
    for c in sorted(met["classes"]):
        oc = [o for o in out if o["avclass"] == c]
        per_cls[c] = {"n": len(oc), "contradicted_two_sources": sum(o["strong"] for o in oc),
                      "contradicted_any": sum(any(o[s] and o[s] != c for s in ("alias", "vt", "knn")) for o in oc)}
    met["per_class"] = per_cls
    run.write_csv("per_binary.csv.gz", out)
    run.write_json("metrics.json", met)
    run.log(json.dumps({k: v for k, v in met.items() if k != "per_class"}))
    run.log("done")


if __name__ == "__main__":
    main()
