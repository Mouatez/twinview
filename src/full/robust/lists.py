"""E23 static evasion lists: UPX packed vs unpacked (iotmalx) and OLLVM groups (mollvm, iotobf), by analysed sha256.

    python -I src/full/robust/lists.py [--extra data/full/extra]

The atoms of these units are in data/full/atoms_full already, and xembed.py embeds the extra lists directly
(`xembed.py prep <run> --units data/full/extra/iotmalx_pairs.json` etc.). This script only maps the manifest ids
to the analysed sha256 (build/static_index.csv), which are the xembed unit ids, and groups the units:
  iotmalx_pairs.json  [{packed, unpacked, packed_id, unpacked_id, isa, family5, scan_year}] from the "pairs" map
                      of extra/iotmalx_pairs.json (packed id -> unpacked id); a pair is kept when both halves have
                      an analysed sha256. Note: bridge.py --pair-unpacked gives both halves the same SB atoms, so
                      the packing test compares S1/S3/S4 only (f0_data.md §4).
  obf_groups.json     {corpus|variant|isa|opt: {"none": [sha], "<pass>": [sha, ...]}} for mollvm and iotobf
                      (variant = source program, obf_pass = ollvm:<pass> / xollvm:<pass>); "reference" pairs
                      [{group, pass, ref, obf}] where the group has a "none" member (mollvm: ollvm:none, iotobf:
                      xollvm:none).
Output (new dir): WORK/runs/<YYYY-MM-DD-HHMM>-robust-lists/ with the two files, config.json, counts.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402
from full.robust.netvar import git_hash, new_run  # noqa: E402

CORP = ("iotmalx_packed", "iotmalx_unpacked", "mollvm", "iotobf")


def sha_file(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra", default=str(P.WORK / "data/full/extra"))
    a = ap.parse_args()
    ex = Path(a.extra)
    run = new_run("robust", "lists")
    sha = {(r["corpus"], r["id"]): r["sha256"] for r in csv.DictReader(open(P.BUILD / "static_index.csv"))
           if r["corpus"] in CORP and r["status"] in ("ok", "err") and r["sha256"]}
    man = {(r["corpus"], r["id"]): r for r in csv.DictReader(open(P.BUILD / "manifest.csv")) if r["corpus"] in CORP}
    xp = json.load(open(ex / "iotmalx_pairs.json"))
    pairs, miss = [], 0
    for pk, uk in sorted(xp["pairs"].items()):
        s1, s2 = sha.get(("iotmalx_packed", pk)), sha.get(("iotmalx_unpacked", uk))
        if not (s1 and s2):
            miss += 1
            continue
        r = man[("iotmalx_packed", pk)]
        pairs.append({"packed": s1, "unpacked": s2, "packed_id": pk, "unpacked_id": uk, "isa": r["isa"],
                      "family5": r["family5"], "scan_year": r["scan_year"], "pool": r["pool"]})
    json.dump(pairs, open(run / "iotmalx_pairs.json", "w"))
    groups = defaultdict(lambda: defaultdict(list))
    for c in ("mollvm", "iotobf"):
        ids = json.load(open(ex / f"{c}.json"))["test"][c]
        for i in ids:
            r, s = man.get((c, i)), sha.get((c, i))
            if r is None or not s:
                continue
            g = f"{c}|{r['variant']}|{r['isa']}|{r['opt']}"
            ps = r["obf_pass"].split(":", 1)[-1]
            groups[g][ps].append(s)
    ref = [{"group": g, "pass": ps, "ref": d["none"][0], "obf": s} for g, d in sorted(groups.items()) if d.get("none")
           for ps, ss in sorted(d.items()) if ps != "none" for s in ss]
    json.dump({"groups": groups, "reference": ref}, open(run / "obf_groups.json", "w"))
    counts = {"iotmalx_pairs": len(pairs), "iotmalx_pairs_missing_sha": miss,
              "obf_groups": Counter(g.split("|")[0] for g in groups),
              "obf_groups_with_none": Counter(g.split("|")[0] for g, d in groups.items() if d.get("none")),
              "reference_pairs": Counter(x["group"].split("|")[0] + "|" + x["pass"] for x in ref)}
    json.dump(counts, open(run / "counts.json", "w"), indent=1)
    json.dump({"kind": "robust-lists", "git": git_hash(), "extra": str(ex), "host": os.uname().nodename,
               "inputs_sha256": {f: sha_file(ex / f) for f in ("iotmalx_pairs.json", "mollvm.json", "iotobf.json")},
               "made": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(run / "config.json", "w"), indent=1)
    print(json.dumps(counts))
    print(run)


if __name__ == "__main__":
    main()
