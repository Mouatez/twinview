"""F0 (full phase): extra inference unit lists and the union unit list for bridge.py / atoms.py.

    python -I src/full/f0_extra.py extra                       # -> data/full/extra/<name>.json (+ counts.json)
    python -I src/full/f0_extra.py union data/full/set_*.json data/full/extra/*.json   # -> data/full/units_all.json

Extra lists (inference only, part "test"; the layout that atoms.load_dsmall() reads):
  iotfw_pool        all iotfw exec-pool ELF (fw_pool = 1) in the paired ISAs (arm, mips, mipsel, x86, ppc, x86_64)
  iotmal_unseen     iotmal pool "unseen" (E29 gallery; in no split)
  iotmal_seen_2122  iotmal pool "seen", scan year 2021 or 2022 (S-time test years)
  mollvm            all mollvm
  iotobf            all iotobf
  iotmalx_pairs     iotmalx_packed and iotmalx_unpacked rows whose pair is in the other corpus; "pairs" maps
                    packed id -> unpacked id
Union: every (corpus, id) of the given files under part "train" (the part is not used by the atom cache).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full import paths as P  # noqa: E402
from full import splits as S  # noqa: E402

FULL = P.WORK / "data/full"
EXTRA = FULL / "extra"


def write_new(path: Path, obj) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists; not overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(path, "w"), indent=0)


def cmd_extra(_a):
    rows = S.load()
    by = {"iotfw_pool": [r for r in rows if r["corpus"] == "iotfw" and r["fw_pool"] == "1" and r["isa"] in S.ISA6],
          "iotmal_unseen": [r for r in rows if r["corpus"] == "iotmal" and r["pool"] == "unseen"],
          "iotmal_seen_2122": [r for r in rows if r["corpus"] == "iotmal" and r["pool"] == "seen"
                               and r["scan_year"] in ("2021", "2022")],
          "mollvm": [r for r in rows if r["corpus"] == "mollvm"],
          "iotobf": [r for r in rows if r["corpus"] == "iotobf"]}
    pk = {r["id"]: r for r in rows if r["corpus"] == "iotmalx_packed"}
    up = {r["id"]: r for r in rows if r["corpus"] == "iotmalx_unpacked"}
    pairs = {i: r["pair"] for i, r in sorted(pk.items()) if r["pair"] in up and up[r["pair"]]["pair"] == i}
    by["iotmalx_pairs"] = [pk[i] for i in pairs] + [up[j] for j in pairs.values()]
    counts = {}
    for name, rs in by.items():
        d = {"name": name, "test": {}}
        for r in rs:
            d["test"].setdefault(r["corpus"], []).append(r["id"])
        d["test"] = {c: sorted(v) for c, v in d["test"].items()}
        if name == "iotmalx_pairs":
            d["pairs"] = pairs
        d["counts"] = {c: len(v) for c, v in d["test"].items()}
        write_new(EXTRA / f"{name}.json", d)
        counts[name] = {"n": d["counts"], "isa": dict(Counter(r["isa"] for r in rs).most_common()),
                        "family5": dict(Counter(r["family5"] or "none" for r in rs).most_common())}
        print(name, json.dumps(d["counts"]), flush=True)
    write_new(EXTRA / "counts.json", counts)


def cmd_union(a):
    want = {}
    src = {}
    for f in a.files:
        d = json.load(open(f))
        n = 0
        for part in S.PARTS:
            for c, ids in (d.get(part) or {}).items():
                if c in ("paired_run",) or not isinstance(ids, list):
                    continue
                for i in ids:
                    want.setdefault(c, set()).add(i)
                    n += 1
        src[str(f)] = n
    out = {"name": "units_all", "sources": src, "train": {c: sorted(v) for c, v in sorted(want.items())}}
    out["counts"] = {c: len(v) for c, v in out["train"].items()}
    write_new(Path(a.out), out)
    print(json.dumps(out["counts"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extra")
    p = sub.add_parser("union")
    p.add_argument("files", nargs="+")
    p.add_argument("--out", default=str(FULL / "units_all.json"))
    a = ap.parse_args()
    {"extra": cmd_extra, "union": cmd_union}[a.cmd](a)


if __name__ == "__main__":
    main()
