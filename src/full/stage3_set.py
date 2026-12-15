"""Stage 3 unit set (plan Stage 3.1) on S-rand v2 (split_v2.py). Seed 0.

    python -I src/full/stage3_set.py [--split s-rand-v2] [--fw 10000] [--mal 10000]
    python -I src/full/stage3_set.py --split s-camp --fw 14000 --mal 14000 --fw-eval 3000 --mal-eval 3000 \
        --mal-fill --out data/full/set_scamp.json         # full phase (F0)

Per part of the split:
  paired   all binaries of the part (train, val, test)
  iotfw    train: a sample of --fw (10 000) from the S-rand v2 train iotfw, balanced by ISA, then by fw_source inside
           an ISA, then round robin over image groups; val and test: the same rule with --fw x 15/70 (2 143) each
  iotmal   seen pool, scan year 2019 or 2020: all non-mirai, mirai up to --mal (10 000) in train and --mal x 15/70 in
           val and test (round robin over nd_group, so a big TLSH group does not fill the quota)
  msrc     all members of the part
--fw-eval / --mal-eval: explicit val and test quotas (default: --fw / --mal x 15/70, the old rule).
--mal-fill: when the 2019-2020 rows of a part cannot fill its iotmal quota, fill it from the other seen-pool rows
  of the same part (non-mirai first, then mirai; round robin over nd_group). The counts JSON logs the shortfall
  and the fill per part. Off by default (old behaviour).
--fw-from <set json>: take the iotfw ids and parts from that unit set (F3: the S-rand v2 parts of
  data/full/set_srand.json, so the P0-based splits get the split-v2 iotfw groups) instead of the sample of the split
  parts. In train and val, an iotfw id stays only if its ISA is in the split's own iotfw ISAs of that part (LOAO drops
  the left-out ISA there); test keeps all. The counts JSON logs the dropped ids per part.
--out: output path (default data/study/stage3_set.json; the counts go next to it as <stem>_counts.json).
Split keys other than the corpora (e.g. paired_run of S-runsplit) are copied as they are.
Output: data/study/stage3_set.json ({train|val|test: {corpus: [ids]}}, counts, params; the layout that
atoms.load_dsmall() reads) and stage3_set_counts.json (corpus x part x ISA / fw_source / family; test family = counts).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full import paths as P  # noqa: E402
from full import splits as S  # noqa: E402

STUDY = P.WORK / "data/study"


def rr(groups: dict, n: int, rng) -> list:
    """Round robin over groups (shuffled), n items."""
    gs = sorted(groups)
    rng.shuffle(gs)
    for g in gs:
        rng.shuffle(groups[g])
    out = []
    while len(out) < n and any(groups[g] for g in gs):
        for g in gs:
            if groups[g] and len(out) < n:
                out.append(groups[g].pop())
    return out


def fw_sample(rows, n, rng):
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in sorted(rows, key=lambda r: r["id"]):
        by[r["isa"]][r["fw_source"]][r["image_group"]].append(r)
    qi = S.balanced({i: sum(len(v) for s in by[i].values() for v in s.values()) for i in by}, n)
    out = []
    for i in sorted(by):
        qs = S.balanced({s: sum(len(v) for v in by[i][s].values()) for s in by[i]}, qi[i])
        for s in sorted(by[i]):
            out += rr(by[i][s], qs[s], rng)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="s-rand-v2")
    ap.add_argument("--fw", type=int, default=10000)
    ap.add_argument("--mal", type=int, default=10000)
    ap.add_argument("--fw-eval", type=int, default=None, help="iotfw val and test quota (default --fw x 15/70)")
    ap.add_argument("--mal-eval", type=int, default=None, help="iotmal val and test quota (default --mal x 15/70)")
    ap.add_argument("--mal-fill", action="store_true", help="fill a short iotmal part from other seen scan years")
    ap.add_argument("--fw-from", default=None, help="unit set JSON whose iotfw parts replace the iotfw sample")
    ap.add_argument("--out", default=str(STUDY / "stage3_set.json"))
    a = ap.parse_args()
    fw_from = json.load(open(a.fw_from)) if a.fw_from else None
    rng = random.Random(S.SEED)
    rows = S.load()
    rbk = {(r["corpus"], r["id"]): r for r in rows}
    rbk_corpora = {c for c, _ in rbk}
    spath = P.SPLITS / f"{a.split}.json"
    sp = json.load(open(spath))
    out = {"split": a.split, "split_sha256": hashlib.sha256(spath.read_bytes()).hexdigest(), "params": vars(a),
           "seed": S.SEED}
    if a.fw_from:
        out["fw_from_sha256"] = hashlib.sha256(Path(a.fw_from).read_bytes()).hexdigest()
    cnt = {}
    quota = {}

    def is_mirai(r):
        return (r["family5"] or r["family"]) == "mirai"
    for p in S.PARTS:
        scale = 1.0 if p == "train" else S.FRAC[p] / S.FRAC["train"]
        qfw = a.fw if p == "train" else (a.fw_eval if a.fw_eval is not None else round(a.fw * scale))
        qmal = a.mal if p == "train" else (a.mal_eval if a.mal_eval is not None else round(a.mal * scale))
        ids = sp[p]
        sel = {"paired": list(ids.get("paired", [])), "msrc": list(ids.get("msrc", []))}
        fw = [rbk[("iotfw", i)] for i in ids.get("iotfw", [])]
        sel["iotfw"] = [r["id"] for r in fw_sample(fw, qfw, rng)]
        fw_drop = None
        if fw_from is not None:
            isas = {r["isa"] for r in fw}
            src = list(fw_from[p].get("iotfw", []))
            keep = src if p == "test" else [i for i in src if rbk[("iotfw", i)]["isa"] in isas]
            fw_drop = {"from": len(src), "kept": len(keep),
                       "dropped_isa": dict(Counter(rbk[("iotfw", i)]["isa"] for i in set(src) - set(keep)))}
            sel["iotfw"] = keep
        seen = [rbk[("iotmal", i)] for i in ids.get("iotmal", []) if rbk[("iotmal", i)]["pool"] == "seen"]
        mal = [r for r in seen if r["scan_year"] in ("2019", "2020")]
        nonm = [r["id"] for r in mal if not is_mirai(r)]
        mg = defaultdict(list)
        for r in mal:
            if is_mirai(r):
                mg[r["nd_group"]].append(r["id"])
        sel["iotmal"] = sorted(nonm) + rr(mg, max(0, qmal - len(nonm)), rng)
        short = max(0, qmal - len(sel["iotmal"]))
        fill = []
        if a.mal_fill and short:
            other = [r for r in seen if r["scan_year"] not in ("2019", "2020")]
            for want_m in (False, True):
                g = defaultdict(list)
                for r in other:
                    if is_mirai(r) == want_m:
                        g[r["nd_group"]].append(r["id"])
                fill += rr(g, short - len(fill), rng)
            sel["iotmal"] += fill
        quota[p] = {"iotfw": {"quota": qfw, "pool": len(fw), "got": len(sel["iotfw"]), "fw_from": fw_drop},
                    "iotmal": {"quota": qmal, "pool_seen": len(seen), "pool_2019_2020": len(mal),
                               "got_2019_2020": len(sel["iotmal"]) - len(fill), "shortfall_2019_2020": short,
                               "fill_other_years": len(fill),
                               "fill_years": dict(Counter(rbk[("iotmal", i)]["scan_year"] for i in fill)),
                               "got": len(sel["iotmal"])}}
        for c, v in ids.items():  # non-corpus keys of the split (paired_run of S-runsplit)
            if c not in sel and c not in ("iotfw", "iotmal") and c not in rbk_corpora:
                sel[c] = list(v)
        out[p] = {c: sorted(v) for c, v in sel.items()}
        for c, v in sel.items():
            if c not in rbk_corpora:
                continue
            for i in v:
                r = rbk[(c, i)]
                for k, val in (("isa", r["isa"]), ("fw_source", r["fw_source"]),
                               ("family", r["family5"] or r["family"] or "none")):
                    if k == "fw_source" and c != "iotfw":
                        continue
                    if k == "family" and c == "iotfw":
                        continue
                    cnt.setdefault(f"{c}|{p}|{k}", Counter())[val] += 1
    out["counts"] = {p: {c: len(v) for c, v in out[p].items()} for p in S.PARTS}
    dst = Path(a.out)
    if dst.exists() and dst.resolve() != (STUDY / "stage3_set.json").resolve():
        raise SystemExit(f"{dst} exists; give a new --out")
    dst.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dst, "w"), indent=0)
    rep = {"counts": out["counts"], "quota": quota, "by": {k: dict(v) for k, v in sorted(cnt.items())}}
    json.dump(rep, open(dst.with_name(dst.stem + "_counts.json"), "w"), indent=1)
    print(json.dumps(out["counts"]))
    print(json.dumps(quota))


if __name__ == "__main__":
    main()
