"""P0 splits (plan §5f). Reads data/build/manifest.csv (+ runs.csv); writes data/build/splits/<name>.json
({train, val, test} -> corpus -> sorted id list, plus counts and dropped ids) and splits/SHA256SUMS.

    python -I src/full/splits.py            # all splits
    python -I src/full/splits.py --only s-rand,lofo-mirai

Ids: paired and pcaponly = md5, all other corpora = sha256 (manifest `id`). Seed 0 for all random steps.

Group rule: a near-duplicate group (`nd_group`: TLSH <= 30 union-find over paired + iotmal and the iotmal
clusters; msrc source variant; iotfw image group) is never in two parts. When a split moves rows to test
(by date, family, ISA, VT status or holdout), every train/val member of a group that has a test member is
dropped ("test wins") and listed under `dropped`. Giant groups (>= GIANT = 1000 iotmal members: TLSH
single-linkage chains of mirai builds) are always train: their test members are dropped instead.
LOFO moves each group with a labelled majority of the left-out family to test; family rows in other groups are dropped.

S-rand (base of all others): paired + iotmal seen 70/15/15 by nd_group, strata (family, activity, ISA) for
paired groups, (family, ISA, scan year) for iotmal-only groups; deficit-greedy assignment with balance at
every strata level. pcaponly: train only (no binary). msrc by source variant, strata family; the novel
families pnscan and redmenshen go to test in every split. iotfw by image group, strata ISA; then the
capped benign selection (select_fw): train 20 000, val and test 4 286 each (= 20 000 x 15/70), ISA-balanced,
at most FW_PER_GROUP ELF per image group. iotmal unseen pool (E29 gallery): in no split.
mollvm, iotobf, iotmalx_*: test only, S-rand only (fingerprinting and packing tests).
s-time-relaxed, s-unk-relaxed: the same splits without the near-dup group rule (strict ones lose most of
their train side to TLSH chains); H0 does not check groups on them.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full import paths as P  # noqa: E402

SEED = 0
PARTS = ("train", "val", "test")
FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}
FW_CAP = {"train": 20000, "val": 4286, "test": 4286}
FW_PER_GROUP = 100
NOVEL = {"pnscan", "redmenshen"}
ISA6 = ["arm", "mips", "mipsel", "x86", "ppc", "x86_64"]
UNSEEN_ISA = {"m68k", "sh4"}
LOFO = ["tsunami", "hajime", "mirai"]
TIME_CUT = "2017-12-01"
OWRT_TEST_FROM = (23, 5)  # OpenWrt series 23.05, 24.10, 25.12 = benign time test
VENDOR_MIN_IMAGES = 100
GIANT = 1000  # near-dup groups with >= GIANT iotmal members stay in train (see resolve)
EVAL_ONLY = ("mollvm", "iotobf", "iotmalx_packed", "iotmalx_unpacked")


def load():
    rows = list(csv.DictReader(open(P.BUILD / "manifest.csv")))
    for r in rows:
        r["key"] = (r["corpus"], r["id"])
    return rows


# ---------------------------------------------------------------- assignment helpers
def assign(groups: dict, stratum, frac: dict, rng: random.Random, size=len) -> dict:
    """Group -> part. Giant groups (>= GIANT members in the manifest) -> train. The other groups in stratum
    order, big groups first; each goes to the part with the largest summed deficit over all prefix levels
    of its stratum tuple (global, key[:1], ..., full key)."""
    cnt = defaultdict(lambda: dict.fromkeys(frac, 0))
    tot = Counter()
    by_s = defaultdict(list)
    out = {}
    for g in sorted(groups):
        if is_giant(g):  # forced to train, but counted, so the other groups fill val and test
            out[g] = "train"
            s = stratum(g)
            for lv in [s[:i] for i in range(len(s) + 1)]:
                tot[lv] += size(groups[g])
                cnt[lv]["train"] += size(groups[g])
        else:
            by_s[stratum(g)].append(g)
    for s in sorted(by_s):
        gs = by_s[s]
        rng.shuffle(gs)
        gs.sort(key=lambda g: -size(groups[g]))
        levels = [s[:i] for i in range(len(s) + 1)]
        for g in gs:
            n = size(groups[g])
            for lv in levels:
                tot[lv] += n
            p = max(frac, key=lambda p: sum(frac[p] * tot[lv] - cnt[lv][p] for lv in levels))
            for lv in levels:
                cnt[lv][p] += n
            out[g] = p
    return out


GSIZE: Counter = Counter()


def is_giant(g) -> bool:
    return GSIZE.get(g, 0) >= GIANT


def majority(vals) -> tuple:
    c = Counter(vals)
    return max(sorted(c), key=lambda k: c[k])


def resolve(parts: dict, rows_by_key: dict) -> dict:
    """Test wins: drop train/val members of any group that has a test member. Exception: in a giant group
    (TLSH single-linkage chains of thousands of mirai builds) train wins and the test members are dropped.
    A group in train and val loses its val members. Returns {key: dropped_reason}."""
    gparts = defaultdict(set)
    for k, p in parts.items():
        gparts[rows_by_key[k]["nd_group"] or f"{k[0]}:{k[1]}"].add(p)
    dropped = {}
    for k, p in list(parts.items()):
        g = rows_by_key[k]["nd_group"] or f"{k[0]}:{k[1]}"
        ps = gparts[g]
        if len(ps) > 1 and is_giant(g):
            if p != "train":
                dropped[k] = "giant_group_in_train"
                del parts[k]
        elif len(ps) > 1 and p != "test" and "test" in ps:
            dropped[k] = "group_in_test"
            del parts[k]
        elif ps == {"train", "val"} and p == "val":
            dropped[k] = "group_in_train"
            del parts[k]
    return dropped


def balanced(avail: dict, total: int) -> dict:
    """Equal shares capped by availability; the rest goes to groups that still have items."""
    q = dict.fromkeys(avail, 0)
    left = total
    while left > 0:
        open_ = [k for k in sorted(avail) if q[k] < avail[k]]
        if not open_:
            break
        share = max(1, left // len(open_))
        for k in open_:
            add = min(share, avail[k] - q[k], left)
            q[k] += add
            left -= add
            if left == 0:
                break
    return q


def select_fw(rows: list[dict], cap: int, rng: random.Random, per_group: int = FW_PER_GROUP) -> list[dict]:
    """ISA-balanced capped benign selection; at most per_group ELF per (image group, ISA); round-robin over groups."""
    by = defaultdict(lambda: defaultdict(list))
    for r in sorted(rows, key=lambda r: r["id"]):
        by[r["isa"]][r["image_group"]].append(r)
    for isa in by:
        for g in by[isa]:
            rng.shuffle(by[isa][g])
            by[isa][g] = by[isa][g][:per_group]
    q = balanced({isa: sum(map(len, gs.values())) for isa, gs in by.items()}, cap)
    out = []
    for isa in sorted(by):
        gs = sorted(by[isa])
        rng.shuffle(gs)
        taken = 0
        while taken < q[isa]:
            for g in gs:
                if by[isa][g] and taken < q[isa]:
                    out.append(by[isa][g].pop())
                    taken += 1
    return out


# ---------------------------------------------------------------- S-rand
def base_parts(rows, rng) -> dict:
    parts = {}
    by_c = defaultdict(list)
    for r in rows:
        by_c[r["corpus"]].append(r)
    # paired + iotmal seen, joint near-dup groups
    groups = defaultdict(list)
    for r in by_c["paired"] + [r for r in by_c["iotmal"] if r["pool"] == "seen"]:
        groups[r["nd_group"]].append(r)
    with_p = {g: v for g, v in groups.items() if any(r["corpus"] == "paired" for r in v)}
    only_m = {g: v for g, v in groups.items() if g not in with_p}

    def s_paired(g):
        return majority((r["family5"] or "none", r["activity"] or "?", r["isa"]) for r in with_p[g] if r["corpus"] == "paired")

    def s_mal(g):
        return majority((r["family5"] or "none", r["isa"], r["scan_year"]) for r in only_m[g])

    ga = assign(with_p, s_paired, FRAC, rng, size=lambda v: sum(r["corpus"] == "paired" for r in v))
    ga.update(assign(only_m, s_mal, FRAC, rng))
    for g, v in groups.items():
        for r in v:
            parts[r["key"]] = ga[g]
    for r in by_c["pcaponly"]:
        parts[r["key"]] = "train"
    # msrc by source variant; novel families -> test
    mg = defaultdict(list)
    for r in by_c["msrc"]:
        mg[r["nd_group"]].append(r)
    nov = {g for g, v in mg.items() if any(r["family"] in NOVEL for r in v)}
    ma = assign({g: v for g, v in mg.items() if g not in nov}, lambda g: (majority(r["family"] for r in mg[g]),), FRAC, rng)
    for g, v in mg.items():
        for r in v:
            parts[r["key"]] = "test" if g in nov else ma[g]
    # iotfw by image group (size = capped contribution), then the capped selection per part
    fg = defaultdict(list)
    for r in by_c["iotfw"]:
        fg[r["image_group"]].append(r)
    fa = assign(fg, lambda g: (majority(r["isa"] for r in fg[g]),), FRAC, rng,
                size=lambda v: min(len(v), FW_PER_GROUP))
    for part in PARTS:
        pool = [r for g, v in fg.items() if fa[g] == part for r in v]
        for r in select_fw(pool, FW_CAP[part], rng):
            parts[r["key"]] = part
    # image-group part of every pool ELF before the cap: the benign holdouts take train/val from it
    FWPART.update({r["key"]: fa[g] for g, v in fg.items() for r in v})
    return parts


# ---------------------------------------------------------------- builders
def no_eval_only(parts):
    return {k: p for k, p in parts.items() if k[0] not in EVAL_ONLY}


def s_rand(rows, base, rbk, rng):
    parts = dict(base)
    for r in rows:
        if r["corpus"] in EVAL_ONLY:
            parts[r["key"]] = "test"
    return parts, resolve(parts, rbk), {}


def s_time(rows, base, rbk, rng, relaxed=False, cut=TIME_CUT):
    """cut: first day of the test period (E30 drift windows give other cuts; default TIME_CUT)."""
    parts = no_eval_only(base)
    free = []
    for r in rows:
        k = r["key"]
        if r["corpus"] == "paired":
            parts.pop(k, None)
            if r["vt_known"] != "1":
                continue
            if r["first_submission_date"] >= cut:
                parts[k] = "test"
            else:
                free.append(r)
        elif r["corpus"] == "iotmal" and r["pool"] == "seen":
            parts.pop(k, None)
            if r["scan_year"] in ("2021", "2022"):
                parts[k] = "test"
            else:
                free.append(r)
    test_groups = {rbk[k]["nd_group"] for k, p in parts.items() if p == "test" and k[0] in ("paired", "iotmal")}
    dropped = {r["key"]: "group_in_test" for r in free
               if not relaxed and r["nd_group"] in test_groups and not is_giant(r["nd_group"])}
    groups = defaultdict(list)
    for r in free:
        if r["key"] not in dropped:
            groups[r["nd_group"]].append(r)
    ga = assign(groups, lambda g: majority((r["corpus"], r["family5"] or "none", r["isa"]) for r in groups[g]),
                {"train": 0.85, "val": 0.15}, rng)
    for g, v in groups.items():
        for r in v:
            parts[r["key"]] = ga[g]
    if not relaxed:
        dropped.update(resolve(parts, rbk))
    return parts, dropped, {"group_relaxed": relaxed, "cut": cut, "paired": "VT-known only; VT-unknown not in this split",
                            "iotmal": "seen pool: scan year 2019-2020 train/val, 2021-2022 test"}


def s_unk(rows, base, rbk, rng, relaxed=False):
    parts = no_eval_only(base)
    for r in rows:
        if r["corpus"] == "paired" and r["vt_known"] != "1":
            parts[r["key"]] = "test"
    return parts, {} if relaxed else resolve(parts, rbk), {
        "group_relaxed": relaxed, "rule": "VT-unknown paired -> test; VT-known paired keep the S-rand part"}


def relaxed(fn):
    """Variant without the near-dup group rule (the strict split loses most of its train side to
    TLSH chains). H0 checks ids and split rules on it, not groups. Report it next to the strict split."""
    def build(rows, base, rbk, rng):
        return fn(rows, base, rbk, rng, relaxed=True)
    return build


def lofo(fam):
    def build(rows, base, rbk, rng):
        parts = no_eval_only(base)
        fams = defaultdict(Counter)
        for r in rows:
            if r["key"] in parts and r["family5"]:
                fams[r["nd_group"]][r["family5"]] += 1
        drop = {}
        for r in rows:
            k = r["key"]
            if k not in parts:
                continue
            maj = majority(fams[r["nd_group"]].elements()) if fams[r["nd_group"]] else None
            if maj == fam:
                parts[k] = "test"
            elif r["family5"] == fam:
                drop[k] = "family_minority_in_group"
                del parts[k]
        drop.update(resolve(parts, rbk))
        return parts, drop, {"left_out": fam, "novel_test_only": sorted(NOVEL),
                             "rule": "every near-dup group whose labelled majority is the family -> test (all its "
                                     "rows); family rows in groups of another majority family are dropped"}
    return build


def loao(isas: set):
    def build(rows, base, rbk, rng):
        parts = no_eval_only(base)
        drop = {}
        for r in rows:
            k = r["key"]
            if k not in parts or r["isa"] not in isas:
                continue
            if r["corpus"] in ("paired", "iotmal"):  # ISA-pure near-dup groups
                parts[k] = "test"
            elif parts[k] != "test":  # msrc variants and image groups span ISAs: keep S-rand test only
                drop[k] = "isa_out_not_test"
                del parts[k]
        drop.update(resolve(parts, rbk))
        return parts, drop, {"left_out": sorted(isas)}
    return build


def fw_holdout(name, held, touch):
    """held(r): ELF only in held-out images -> test; touch(r): ELF in any held-out image."""
    def build(rows, base, rbk, rng):
        parts = no_eval_only({k: p for k, p in base.items() if k[0] != "iotfw"})
        drop = {}
        test_groups = {r["image_group"] for r in rows if r["corpus"] == "iotfw" and held(r)}
        pool = defaultdict(list)
        for r in rows:
            if r["corpus"] != "iotfw":
                continue
            if held(r):
                parts[r["key"]] = "test"
            elif touch(r):
                drop[r["key"]] = "also_in_heldout_image"
            elif r["image_group"] in test_groups:
                drop[r["key"]] = "group_in_test"
            else:
                pool[FWPART[r["key"]]].append(r)
        for part in ("train", "val"):
            for r in select_fw(pool[part], FW_CAP[part], rng):
                parts[r["key"]] = part
        drop.update(resolve(parts, rbk))
        return parts, drop, {"holdout": name, "benign_test": "all pool ELF only in held-out images (no cap)",
                             "benign_train_val": "S-rand image-group parts train/val of the rest, capped"}
    return build


FWPART: dict = {}


def s_runsplit(rows, base, rbk, rng, runs):
    parts = no_eval_only(base)
    rr = sorted(r["filename"] for r in runs if r["corpus"] == "paired")
    rng.shuffle(rr)
    n = len(rr)
    cut = [int(n * FRAC["train"]), int(n * (FRAC["train"] + FRAC["val"]))]
    run_part = {f: ("train" if i < cut[0] else "val" if i < cut[1] else "test") for i, f in enumerate(rr)}
    for k in [k for k in parts if k[0] == "paired"]:
        del parts[k]
    extra = defaultdict(lambda: defaultdict(set))
    for f, p in run_part.items():
        extra[p]["paired_run"].add(f)
        extra[p]["paired"].add(f.split("_", 1)[0])
    return parts, {}, {"leaky": True, "rule": "pcap runs 70/15/15 at random (not by binary); paired ids follow "
                                              "their runs and can be in several parts"}, extra


def owrt_key(s: str) -> tuple:
    try:
        return tuple(int(x) for x in s.split("."))
    except ValueError:
        return (0,)


def builders(rows):
    b = {"s-rand": s_rand, "s-time": s_time, "s-unk": s_unk,
         "s-time-relaxed": relaxed(s_time), "s-unk-relaxed": relaxed(s_unk)}
    for f in LOFO:
        b[f"lofo-{f}"] = lofo(f)
    for i in ISA6:
        b[f"loao-{i}"] = loao({i})
    b["loao-m68k-sh4"] = loao(UNSEEN_ISA)
    fw = [r for r in rows if r["corpus"] == "iotfw"]
    for src in sorted({s for r in fw for s in r["fw_sources"].split(";") if s}):
        b[f"fw-src-{src}"] = fw_holdout(f"source {src}", lambda r, s=src: r["fw_sources"] == s,
                                        lambda r, s=src: s in r["fw_sources"].split(";"))
    db = P.ro(P.raw("iotfw.meta.db"))
    vend = [v for v, n in db.execute("""SELECT vendor, COUNT(*) FROM images WHERE n_release_elf > 0 AND source != 'openwrt'
                                        GROUP BY vendor HAVING COUNT(*) >= ? ORDER BY vendor""", (VENDOR_MIN_IMAGES,))]
    for v in vend:
        b[f"fw-vendor-{v}"] = fw_holdout(f"vendor {v}", lambda r, v=v: r["fw_vendors"] == v,
                                         lambda r, v=v: v in r["fw_vendors"].split(";"))

    def new_owrt(r):
        ss = [s for s in r["owrt_series"].split(";") if s]
        return r["fw_sources"] == "openwrt" and ss and all(owrt_key(s) >= OWRT_TEST_FROM for s in ss)

    def any_new_owrt(r):
        return any(owrt_key(s) >= OWRT_TEST_FROM for s in r["owrt_series"].split(";") if s)
    b["fw-owrt-time"] = fw_holdout("OpenWrt series >= %d.%02d" % OWRT_TEST_FROM, new_owrt, any_new_owrt)
    b["s-runsplit"] = s_runsplit
    return b


def write(name, parts, dropped, info, extra, rows_by_key):
    out = {"name": name, "seed": SEED, "info": info, "params": {"frac": FRAC, "fw_cap": FW_CAP,
           "fw_per_group": FW_PER_GROUP}}
    for p in PARTS:
        d = defaultdict(list)
        for (c, i), q in parts.items():
            if q == p:
                d[c].append(i)
        for c, ids in (extra or {}).get(p, {}).items():
            d[c] = list(ids)
        out[p] = {c: sorted(v) for c, v in sorted(d.items())}
    out["counts"] = {p: {c: len(v) for c, v in out[p].items()} for p in PARTS}
    dd = defaultdict(list)
    for (c, i), why in sorted(dropped.items()):
        dd[c].append([i, why])
    out["dropped"] = dict(dd)
    out["dropped_counts"] = {c: dict(Counter(w for _, w in v)) for c, v in dd.items()}
    P.SPLITS.mkdir(parents=True, exist_ok=True)
    path = P.SPLITS / f"{name}.json"
    path.write_text(json.dumps(out, indent=0, sort_keys=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    rows = load()
    rbk = {r["key"]: r for r in rows}
    GSIZE.update(Counter(r["nd_group"] for r in rows if r["corpus"] == "iotmal"))
    runs = list(csv.DictReader(open(P.BUILD / "runs.csv"))) if (P.BUILD / "runs.csv").exists() else []
    base = base_parts(rows, random.Random(SEED))
    only = set(filter(None, a.only.split(",")))
    summary = {}
    for name, fn in builders(rows).items():
        if only and name not in only:
            continue
        rng = random.Random(f"{SEED}:{name}")
        res = fn(rows, base, rbk, rng, runs) if name == "s-runsplit" else fn(rows, base, rbk, rng)
        parts, dropped, info = res[:3]
        extra = res[3] if len(res) > 3 else None
        out = write(name, parts, dropped, info, extra, rbk)
        summary[name] = {"counts": out["counts"], "dropped": out["dropped_counts"]}
        print(name, json.dumps(out["counts"]), json.dumps(out["dropped_counts"]), flush=True)
    sums = []
    for p in sorted(P.SPLITS.glob("*.json")):
        sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    (P.SPLITS / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    if not only:
        json.dump(summary, open(P.BUILD / "splits_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
