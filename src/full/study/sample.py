"""Study set D-small: a small, stratified sample of the S-rand train and val members (feature and leakage study).

    python -I src/full/study/sample.py [--seed 0] [--out WORK/data/study/dsmall.json] [--md docs/full/study_set.md]
    python -I src/full/study/sample.py --extra        # also dsmall_extra.json (S-rand TEST corpora, see below)

Only S-rand train and val members are taken (exception: the iotmal unseen pool, which is outside S-rand;
see below). The S-rand part stays: train -> study-train, val -> study-val. So the S-rand group rules
(near-duplicate groups, image groups) also hold between study-train and study-val. S-rand test is read
only to exclude it: the script checks that no id, no sha256 and no nd_group of dsmall.json is in
S-rand test (exit code 1 otherwise).

Selection (plan Step 1). "Round robin" = the cells take one sample in turn (fixed cell order) until the
quota is full or all cells are empty. So small cells are taken in full, and large cells share the rest
(water-filling balance). Inside a cell, the candidates are in a seeded random order, interleaved over
their group (nd_group, or image_group for iotfw), so one large near-duplicate group cannot fill a cell.
    paired  1 400 active + 600 noise-only; cells ISA x family x VT (family = AVClass family5;
            no family -> "vt-unknown" when VT does not know the binary, else "no-family").
            Check: >= 300 VT-unknown (else top up from the VT-unknown cells).
    iotmal  all seen non-mirai (gafgyt, tsunami, other, no family) in S-rand train/val; 500 from the
            unseen pool (cells ISA); the rest seen mirai, cells ISA. The unseen pool is not in S-rand at
            all (not train, val or test). An unseen sample is taken only when its nd_group has no S-rand
            test member (any corpus). Its part: the S-rand part of its nd_group when the group has
            train/val members, else study-train or study-val by a seeded hash of the nd_group (80/20).
    msrc    all S-rand train/val members (variant and ISA coverage follow).
    iotfw   3 000; cells ISA x fw_source x linkage; max 20 ELF per image group.
    Ghidra subset (field `ghidra`): the first N of each corpus in selection order (the order of the round
            robin, so the prefix is balanced too): paired 1 000, iotmal 700, msrc 300, iotfw 1 000.
--extra (dsmall_extra.json): mollvm 300 (cells ISA, interleaved over variant), iotmalx 300 packed +
    unpacked pairs (cells ISA x family5). All of them are S-rand TEST
    members (these corpora are test-only in S-rand). Use them only with an explicit decision.

Output JSON: meta (seed, git commit, sha256 of manifest.csv and s-rand.json, rules), `parts`
{study-train, study-val} -> corpus -> sorted ids, `ghidra` -> corpus -> sorted ids, `rows` (one per
sample: corpus, id, sha256, md5, isa, part, rank, cell, and the strata columns), `counts`.
<out>.sha256 holds the sha256 of the JSON file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402

import csv  # noqa: E402

KEEP_COLS = ["corpus", "id", "sha256", "md5", "isa", "linkage", "stripped", "family5", "vt_known", "activity",
             "pool", "nd_group", "image_group", "fw_source", "fw_vendor", "variant", "opt", "pair"]
GHIDRA = {"paired": 1000, "iotmal": 700, "msrc": 300, "iotfw": 1000}
PAIRED_ACTIVE, PAIRED_NOISE, PAIRED_UNK_MIN = 1400, 600, 300
IOTMAL_N, IOTFW_N, FW_PER_GROUP = 2000, 3000, 20
IOTMAL_UNSEEN = 500
EXTRA_N = {"mollvm": 300, "iotmalx": 300}


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def interleave(rows: list[dict], group_key: str, rng: random.Random) -> list[dict]:
    """Seeded random order, interleaved over groups: one member of each group in turn."""
    by = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["id"]):
        by[r[group_key]].append(r)
    groups = sorted(by)
    rng.shuffle(groups)
    for g in groups:
        rng.shuffle(by[g])
    out, i = [], 0
    while True:
        took = False
        for g in groups:
            if i < len(by[g]):
                out.append(by[g][i])
                took = True
        if not took:
            return out
        i += 1


def round_robin(rows: list[dict], cell_of, n: int, rng: random.Random, group_key: str,
                group_cap: int = 0, group_count: Counter | None = None) -> list[dict]:
    """Take n rows, one per cell in turn (water-filling). group_cap: max rows per group_key value."""
    cells = defaultdict(list)
    for r in rows:
        cells[cell_of(r)].append(r)
    order = sorted(cells)
    queues = {c: interleave(cells[c], group_key, rng) for c in order}
    pos = {c: 0 for c in order}
    gc = group_count if group_count is not None else Counter()
    out = []
    live = list(order)
    while live and len(out) < n:
        nxt = []
        for c in live:
            if len(out) >= n:
                nxt.append(c)
                break
            q = queues[c]
            while pos[c] < len(q) and group_cap and gc[q[pos[c]][group_key]] >= group_cap:
                pos[c] += 1
            if pos[c] < len(q):
                r = q[pos[c]]
                pos[c] += 1
                gc[r[group_key]] += 1
                out.append(dict(r, cell="|".join(map(str, c))))
                nxt.append(c)
        live = nxt
    return out


def paired_family(r: dict) -> str:
    if r["family5"]:
        return r["family5"]
    return "vt-unknown" if r["vt_known"] == "0" else "no-family"


def select(man: list[dict], part_of: dict, test: set, seed: int) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    tv = [dict(r, part=part_of[(r["corpus"], r["id"])]) for r in man if (r["corpus"], r["id"]) in part_of]
    nd_part = {r["nd_group"]: r["part"] for r in tv}
    test_nd = {r["nd_group"] for r in man if (r["corpus"], r["id"]) in test}
    by = defaultdict(list)
    for r in tv:
        by[r["corpus"]].append(r)
    sel = {}
    # paired
    pr = by["paired"]
    cell = lambda r: (r["isa"], paired_family(r))  # noqa: E731
    act = round_robin([r for r in pr if r["activity"] == "active"], cell, PAIRED_ACTIVE, rng, "nd_group")
    noi = round_robin([r for r in pr if r["activity"] == "noise"], cell, PAIRED_NOISE, rng, "nd_group")
    # merge the two lists in selection order (2 active, 1 noise ...) so that a prefix keeps the 7:3 ratio
    merged, ia, inn = [], 0, 0
    while ia < len(act) or inn < len(noi):
        if ia < len(act) and (inn >= len(noi) or ia * PAIRED_NOISE <= inn * PAIRED_ACTIVE):
            merged.append(act[ia])
            ia += 1
        else:
            merged.append(noi[inn])
            inn += 1
    n_unk = sum(r["vt_known"] == "0" for r in merged)
    if n_unk < PAIRED_UNK_MIN:
        raise SystemExit(f"paired: only {n_unk} VT-unknown; raise the quota rule")
    sel["paired"] = merged
    # iotmal: seen from S-rand train/val; unseen from outside S-rand, groups without a test member
    im = [r for r in by["iotmal"] if r["pool"] == "seen"]
    nonm = [r for r in im if r["family5"] != "mirai"]
    nonm_sel = round_robin(nonm, lambda r: (r["isa"], r["family5"] or "no-family"), len(nonm), rng, "nd_group")
    srand_ids = part_of.keys() | test
    uns = [dict(r, part=nd_part.get(r["nd_group"]) or _hash_part(r["nd_group"], seed)) for r in man
           if r["corpus"] == "iotmal" and r["pool"] == "unseen" and ("iotmal", r["id"]) not in srand_ids
           and r["nd_group"] not in test_nd]
    uns_sel = round_robin(uns, lambda r: (r["isa"],), IOTMAL_UNSEEN, rng, "nd_group")
    mir = round_robin([r for r in im if r["family5"] == "mirai"], lambda r: (r["isa"],),
                      IOTMAL_N - len(nonm_sel) - len(uns_sel), rng, "nd_group")
    # selection order: alternate so that the Ghidra prefix has all three
    sel["iotmal"] = _alternate(_alternate(nonm_sel, uns_sel), mir)
    # msrc: all, ordered by round robin over ISA (interleaved over variant)
    ms = by["msrc"]
    sel["msrc"] = round_robin(ms, lambda r: (r["isa"],), len(ms), rng, "variant")
    # iotfw
    fw = by["iotfw"]
    sel["iotfw"] = round_robin(fw, lambda r: (r["isa"], r["fw_source"], r["linkage"]), IOTFW_N, rng, "image_group",
                               group_cap=FW_PER_GROUP)
    return sel


def _hash_part(key: str, seed: int) -> str:
    h = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 2**32
    return "study-train" if h < 0.8 else "study-val"


def _alternate(a: list, b: list) -> list:
    """Merge two lists, keeping the a:b ratio along the list."""
    out, i, j = [], 0, 0
    while i < len(a) or j < len(b):
        if i < len(a) and (j >= len(b) or i * len(b) <= j * len(a)):
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    return out


def select_extra(man: list[dict], test: set, seed: int) -> dict[str, list[dict]]:
    rng = random.Random(seed + 1)
    by = defaultdict(list)
    for r in man:
        if (r["corpus"], r["id"]) in test:
            by[r["corpus"]].append(dict(r, part="srand-test"))
    out = {"mollvm": round_robin(by["mollvm"], lambda r: (r["isa"],), EXTRA_N["mollvm"], rng, "variant")}
    pk = round_robin(by["iotmalx_packed"], lambda r: (r["isa"], r["family5"] or "no-family"), EXTRA_N["iotmalx"], rng,
                     "nd_group")
    unp = {r["id"]: r for r in by["iotmalx_unpacked"]}
    out["iotmalx_packed"] = pk
    out["iotmalx_unpacked"] = [dict(unp[r["pair"]], cell=r["cell"]) for r in pk]
    return out


def rows_of(sel: dict[str, list[dict]]) -> list[dict]:
    out = []
    for c, rs in sel.items():
        for i, r in enumerate(rs):
            x = {k: r.get(k, "") for k in KEEP_COLS}
            x.update(corpus=r["corpus"], part=r["part"], rank=i, cell=r["cell"], group_corpus=c)
            out.append(x)
    return out


def counts_md(rows: list[dict], title: str) -> list[str]:
    isas = sorted({r["isa"] for r in rows})
    parts = sorted({r["part"] for r in rows})
    lines = [f"### {title}", "", "| corpus | part | " + " | ".join(isas) + " | total |",
             "|---|---|" + "---:|" * (len(isas) + 1)]
    key = lambda r: r["group_corpus"]  # noqa: E731
    for c in OrderedDict.fromkeys(key(r) for r in rows):
        for p in parts:
            cnt = Counter(r["isa"] for r in rows if key(r) == c and r["part"] == p)
            if cnt:
                lines.append(f"| {c} | {p} | " + " | ".join(str(cnt.get(i, 0)) for i in isas)
                             + f" | {sum(cnt.values())} |")
    tot = Counter(r["isa"] for r in rows)
    lines.append("| all | all | " + " | ".join(str(tot.get(i, 0)) for i in isas) + f" | {len(rows)} |")
    return lines + [""]


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{path}.part"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)
    Path(f"{path}.sha256").write_text(f"{sha_file(path)}  {path.name}\n")


def git_commit() -> str:
    f = P.REPO / "GIT_COMMIT"
    if f.exists():
        return f.read_text().strip()
    try:
        return subprocess.run(["git", "-C", str(P.REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(P.WORK / "data/study/dsmall.json"))
    ap.add_argument("--md", default="", help="write the count tables (Markdown) to this file")
    ap.add_argument("--extra", action="store_true", help="also write <out>_extra.json from S-rand test corpora")
    a = ap.parse_args()
    man = list(csv.DictReader(open(P.BUILD / "manifest.csv")))
    srand_p = P.SPLITS / "s-rand.json"
    sp = json.load(open(srand_p))
    part_of = {(c, i): {"train": "study-train", "val": "study-val"}[p] for p in ("train", "val")
               for c, ids in sp[p].items() for i in ids}
    test = {(c, i) for c, ids in sp["test"].items() for i in ids}
    sel = select(man, part_of, test, a.seed)
    rows = rows_of(sel)
    # closed-test check: ids and sha256
    test_sha = {r["sha256"] for r in man if (r["corpus"], r["id"]) in test}
    test_nd = {r["nd_group"] for r in man if (r["corpus"], r["id"]) in test}
    bad = [r for r in rows if (r["corpus"], r["id"]) in test or r["sha256"] in test_sha or r["nd_group"] in test_nd]
    meta = {"seed": a.seed, "git_commit": git_commit(), "manifest_sha256": sha_file(P.BUILD / "manifest.csv"),
            "srand_sha256": sha_file(srand_p), "source_split": "s-rand (train -> study-train, val -> study-val)",
            "rules": {"paired": {"active": PAIRED_ACTIVE, "noise": PAIRED_NOISE, "vt_unknown_min": PAIRED_UNK_MIN,
                                 "cells": "isa x family5 (vt-unknown / no-family)", "interleave": "nd_group"},
                      "iotmal": {"n": IOTMAL_N, "nonmirai": "all seen", "mirai_cells": "isa",
                                 "unseen": IOTMAL_UNSEEN, "unseen_rule": "not in S-rand; nd_group without "
                                 "S-rand test member; part = nd_group part, else seeded hash 80/20",
                                 "interleave": "nd_group"},
                      "msrc": "all S-rand train/val", "ghidra": GHIDRA,
                      "iotfw": {"n": IOTFW_N, "cells": "isa x fw_source x linkage", "max_per_image_group": FW_PER_GROUP}},
            "overlap_with_srand_test": len(bad)}
    parts = {p: {c: sorted(r["id"] for r in rows if r["group_corpus"] == c and r["part"] == p) for c in sel}
             for p in ("study-train", "study-val")}
    ghidra = {c: sorted(r["id"] for r in sel[c][:n]) for c, n in GHIDRA.items()}
    for r in rows:
        r["ghidra"] = int(r["rank"] < GHIDRA.get(r["group_corpus"], 0))
    counts = {c: {p: len(parts[p][c]) for p in parts} for c in sel}
    out = {"meta": meta, "parts": parts, "ghidra": ghidra, "counts": counts,
           "rows": sorted(rows, key=lambda r: (r["group_corpus"], r["rank"]))}
    write_json(out, Path(a.out))
    md = ["## D-small (dsmall.json)", "", *counts_md(rows, "All samples"),
          *counts_md([r for r in rows if r["ghidra"]], "Ghidra subset")]
    pr = [r for r in rows if r["corpus"] == "paired"]
    md += [f"Paired: active {sum(r['activity'] == 'active' for r in pr)}, noise-only "
           f"{sum(r['activity'] == 'noise' for r in pr)}, VT-unknown {sum(r['vt_known'] == '0' for r in pr)}.",
           "Paired family5: " + ", ".join(f"{k or 'none'} {v}" for k, v in Counter(r['family5'] for r in pr).most_common()) + ".",
           "iotmal pool: " + ", ".join(f"{k} {v}" for k, v in Counter(r['pool'] for r in rows
                                                                    if r['corpus'] == 'iotmal').most_common()) + ".",
           "iotmal family5: " + ", ".join(f"{k or 'none'} {v}" for k, v in Counter(r['family5'] for r in rows
                                                                                  if r['corpus'] == 'iotmal').most_common()) + ".",
           "iotfw source: " + ", ".join(f"{k} {v}" for k, v in Counter(r['fw_source'] for r in rows
                                                                       if r['corpus'] == 'iotfw').most_common())
           + f"; linkage: " + ", ".join(f"{k} {v}" for k, v in Counter(r['linkage'] for r in rows
                                                                       if r['corpus'] == 'iotfw').most_common())
           + f"; image groups: {len({r['image_group'] for r in rows if r['corpus'] == 'iotfw'})}, max per group "
           f"{max(Counter(r['image_group'] for r in rows if r['corpus'] == 'iotfw').values())}.",
           f"Overlap with S-rand test (id, sha256 or nd_group): {len(bad)}.", ""]
    if a.extra:
        ex = select_extra(man, test, a.seed)
        erows = rows_of(ex)
        write_json({"meta": {**meta, "warning": "all rows are S-rand TEST members", "rules": EXTRA_N},
                    "rows": erows, "counts": {c: len(v) for c, v in ex.items()}},
                   Path(a.out).with_name(Path(a.out).stem + "_extra.json"))
        md += ["## Extra (dsmall_extra.json, S-rand test members)", "", *counts_md(erows, "Extra samples")]
    if a.md:
        Path(a.md).write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(json.dumps({"out": a.out, "sha256": sha_file(Path(a.out)), "counts": counts, "overlap": len(bad)}))
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
