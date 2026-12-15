"""Split v2 (Stage 3 prep, plan "Leakage controls" 1-2): S-rand v2 with dedupe rules 1-2 and the campaign-disjoint
split S-camp. New files only; the P0 splits stay as they are.

    python -I src/full/split_v2.py [--cap 3000] [--jobs 40]

Groups (one group is never in two parts):
  paired + iotmal seen  P0 nd_group (TLSH <= 30 union-find over paired + iotmal; L1: no cross-part neighbour)
  iotfw                 image group + TLSH <= 30 edges inside iotfw, merged by a size-capped single linkage
                        (Kruskal: edges in distance order; two components merge only when the result has at most
                        --cap rows). An edge that would pass the cap stays between groups: it is counted as a
                        residual edge, and the residual cross-part neighbours are reported.
  msrc                  build target of msrc.meta.db (source tree + binary, 46); novel families -> test (as P0)
  S-camp only           paired + iotmal seen: nd_group union the C2 campaign of the paired binary
                        (build/campaigns.csv, src/feas/campaigns.py: shared C2 IP or domain)
Assignment: splits.assign (70/15/15, deficit-greedy over strata; giant groups (>= 1000 iotmal) -> train), the iotfw
capped selection of splits.select_fw (train 20 000, val and test 4 286; <= 100 ELF per (image group, ISA)), then
splits.resolve (test wins) on the v2 groups. S-rand v2 keeps the S-rand parts of paired, iotmal and pcaponly (their
groups do not change); S-camp assigns paired + iotmal seen again on the campaign groups. mollvm, iotobf,
iotmalx_* are test (as S-rand).
Outputs: data/build/splits/{s-rand-v2,s-camp}.json (same layout as the P0 splits; the group of every member in
`groups`), data/build/split_v2_report.json (group sizes, checks, residual TLSH edges, counts per corpus x part x ISA
and x family; family counts of the test part are counts only). A run dir runs/<date>-split-v2 has the config and log.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full import paths as P  # noqa: E402
from full import splits as S  # noqa: E402
from full.study import leakutil as U  # noqa: E402
from full.study.overlap import lcode  # noqa: E402

T = 30
TLSH = P.WORK / "runs/2026-12-02-1739-study-overlap/tlsh_all.csv.gz"
_G: dict = {}


def _init(g):
    _G["g"] = g


def _chunk(args):
    import tlsh
    key, lo, hi = args
    hs, ls, ids = _G["g"][key]
    out = []
    for i in range(lo, hi):
        j = i + 1
        while j < len(hs) and ls[j] - ls[i] <= 2:
            d = tlsh.diff(hs[i], hs[j])
            if d <= T:
                out.append((d, ids[i], ids[j]))
            j += 1
    return out


def tlsh_edges(corpus: str, rows_by_key: dict, jobs: int):
    with gzip.open(TLSH, "rt") as fh:
        tl = {t["id"]: t["tlsh"] for t in csv.DictReader(fh) if t["corpus"] == corpus and t["tlsh"].startswith("T1")}
    groups = defaultdict(list)
    for i, h in tl.items():
        r = rows_by_key.get((corpus, i))
        if r:
            groups[r["isa"] or "unknown"].append((lcode(h), h, i))
    G, tasks = {}, []
    for k, v in groups.items():
        v.sort()
        G[k] = ([x[1] for x in v], [x[0] for x in v], [x[2] for x in v])
        step = max(50, len(v) // (6 * jobs) + 1)
        tasks += [(k, lo, min(lo + step, len(v))) for lo in range(0, len(v), step)]
    edges = []
    with ProcessPoolExecutor(jobs, initializer=_init, initargs=(G,)) as ex:
        for e in ex.map(_chunk, tasks):
            edges += e
    return edges


class DSU:
    def __init__(self, items, size):
        self.p = {x: x for x in items}
        self.n = {x: size[x] for x in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b, cap=None) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return True
        if cap is not None and self.n[ra] + self.n[rb] > cap:
            return False
        if rb < ra:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.n[ra] += self.n[rb]
        return True


def fw_groups(rows, edges, cap):
    """image group -> v2 group by size-capped single linkage. Returns (map, residual edges)."""
    ig = {r["id"]: r["image_group"] for r in rows}
    size = Counter(ig.values())
    d = DSU(sorted(size), size)
    residual = []
    for dist, a, b in sorted(edges):
        ga, gb = ig[a], ig[b]
        if not d.union(ga, gb, cap):
            residual.append((dist, a, b))
    return {g: "fw:" + d.find(g) for g in size}, residual


def msrc_targets():
    db = sqlite3.connect(f"file:{P.RAW / 'msrc.meta.db'}?mode=ro", uri=True)
    return {sha: f"msrc_target:{tree}/{binary}" for sha, tree, binary in db.execute("select sha256, tree, binary from samples")}


def size_hist(sizes) -> dict:
    bins = [1, 2, 5, 10, 50, 100, 500, 1000, 3000, 10000, 10 ** 9]
    out = Counter()
    for n in sizes:
        out[next(f"<={b}" for b in bins if n <= b)] += 1
    return {"n_groups": len(sizes), "max": max(sizes) if sizes else 0, "hist": dict(out),
            "top10": sorted(sizes, reverse=True)[:10]}


def counts(parts, rbk):
    by_isa = defaultdict(Counter)
    by_fam = defaultdict(Counter)
    for k, p in parts.items():
        r = rbk[k]
        by_isa[f"{k[0]}|{p}"][r["isa"]] += 1
        if k[0] in ("paired", "iotmal", "msrc"):
            by_fam[f"{k[0]}|{p}"][r["family5"] or r["family"] or "none"] += 1
    return {"isa": {k: dict(v) for k, v in sorted(by_isa.items())},
            "family": {k: dict(v) for k, v in sorted(by_fam.items())}}


def check(parts, group_of, rbk) -> dict:
    """Groups across parts, for the v2 group and for the P0 keys (nd_group, image group, sha256)."""
    out = {}
    for name, fn in (("v2_group", lambda k: group_of.get(k)), ("nd_group", lambda k: rbk[k]["nd_group"] or None),
                     ("image_group", lambda k: rbk[k]["image_group"] or None), ("sha256", lambda k: rbk[k]["sha256"])):
        gp = defaultdict(set)
        for k, p in parts.items():
            if k[0] in S.EVAL_ONLY:
                continue
            g = fn(k)
            if g:
                gp[g].add(p)
        bad = [g for g, ps in gp.items() if len(ps) > 1]
        out[name] = {"groups_across_parts": len(bad), "examples": bad[:5]}
    return out


def residual_cross(parts, edges, corpus):
    """Selected units with a TLSH <= 30 neighbour (selected) in another part."""
    pk = {k[1]: p for k, p in parts.items() if k[0] == corpus}
    hit = Counter()
    seen = set()
    for _, a, b in edges:
        if a in pk and b in pk and pk[a] != pk[b]:
            for x in (a, b):
                if x not in seen:
                    seen.add(x)
                    hit[pk[x]] += 1
    tot = Counter(pk.values())
    return {p: {"n": tot[p], "with_cross_part_neighbour": hit[p]} for p in S.PARTS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cap", type=int, default=3000, help="max rows of an iotfw group after the TLSH merge")
    ap.add_argument("--jobs", type=int, default=40)
    a = ap.parse_args()
    run = U.Run("split-v2", vars(a))
    rows = S.load()
    rbk = {r["key"]: r for r in rows}
    S.GSIZE.update(Counter(r["nd_group"] for r in rows if r["corpus"] == "iotmal"))
    srand = json.load(open(P.SPLITS / "s-rand.json"))
    rep = {"cap": a.cap, "tlsh": str(TLSH), "threshold": T}
    # ---- groups
    fw = [r for r in rows if r["corpus"] == "iotfw"]
    e_fw = tlsh_edges("iotfw", rbk, a.jobs)
    gmap, residual = fw_groups(fw, e_fw, a.cap)
    run.log(f"iotfw: {len(e_fw)} edges, {len(residual)} residual (cap {a.cap})")
    # the uncapped rules, for the report
    for name, cap in (("uncapped", None), ("cap", a.cap)):
        ig = {r["id"]: r["image_group"] for r in fw}
        sz = Counter(ig.values())
        d = DSU(sorted(sz), sz)
        for _, x, y in sorted(e_fw):
            d.union(ig[x], ig[y], cap)
        comp = Counter()
        for g, n in sz.items():
            comp[d.find(g)] += n
        rep[f"iotfw_groups_{name}"] = size_hist(list(comp.values()))
    src_of = {r["image_group"]: r["fw_source"] for r in fw}
    ig = {r["id"]: r["image_group"] for r in fw}
    sz = Counter(ig.values())
    d = DSU(sorted(sz), sz)
    for _, x, y in e_fw:
        if src_of[ig[x]] == src_of[ig[y]]:
            d.union(ig[x], ig[y])
    comp = Counter()
    for g, n in sz.items():
        comp[d.find(g)] += n
    rep["iotfw_groups_same_source_uncapped"] = size_hist(list(comp.values()))
    rep["iotfw_image_groups"] = size_hist(list(sz.values()))
    rep["iotfw_edges"] = len(e_fw)
    rep["iotfw_residual_edges"] = len(residual)
    tgt = msrc_targets()
    e_ms = tlsh_edges("msrc", rbk, a.jobs)
    group_of = {}
    for r in rows:
        k = r["key"]
        if r["corpus"] == "iotfw":
            group_of[k] = gmap[r["image_group"]]
        elif r["corpus"] == "msrc":
            group_of[k] = tgt[r["id"]]
        else:
            group_of[k] = r["nd_group"] or f"{k[0]}:{k[1]}"
    rep["msrc_targets"] = size_hist(list(Counter(tgt.values()).values()))
    camp = {r["hash"]: r["campaign"] for r in csv.DictReader(open(P.BUILD / "campaigns.csv"))}

    def build(name, mal_groups):
        rng = random.Random(f"{S.SEED}:{name}")
        parts = {}
        if mal_groups is None:  # S-rand v2: paired, iotmal, pcaponly as in S-rand
            for p in S.PARTS:
                for c, ids in srand[p].items():
                    if c in ("paired", "iotmal", "pcaponly"):
                        for i in ids:
                            parts[(c, i)] = p
        else:
            groups = defaultdict(list)
            for r in rows:
                if r["corpus"] == "paired" or (r["corpus"] == "iotmal" and r["pool"] == "seen"):
                    groups[mal_groups[r["key"]]].append(r)
            with_p = {g: v for g, v in groups.items() if any(r["corpus"] == "paired" for r in v)}
            only_m = {g: v for g, v in groups.items() if g not in with_p}
            big = {g for g, v in groups.items() if sum(r["corpus"] == "iotmal" for r in v) >= S.GIANT}
            S.GSIZE.clear()
            S.GSIZE.update({g: S.GIANT for g in big})
            ga = S.assign(with_p, lambda g: S.majority((r["family5"] or "none", r["activity"] or "?", r["isa"])
                                                       for r in with_p[g] if r["corpus"] == "paired"),
                          S.FRAC, rng, size=lambda v: sum(r["corpus"] == "paired" for r in v))
            ga.update(S.assign(only_m, lambda g: S.majority((r["family5"] or "none", r["isa"], r["scan_year"])
                                                            for r in only_m[g]), S.FRAC, rng))
            for g, v in groups.items():
                for r in v:
                    parts[r["key"]] = ga[g]
            for r in rows:
                if r["corpus"] == "pcaponly":
                    parts[r["key"]] = "train"
        # msrc by build target
        mg = defaultdict(list)
        for r in rows:
            if r["corpus"] == "msrc":
                mg[group_of[r["key"]]].append(r)
        nov = {g for g, v in mg.items() if any(r["family"] in S.NOVEL for r in v)}
        S.GSIZE.clear()
        ma = S.assign({g: v for g, v in mg.items() if g not in nov},
                      lambda g: (S.majority(r["family"] for r in mg[g]),), S.FRAC, rng)
        for g, v in mg.items():
            for r in v:
                parts[r["key"]] = "test" if g in nov else ma[g]
        # iotfw by v2 group
        fg = defaultdict(list)
        for r in fw:
            fg[group_of[r["key"]]].append(r)

        def fsize(v):
            c = Counter((r["image_group"], r["isa"]) for r in v)
            return sum(min(n, S.FW_PER_GROUP) for n in c.values())
        fa = S.assign(fg, lambda g: (S.majority(r["isa"] for r in fg[g]),), S.FRAC, rng, size=fsize)
        for part in S.PARTS:
            pool = [r for g, v in fg.items() if fa[g] == part for r in v]
            for r in S.select_fw(pool, S.FW_CAP[part], rng):
                parts[r["key"]] = part
        for r in rows:
            if r["corpus"] in S.EVAL_ONLY:
                parts[r["key"]] = "test"
        # test wins, on the v2 groups (and the campaign groups for S-camp)
        gkey = dict(group_of)
        if mal_groups is not None:
            gkey.update(mal_groups)
        rb2 = {k: dict(r, nd_group=gkey.get(k, "")) for k, r in rbk.items()}
        S.GSIZE.clear()
        S.GSIZE.update(Counter(gkey[r["key"]] for r in rows if r["corpus"] == "iotmal"))
        dropped = S.resolve(parts, rb2)
        out = S.write(name, parts, dropped, {"groups": "split_v2.py", "cap": a.cap}, None, rbk)
        out["groups"] = {f"{c}:{i}": gkey.get((c, i), "") for (c, i) in parts if c not in S.EVAL_ONLY}
        (P.SPLITS / f"{name}.json").write_text(json.dumps(out, indent=0))
        chk = check(parts, gkey, rbk)
        if mal_groups is not None:
            cp = defaultdict(set)
            for k, p in parts.items():
                if k[0] == "paired" and camp.get(k[1], "none") != "none":
                    cp[camp[k[1]]].add(p)
            chk["campaign"] = {"groups_across_parts": sum(len(v) > 1 for v in cp.values())}
        res = {"counts": out["counts"], "dropped": out["dropped_counts"], "check": chk,
               "residual_tlsh_cross_part": {"iotfw": residual_cross(parts, e_fw, "iotfw"),
                                            "msrc": residual_cross(parts, e_ms, "msrc")},
               "by": counts({k: p for k, p in parts.items() if k[0] not in S.EVAL_ONLY}, rbk)}
        run.log(f"{name}: {json.dumps(out['counts'])} checks {json.dumps({k: v['groups_across_parts'] for k, v in chk.items()})}")
        return res

    rep["s-rand-v2"] = build("s-rand-v2", None)
    cg = {}
    uf = DSU(set(), {})
    for r in rows:
        if r["corpus"] == "paired" or (r["corpus"] == "iotmal" and r["pool"] == "seen"):
            k = r["key"]
            for x in ("k|" + f"{k[0]}:{k[1]}", "g|" + (r["nd_group"] or f"{k[0]}:{k[1]}")):
                uf.p.setdefault(x, x)
                uf.n.setdefault(x, 1)
            uf.union("k|" + f"{k[0]}:{k[1]}", "g|" + (r["nd_group"] or f"{k[0]}:{k[1]}"))
            c = camp.get(r["id"], "none") if r["corpus"] == "paired" else "none"
            if c != "none":
                uf.p.setdefault("c|" + c, "c|" + c)
                uf.n.setdefault("c|" + c, 1)
                uf.union("k|" + f"{k[0]}:{k[1]}", "c|" + c)
    for r in rows:
        if r["corpus"] == "paired" or (r["corpus"] == "iotmal" and r["pool"] == "seen"):
            k = r["key"]
            cg[k] = "cg:" + uf.find("k|" + f"{k[0]}:{k[1]}")
    sizes = Counter(cg.values())
    rep["camp_groups"] = size_hist(list(Counter(g for k, g in cg.items() if k[0] == "paired").values()))
    rep["camp_groups_all"] = size_hist(list(sizes.values()))
    rep["s-camp"] = build("s-camp", cg)
    run.write_json("split_v2_report.json", rep)
    json.dump(rep, open(P.BUILD / "split_v2_report.json", "w"), indent=1)
    run.log("done")


if __name__ == "__main__":
    main()
