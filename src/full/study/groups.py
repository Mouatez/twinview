"""Leak-safe CV groups (dedupe rules 1-2 of docs/full/leakage.md): union of the P0 nd_group with TLSH <= 30
single linkage inside iotfw and inside msrc.

    python -I src/full/study/groups.py [--tlsh runs/2026-12-02-1739-study-overlap/tlsh_all.csv.gz] [--jobs 80]

1. TLSH of every iotfw and msrc row comes from the L1 table (overlap.py, tlsh_all.csv.gz).
2. Pairs inside one (corpus, ISA) with |L_a - L_b| <= 2 (overlap.lcode; exact, no loss) and distance <= 30.
3. Union-find over the edges and the P0 nd_group (iotfw: image group). Only edges inside one corpus are used
   (no malware-iotfw edge: L1 found one in 321 344 binaries).
4. New group id = "tg:" + the smallest old nd_group of the component. Other corpora keep their nd_group.
--msrc target: the msrc group is the build target (source tree + binary in msrc.meta.db, 46 targets; one group
across ISA and opt level); TLSH links only iotfw (outputs *_msrctarget.*). This is the F1 group file of probes.py.
--scope dsmall keeps only the edges between D-small units (outputs groups_tlsh30_dsmall.*).
Outputs: data/study/groups_tlsh30.csv (corpus, id, nd_group_p0, group, n_members) for all iotfw + msrc rows,
data/study/groups_tlsh30.json (counts, D-small counts, source run), and the same files in a run dir
(runs/<date>-study-groups/, with config.json and log.txt). The old groups (manifest nd_group) stay as they are.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402
from full.study import leakutil as U  # noqa: E402
from full.study.overlap import lcode  # noqa: E402

T = 30
CORPORA = ("iotfw", "msrc")
DEFAULT_TLSH = U.RUNS / "2026-12-02-1739-study-overlap/tlsh_all.csv.gz"
_G: dict = {}


def _init(groups):
    _G["g"] = groups


def _chunk(args):
    import tlsh
    key, lo, hi = args
    hs, ls, ids = _G["g"][key]
    out = []
    n = len(hs)
    for i in range(lo, hi):
        j = i + 1
        while j < n and ls[j] - ls[i] <= 2:
            if tlsh.diff(hs[i], hs[j]) <= T:
                out.append((ids[i], ids[j]))
            j += 1
    return out


class DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        p = self.p
        p.setdefault(x, x)
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tlsh", default=str(DEFAULT_TLSH))
    ap.add_argument("--jobs", type=int, default=80)
    ap.add_argument("--scope", default="all", choices=["all", "dsmall"],
                    help="all: linkage over all iotfw/msrc rows; dsmall: edges between D-small units only")
    ap.add_argument("--msrc", default="tlsh", choices=["tlsh", "target"],
                    help="target: msrc group = build target (tree/binary, 46) across ISA and opt level, no TLSH")
    a = ap.parse_args()
    run = U.Run("groups", vars(a))
    rows = {(r["corpus"], r["id"]): r for r in U.manifest() if r["corpus"] in CORPORA}
    with gzip.open(a.tlsh, "rt") as fh:
        tl = {(t["corpus"], t["id"]): t["tlsh"] for t in csv.DictReader(fh) if t["corpus"] in CORPORA}
    groups = defaultdict(list)
    for k, h in tl.items():
        if k in rows and h.startswith("T1"):
            groups[(k[0], rows[k]["isa"] or "unknown")].append((lcode(h), h, f"{k[0]}:{k[1]}"))
    G, tasks = {}, []
    for key, v in groups.items():
        v.sort()
        G[key] = ([x[1] for x in v], [x[0] for x in v], [x[2] for x in v])
        step = max(50, len(v) // (6 * a.jobs) + 1)
        tasks += [(key, lo, min(lo + step, len(v))) for lo in range(0, len(v), step)]
    run.log(f"{len(rows)} rows, {sum(len(v) for v in groups.values())} with TLSH, {len(tasks)} tasks")
    edges = []
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(G,)) as ex:
        for e in ex.map(_chunk, tasks):
            edges += e
    run.log(f"{len(edges)} TLSH <= {T} edges")
    old = {f"{c}:{i}": (r["nd_group"] or r["image_group"] or f"{c}:{i}") for (c, i), r in rows.items()}
    want = U.dsmall()
    ds = {f"{c}:{i}" for c, ids in want.items() for i in ids if c in CORPORA}
    if a.scope == "dsmall":  # edges between D-small units only (no chains through the rest of the corpus)
        edges = [(x, y) for x, y in edges if x in ds and y in ds]
        old = {u: g for u, g in old.items() if u in ds}
        run.log(f"scope dsmall: {len(edges)} edges between D-small units")
    if a.msrc == "target":  # msrc: the build target (source tree + binary) of msrc.meta.db, no TLSH edges
        import sqlite3
        db = sqlite3.connect(f"file:{P.RAW / 'msrc.meta.db'}?mode=ro", uri=True)
        tgt = {sha: f"msrc_target:{tree}/{binary}" for sha, tree, binary in
               db.execute("select sha256, tree, binary from samples")}
        edges = [(x, y) for x, y in edges if not x.startswith("msrc:")]
        for u in old:
            if u.startswith("msrc:"):
                old[u] = tgt[u.split(":", 1)[1]]
        run.log(f"msrc groups = build targets: {len(set(tgt.values()))}")
    d = DSU()
    for u, g in old.items():
        d.union("u|" + u, "g|" + g)
    for x, y in edges:
        d.union("u|" + x, "u|" + y)
    comp = defaultdict(list)
    for u in old:
        comp[d.find("u|" + u)].append(u)
    new = {}
    for members in comp.values():
        gid = "tg:" + min(old[u] for u in members)
        for u in members:
            new[u] = (gid, len(members))
    out = [{"corpus": u.split(":", 1)[0], "id": u.split(":", 1)[1], "nd_group_p0": old[u], "group": new[u][0],
            "n_members": new[u][1]} for u in sorted(old)]
    met = {"scope": a.scope, "msrc": a.msrc, "threshold": T, "tlsh_source": a.tlsh, "edges": len(edges)}
    for c in CORPORA:
        og = {old[u] for u in old if u.startswith(c + ":")}
        ng = {new[u][0] for u in new if u.startswith(c + ":")}
        dso = {old[u] for u in ds if u.startswith(c + ":") and u in old}
        dsn = {new[u][0] for u in ds if u.startswith(c + ":") and u in new}
        sizes = Counter(new[u][0] for u in ds if u.startswith(c + ":") and u in new)
        met[c] = {"rows": sum(u.startswith(c + ":") for u in old), "groups_p0": len(og), "groups_new": len(ng),
                  "merged_p0_groups": len(og) - len(ng), "dsmall_units": sum(u.startswith(c + ":") for u in ds),
                  "dsmall_groups_p0": len(dso), "dsmall_groups_new": len(dsn),
                  "dsmall_merged": len(dso) - len(dsn), "dsmall_max_group": max(sizes.values()) if sizes else 0}
    stem = "groups_tlsh30" + ("" if a.scope == "all" else "_dsmall") + ("_msrctarget" if a.msrc == "target" else "")
    run.write_csv(f"{stem}.csv", out, ["corpus", "id", "nd_group_p0", "group", "n_members"])
    run.write_json(f"{stem}.json", met)
    for f in (f"{stem}.csv", f"{stem}.json"):
        shutil.copy(run.dir / f, U.STUDY / f)
    run.log(json.dumps(met))
    run.log("done")


if __name__ == "__main__":
    main()
