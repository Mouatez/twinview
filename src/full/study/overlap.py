"""L1 sample overlap: exact sha256 and TLSH <= 30 overlap between all corpora and between the S-rand parts;
shared S5 function hashes and S3 strings between malware and iotfw on D-small.

    python -I src/full/study/overlap.py --jobs 90 [--tlsh runs/<old>/tlsh_all.csv.gz] [--limit N]

1. TLSH of every manifest row with a binary. paired and iotmal: build/census.csv (py-tlsh on the bytes).
   Other corpora: py-tlsh on the zip member; iotmalx_unpacked: on the `upx -d` output of the packed member
   (static decompression, statx.upx_d; nothing runs). Output: tlsh_all.csv.gz (reused with --tlsh).
2. TLSH pairs inside one ISA (manifest `isa`). Pruning: the TLSH length term alone is >= 36 when the
   length codes differ by >= 3, so only pairs with |L_a - L_b| <= 2 are compared (exact, no loss).
   Outputs: per-sample nearest distance to each corpus and to each other S-rand part (nearest.csv.gz),
   edge counts per (corpus, part) x (corpus, part) (edge_counts.csv), all malware x iotfw edges
   (edges_mal_fw.csv.gz).
3. Exact overlap: sha256 of the analysed bytes (build/static_index.csv) shared between corpora; manifest
   duplicates that P0 removed are listed from build_report.json.
4. D-small (malware vs iotfw): S5 function hashes (normalized instructions, >= MIN_INSN lines; entry sweep
   apart) and S3 strings (len >= 6, all categories incl. decoded).
Outputs: overlap.csv (corpus x corpus matrix), split_overlap.csv, dsmall_shared.json, metrics.json.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402
from full.study import leakutil as U  # noqa: E402

T = 30
MIN_INSN = 16
MIN_STR = 6
PARTS = ["train", "val", "test", "none", "evalonly"]  # evalonly: mollvm, iotobf, iotmalx_* (S-rand test only)
EVAL_ONLY = ("mollvm", "iotobf", "iotmalx_packed", "iotmalx_unpacked")

# ---------------------------------------------------------------- 1. TLSH
_Z: dict = {}


def _read(zname, member):
    if zname not in _Z:
        _Z[zname] = zipfile.ZipFile(P.raw(zname))
    return _Z[zname].read(member)


def _tlsh_job(r):
    import tlsh
    out = {"corpus": r["corpus"], "id": r["id"], "sha_bytes": "", "tlsh": "", "err": ""}
    try:
        if r["corpus"] == "iotmalx_unpacked":
            from full import statx
            d, rc, msg = statx.upx_d(_read(r["_zip"], r["_member"]), "ov" + r["id"][:12])
            if d is None:
                out["err"] = f"upx_fail {rc}"
                return out
        else:
            d = _read(r["zip"], r["member"])
        out["sha_bytes"] = hashlib.sha256(d).hexdigest()
        out["tlsh"] = tlsh.hash(d) if len(d) >= 50 else "TNULL"
    except Exception as exc:  # noqa: BLE001
        out["err"] = f"{type(exc).__name__}: {exc}"[:120]
    return out


def tlsh_table(rows, run, jobs, limit):
    cen = {(r["corpus"], r["id"]): r for r in csv.DictReader(open(P.BUILD / "census.csv"))}
    packed = {r["id"]: r for r in rows if r["corpus"] == "iotmalx_packed"}
    todo, out = [], []
    per = Counter()
    for r in rows:
        if r["corpus"] == "pcaponly":
            continue
        if limit and per[r["corpus"]] >= limit:
            continue
        per[r["corpus"]] += 1
        c = cen.get((r["corpus"], r["id"]))
        if c is not None and c["tlsh"]:
            out.append({"corpus": r["corpus"], "id": r["id"], "sha_bytes": c["sha256"], "tlsh": c["tlsh"], "err": ""})
            continue
        if r["corpus"] == "iotmalx_unpacked":
            src = packed[r["pair"]]
            r = dict(r, _zip=src["zip"], _member=src["member"])
        todo.append(r)
    run.log(f"tlsh: {len(out)} from census, {len(todo)} to hash")
    t0 = time.time()
    with ProcessPoolExecutor(jobs) as ex:
        for i, o in enumerate(ex.map(_tlsh_job, todo, chunksize=32)):
            out.append(o)
            if i % 20000 == 0:
                run.log(f"tlsh {i}/{len(todo)} {time.time() - t0:.0f}s")
    out.sort(key=lambda o: (o["corpus"], o["id"]))
    return out


# ---------------------------------------------------------------- 2. TLSH pairs
def lcode(h: str) -> int:
    """TLSH length code (header byte 2, nibbles swapped in the hex string). Checked on 400 000 census pairs:
    no pair with distance <= 30 has |L_a - L_b| > 2."""
    s = h[2:] if h.startswith("T1") else h
    return int(s[3] + s[2], 16)


_G: dict = {}


def _pair_init(groups, ncorp, npart, fw, mal):
    _G["g"], _G["nc"], _G["np"], _G["fw"], _G["mal"] = groups, ncorp, npart, fw, mal


def _pair_chunk(args):
    """Pairs (i, j>i) of one ISA group with |L_i - L_j| <= 2. Returns the nearest-distance updates and counts."""
    import tlsh
    isa, lo, hi = args
    hs, ls, cs, ps, gi = _G["g"][isa]  # hashes, length codes (sorted), corpus idx, part idx, global idx
    nc, npart = _G["nc"], _G["np"]
    near_c = {}  # global idx -> np.array(nc) min dist to each corpus
    near_p = {}  # global idx -> min dist to a sample of another part (any corpus)
    cnt = Counter()
    mf = []
    n = len(hs)
    for i in range(lo, hi):
        hi_, li, ci, pi = hs[i], ls[i], cs[i], ps[i]
        j = i + 1
        while j < n and ls[j] - li <= 2:
            d = tlsh.diff(hi_, hs[j])
            if d <= T:
                cj, pj = cs[j], ps[j]
                cnt[(ci, pi, cj, pj)] += 1
                for a, b, ca, pa, cb, pb in ((i, j, ci, pi, cj, pj), (j, i, cj, pj, ci, pi)):
                    ga = gi[a]
                    v = near_c.get(ga)
                    if v is None:
                        v = near_c[ga] = np.full(nc, 255, np.uint8)
                    if d < v[cb]:
                        v[cb] = d
                    if pa != pb and pa < 3 and pb < 3:  # train/val/test of the S-rand main corpora
                        if d < near_p.get(ga, 255):
                            near_p[ga] = d
                if _G["fw"] is not None and ((ci == _G["fw"]) != (cj == _G["fw"])) and \
                        (ci in _G["mal"] or cj in _G["mal"]):
                    mf.append((gi[i], gi[j], d))
            j += 1
    return near_c, near_p, cnt, mf


def pair_search(tl, isa_of, part_of, run, jobs):
    corp = sorted({t["corpus"] for t in tl})
    cidx = {c: k for k, c in enumerate(corp)}
    groups = defaultdict(list)
    keys = []
    for t in tl:
        if not t["tlsh"] or t["tlsh"] == "TNULL" or not t["tlsh"].startswith("T1"):
            continue
        g = len(keys)
        keys.append((t["corpus"], t["id"]))
        groups[isa_of.get((t["corpus"], t["id"]), "") or "unknown"].append(
            (lcode(t["tlsh"]), t["tlsh"], cidx[t["corpus"]], PARTS.index(part_of.get((t["corpus"], t["id"]), "none")), g))
    G = {}
    tasks = []
    for isa, v in groups.items():
        v.sort()
        G[isa] = ([x[1] for x in v], [x[0] for x in v], [x[2] for x in v], [x[3] for x in v], [x[4] for x in v])
        step = max(50, len(v) // (6 * jobs) + 1)
        tasks += [(isa, lo, min(lo + step, len(v))) for lo in range(0, len(v), step)]
    run.log(f"pairs: {len(keys)} hashes, ISA groups {dict(Counter({k: len(v) for k, v in groups.items()}))}, "
            f"{len(tasks)} tasks")
    fw, mal = cidx.get("iotfw"), {cidx[c] for c in corp if c != "iotfw"}
    near_c = np.full((len(keys), len(corp)), 255, np.uint8)
    near_p = np.full(len(keys), 255, np.uint8)
    cnt = Counter()
    mf = []
    t0 = time.time()
    with ProcessPoolExecutor(jobs, initializer=_pair_init, initargs=(G, len(corp), len(PARTS), fw, mal)) as ex:
        for k, (nc, npp, c, m) in enumerate(ex.map(_pair_chunk, tasks)):
            for g, v in nc.items():
                np.minimum(near_c[g], v, out=near_c[g])
            for g, d in npp.items():
                near_p[g] = min(near_p[g], d)
            cnt.update(c)
            mf += m
            if k % 200 == 0:
                run.log(f"pairs {k}/{len(tasks)} {time.time() - t0:.0f}s")
    run.log(f"pairs done {time.time() - t0:.0f}s, {sum(cnt.values())} edges")
    return keys, corp, near_c, near_p, cnt, mf


# ---------------------------------------------------------------- 4. D-small shared code and strings
def _fn_hashes(js):
    s5 = js.get("S5") or {}
    ent, fn = set(), set()
    for f in s5.get("functions") or []:
        ins = f.get("insns") or []
        if len(ins) < MIN_INSN:
            continue
        h = hashlib.sha1("\n".join(ins).encode()).hexdigest()[:16]
        (ent if f.get("name") in ("_entry_sweep", "_start", "__start", "_entry") else fn).add(h)
    return ent, fn


def _strings(js):
    s3 = js.get("S3") or {}
    out = set()
    for blk in (s3.get("cats") or {}, (s3.get("decoded") or {}).get("cats") or {}):
        for c, v in blk.items():
            out.update(x for x in v if len(x) >= MIN_STR)
    return out


def _ds_job(args):
    corpus, i, sha = args
    js = U.load_static(sha)
    if js is None:
        return corpus, i, None
    e, f = _fn_hashes(js)
    return corpus, i, (e, f, _strings(js))


def dsmall_shared(rows, run, jobs):
    ds = U.dsmall()
    sha = {(r["corpus"], r["id"]): r["sha256"] for r in rows}
    si = {(r["corpus"], r["id"]): r["sha256"] for r in csv.DictReader(open(P.BUILD / "static_index.csv"))}
    todo = [(c, i, si.get((c, i)) or sha.get((c, i))) for c, ids in ds.items() for i in ids]
    feats = {}
    with ProcessPoolExecutor(jobs) as ex:
        for c, i, v in ex.map(_ds_job, todo, chunksize=16):
            if v is not None:
                feats[(c, i)] = v
    run.log(f"dsmall: {len(feats)}/{len(todo)} static JSON")
    fw = [k for k in feats if k[0] == "iotfw"]
    fw_e = Counter(h for k in fw for h in feats[k][0])
    fw_f = Counter(h for k in fw for h in feats[k][1])
    fw_s = Counter(s for k in fw for s in feats[k][2])
    per = []
    mal_s = Counter()
    for k, (e, f, s) in feats.items():
        if k[0] == "iotfw":
            continue
        sh = [x for x in s if x in fw_s]
        mal_s.update(sh)
        per.append({"corpus": k[0], "id": k[1], "n_entry": len(e), "entry_shared": int(any(h in fw_e for h in e)),
                    "n_fn": len(f), "fn_shared": sum(h in fw_f for h in f), "n_str": len(s), "str_shared": len(sh)})
    run.write_csv("dsmall_shared.csv.gz", per)
    summ = {}
    for c in sorted({p["corpus"] for p in per}):
        ps = [p for p in per if p["corpus"] == c]
        n = len(ps)
        summ[c] = {
            "n": n,
            "share_entry_code_in_fw": round(sum(p["entry_shared"] for p in ps) / n, 4),
            "share_with_fn_in_fw": round(sum(p["fn_shared"] > 0 for p in ps) / n, 4),
            "share_fn_shared_mean": round(float(np.mean([p["fn_shared"] / p["n_fn"] for p in ps if p["n_fn"]] or [0])), 4),
            "share_with_fn": round(sum(p["n_fn"] > 0 for p in ps) / n, 4),
            "share_str_shared_ge50": round(sum(p["n_str"] and p["str_shared"] / p["n_str"] >= 0.5 for p in ps) / n, 4),
            "share_str_shared_mean": round(float(np.mean([p["str_shared"] / p["n_str"] for p in ps if p["n_str"]] or [0])), 4),
        }
    nmal = len(per)
    top = [{"string": s[:80], "mal_df": m, "fw_df": fw_s[s]} for s, m in mal_s.most_common(40)]
    return {"per_corpus": summ, "n_fw": len(fw), "n_mal": nmal, "top_shared_strings": top}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=90)
    ap.add_argument("--tlsh", default="", help="reuse a tlsh_all.csv.gz of an old run")
    ap.add_argument("--limit", type=int, default=0, help="first N rows per corpus (smoke test)")
    ap.add_argument("--skip-dsmall", action="store_true")
    ap.add_argument("--only-dsmall", action="store_true", help="step 4 only (the TLSH steps are in another run)")
    a = ap.parse_args()
    run = U.Run("overlap", vars(a))
    rows = U.manifest()
    part_of = {k: ("evalonly" if k[0] in EVAL_ONLY else v) for k, v in U.srand().items()}
    isa_of = {(r["corpus"], r["id"]): r["isa"] for r in rows}
    corp_n = Counter(r["corpus"] for r in rows if r["corpus"] != "pcaponly")
    if a.only_dsmall:
        run.write_json("metrics.json", {"dsmall": dsmall_shared(rows, run, a.jobs)})
        run.log("done")
        return

    # 1
    if a.tlsh:
        with gzip.open(a.tlsh, "rt") as fh:
            tl = list(csv.DictReader(fh))
        run.log(f"tlsh reused from {a.tlsh}: {len(tl)}")
    else:
        tl = tlsh_table(rows, run, a.jobs, a.limit)
    run.write_csv("tlsh_all.csv.gz", tl, ["corpus", "id", "sha_bytes", "tlsh", "err"])
    if a.limit:
        corp_n = Counter(t["corpus"] for t in tl)
    tl_err = Counter(t["corpus"] for t in tl if t["err"] or not t["tlsh"] or t["tlsh"] == "TNULL")

    # 3 exact (analysed bytes)
    by_sha = defaultdict(set)
    for t in tl:
        if t["sha_bytes"]:
            by_sha[t["sha_bytes"]].add(t["corpus"])
    exact = Counter()
    for cs in by_sha.values():
        for x in cs:
            for y in cs:
                exact[(x, y)] += 1
    exact_part = Counter()
    sp = defaultdict(set)
    for t in tl:
        if t["sha_bytes"]:
            sp[t["sha_bytes"]].add(part_of.get((t["corpus"], t["id"]), "none"))
    for s, ps in sp.items():
        if len(ps) > 1:
            exact_part["+".join(sorted(ps))] += 1

    # 2
    keys, corp, near_c, near_p, cnt, mf = pair_search(tl, isa_of, part_of, run, a.jobs)
    np.savez_compressed(run.dir / "nearest.npz", near_c=near_c, near_p=near_p, corpora=np.array(corp),
                        keys=np.array([f"{c}:{i}" for c, i in keys]))
    run.write_csv("edges_mal_fw.csv.gz", ({"a": f"{keys[x][0]}:{keys[x][1]}", "b": f"{keys[y][0]}:{keys[y][1]}",
                                           "tlsh_dist": d} for x, y, d in mf), ["a", "b", "tlsh_dist"])
    run.write_csv("edge_counts.csv", ({"corpus_a": corp[ca], "part_a": PARTS[pa], "corpus_b": corp[cb],
                                       "part_b": PARTS[pb], "edges": n} for (ca, pa, cb, pb), n in sorted(cnt.items())))
    # matrix: share of corpus-A samples with >= 1 TLSH neighbour (<= T) in corpus B (B = A: another sample)
    ci = np.array([corp.index(c) for c, _ in keys])
    mat = []
    for a_i, ca in enumerate(corp):
        m = ci == a_i
        row = {"corpus": ca, "n": int(corp_n.get(ca, 0)), "n_tlsh": int(m.sum()),
               "tlsh_missing": int(tl_err.get(ca, 0))}
        for b_i, cb in enumerate(corp):
            row[f"tlsh_{cb}"] = int((near_c[m, b_i] <= T).sum())
            row[f"exact_{cb}"] = int(exact.get((ca, cb), 0)) if ca != cb else 0
        mat.append(row)
    run.write_csv("overlap.csv", mat)
    # split overlap: share of samples of (corpus, part) with a TLSH neighbour in another S-rand part
    pi = np.array([PARTS.index(part_of.get(k, "none")) for k in keys])
    srows = []
    for a_i, ca in enumerate(corp):
        for p_i, pa in enumerate(PARTS):
            m = (ci == a_i) & (pi == p_i)
            if not m.any():
                continue
            r = {"corpus": ca, "part": pa, "n": int(m.sum()), "nbr_other_part": int((near_p[m] <= T).sum())}
            # edges by other part
            for p2 in PARTS:
                r[f"edges_to_{p2}"] = sum(n for (x, y, cb, z), n in cnt.items() if
                                          ((x, y) == (a_i, p_i) and PARTS[z] == p2) or ((cb, z) == (a_i, p_i) and PARTS[y] == p2))
            srows.append(r)
    run.write_csv("split_overlap.csv", srows)
    # cross-part neighbour per (corpus, part) -> (corpus, part) of the edge (sample counts are in nearest.npz)
    mfc = Counter()
    for x, y, d in mf:
        cx, cy = keys[x][0], keys[y][0]
        mal = x if cx != "iotfw" else y
        mfc[keys[mal][0]] += 1
    mal_fw_samples = defaultdict(set)
    for x, y, d in mf:
        for k in (x, y):
            mal_fw_samples[keys[k][0]].add(k)
    met = {"threshold": T, "n_hashes": len(keys), "edges_total": int(sum(cnt.values())),
           "tlsh_missing": dict(tl_err), "exact_cross_part_sha": dict(exact_part),
           "mal_fw_edges": dict(mfc), "mal_fw_samples": {c: len(v) for c, v in mal_fw_samples.items()},
           "p0_dedup": json.load(open(P.BUILD / "build_report.json")).get("manifest", {}).get("dedup", "see p0.md §3")}
    # 4
    if not a.skip_dsmall and (U.STUDY / "dsmall.json").exists():
        met["dsmall"] = dsmall_shared(rows, run, a.jobs)
    run.write_json("metrics.json", met)
    run.log("done")


if __name__ == "__main__":
    main()
