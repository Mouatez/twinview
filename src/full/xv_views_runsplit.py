"""S-runsplit views (E21 leakage demo): the xv_views.py output layout, but the paired runs keep their own part.

    nix-shell nix/cpu.nix --run 'STUDY_ATOMS=$W/data/full/atoms_full python -I src/full/xv_views_runsplit.py \
        --spec docs/full/spec_v1.json --dsmall $W/data/full/set_srunsplit.json --train-only msrc --name f-srunsplit'

S-runsplit (data/build/splits/s-runsplit.json) cuts the pcap runs 70/15/15 at random, not by binary. A paired
binary therefore can have runs in two or three parts; this is the leak that E21 shows. xv_views.load_dsmall
keeps one part per binary, so this builder:
  1. loads the units with xv_views.load_units (all corpora; the non-paired corpora keep their set part);
  2. gives each run the part of the set key "paired_run" (pcap file names per part); runs outside it are dropped;
  3. writes one static copy of a paired binary per part that holds one of its runs, unit id "<sha256>#<part>"
     (field "sha256" = the real id; the text is the same for all copies); each run points to the copy of its
     own part ("bin"). So the train copy and the test copy of a binary are two units with the same text;
  4. recomputes the run positives (another train run of the same binary) on the new train runs.
Parts: train -> "train"; val -> part val, half cal; test -> part test, half test (as for a unit set with a test
part). The texts, augmented views (k = 1..K, train copies and train runs only) and hashed tokens come from the
xv_views.py worker code (same spec, masks, budget, RNG seeds by the real unit id).

Output (new dir, never reused): WORK/runs/<YYYY-MM-DD-HHMM>-xv-views-<name>/ with the xv_views.py files
(config.json, units.jsonl, split.json, texts.jsonl.gz, hash.npz, done.json, log.txt), so train_xv.py and
xeval.py read it as usual (xeval: use --no-l3, the L3 baseline reads the feature files by the real id).
split.json also lists "copies" (binaries with copies in more than one part) for the leakage report.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "feas"))
from full import paths as P  # noqa: E402
from full import xv_views as XV  # noqa: E402

HALF = {"train": "", "val": "cal", "test": "test"}


def run_parts(dsmall: str) -> dict:
    """run stem -> part from the set key paired_run ({part: {"paired_run": [<stem>.pcap, ...]}})."""
    d = json.load(open(dsmall))
    out = {}
    for p in ("train", "val", "test"):
        for fn in (d.get(p) or {}).get("paired_run") or []:
            stem = fn[:-5] if fn.endswith(".pcap") else fn
            if stem in out:
                raise SystemExit(f"run {stem} in two parts")
            out[stem] = p
    if not out:
        raise SystemExit(f"{dsmall}: no paired_run key")
    return out


def split_units(S: list, N: list, rp: dict) -> tuple[list, list, dict]:
    """Paired static units -> one copy per part of their runs; runs -> their own part. Returns (S, N, stats)."""
    from full import augment as A
    N = [dict(u) for u in N if u["unit"] in rp]
    parts_of = defaultdict(set)
    for u in N:
        u["part"] = rp[u["unit"]]
        u["half"] = HALF[u["part"]]
        parts_of[u["bin"]].add(u["part"])
    S2, ncopy = [], Counter()
    for u in S:
        if u["corpus"] != "paired":
            S2.append(u)
            continue
        ps = sorted(parts_of.get(u["unit"]) or [])
        ncopy[len(ps)] += 1
        for p in ps:  # a paired binary with no run in the map is dropped (no partner)
            S2.append({**u, "unit": f"{u['unit']}#{p}", "sha256": u["unit"], "part": p, "half": HALF[p], "nat": []})
    for u in N:
        u["bin"] = f"{u['bin']}#{u['part']}"
    tr = [u for u in N if u["part"] == "train"]
    runpos = A.RunPositives([{"md5": u["md5"], "run_id": u["unit"].split("_", 1)[1], "active": u["active"]} for u in tr])
    for u in N:
        u["runpos"] = [x for x in runpos.by.get(u["md5"], []) if x != u["unit"]] if u["part"] == "train" else []
    return S2, N, {"paired_copies_per_binary": dict(sorted(ncopy.items()))}


def _job(args):
    """xv_views._job on the real unit id, rows renamed to each copy (k > 0 only for the train copy)."""
    view, real, atoms, k_aug, seed, copies = args
    res = XV._job((view, real, atoms, k_aug, seed))
    out = []
    for c, is_train in copies:
        out += [(v, c, k, t, need, h) for v, _, k, t, need, h in res if k == 0 or is_train]
    return out


def main():
    import numpy as np
    from full.study import atoms as AT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--dsmall", required=True, help="the S-runsplit unit set (data/full/set_srunsplit.json)")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--train-only", default="", help="comma list of corpora kept only in train (e.g. msrc)")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N static units per corpus and part")
    a = ap.parse_args()
    spec = XV.load_spec(a.spec)
    run = XV.new_run(a.name)
    logf = open(run / "log.txt", "a")

    def log(*x):
        m = time.strftime("%H:%M:%S ") + " ".join(map(str, x))
        print(m, flush=True)
        logf.write(m + "\n")
        logf.flush()
    t0 = time.time()
    rp = run_parts(a.dsmall)
    S, N = XV.load_units(a.dsmall, None, None, tuple(x for x in a.train_only.split(",") if x))
    S, N, st = split_units(S, N, rp)
    if a.limit:
        S = [u for c in ("paired", "iotmal", "msrc", "iotfw") for p in ("train", "val", "test")
             for u in [x for x in S if x["corpus"] == c and x["part"] == p][:a.limit]]
        keep = {u["unit"] for u in S}
        N = [u for u in N if u["bin"] in keep]
    log(f"units: static {len(S)} network {len(N)}; {st}")
    real = lambda u: u.get("sha256", u["unit"]) if u["corpus"] == "paired" else u["unit"]  # noqa: E731
    sat = XV.static_atoms_by_unit({real(u) for u in S})
    nat = XV.net_atoms_by_unit({u["unit"] for u in N})
    S = [u for u in S if real(u) in sat]
    N = [u for u in N if u["unit"] in nat]
    tok = str(P.WORK / "hf/jina_tokenizer.json")
    cfg = {"kind": "xv-views", "variant": "runsplit", "args": vars(a), "spec": spec, "spec_path": os.path.abspath(a.spec),
           "git": XV.git_hash(), "seed": a.seed, "atoms_cache": str(AT.CACHE), "groups_sha256": None,
           "split_sha256": None, "nhash": XV.NHASH, "dsmall": os.path.abspath(a.dsmall),
           "dsmall_sha256": XV.sha_file(a.dsmall), "atoms_meta": json.load(open(AT.CACHE / "meta.json")),
           "tokenizer": tok if os.path.exists(tok) else None, "stats": st, "host": os.uname().nodename,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(cfg, open(run / "config.json", "w"), indent=1)
    with open(run / "units.jsonl", "w") as fh:
        for u in S + N:
            fh.write(json.dumps(u) + "\n")
    split, copies = {}, defaultdict(list)
    for u in S:
        p = u["part"] if u["part"] in ("train", "test") else f"val-{u['half']}"
        split.setdefault(p, {}).setdefault("static_sha256", []).append(real(u))
        if u["corpus"] == "paired":
            split[p].setdefault("paired_md5", []).append(u["md5"])
            copies[real(u)].append(u["part"])
    for u in N:
        p = u["part"] if u["part"] in ("train", "test") else f"val-{u['half']}"
        split.setdefault(p, {}).setdefault("runs", []).append(u["unit"])
    sp = {p: {k: sorted(v) for k, v in d.items()} for p, d in sorted(split.items())}
    sp["copies"] = {k: sorted(v) for k, v in sorted(copies.items()) if len(v) > 1}
    json.dump(sp, open(run / "split.json", "w"))
    log("parts", {p: {k: len(v) for k, v in d.items()} for p, d in split.items()}, "binaries in > 1 part",
        len(sp["copies"]))
    # one job per real static unit (all its copies), one per run
    by_real = defaultdict(list)
    for u in S:
        by_real[real(u)].append((u["unit"], u["part"] == "train"))
    jobs = [("static", r, sat[r], a.k if any(t for _, t in cs) else 0, a.seed, cs) for r, cs in by_real.items()]
    jobs += [("network", u["unit"], nat[u["unit"]], a.k if u["part"] == "train" else 0, a.seed, [(u["unit"], True)])
             for u in N]
    jobs.sort(key=lambda j: (j[0] == "static", -j[3]))
    indptr, indices, data = [0], [], []
    n, need_cut = Counter(), Counter()
    with gzip.open(run / "texts.jsonl.gz.part", "wt") as fh, \
            ProcessPoolExecutor(a.jobs, initializer=XV._init, initargs=(spec, tok)) as ex:
        for i, res in enumerate(ex.map(_job, jobs, chunksize=4)):
            for view, unit, k, text, need, h in res:
                fh.write(json.dumps({"view": view, "unit": unit, "k": k, "text": text, "n_need": need},
                                    ensure_ascii=False) + "\n")
                indices.extend(x for x, _ in h)
                data.extend(c for _, c in h)
                indptr.append(len(indices))
                n[(view, k > 0)] += 1
                need_cut[view] += int(need > spec[view]["budget"])
            if i % 2000 == 0:
                log(f"views {i}/{len(jobs)} {time.time() - t0:.0f}s")
    os.replace(run / "texts.jsonl.gz.part", run / "texts.jsonl.gz")
    np.savez_compressed(run / "hash.npz", indptr=np.array(indptr, np.int64), indices=np.array(indices, np.int32),
                        data=np.array(data, np.float32), nhash=XV.NHASH)
    rep = {"texts": {f"{v}|{'aug' if aug else 'base'}": c for (v, aug), c in sorted(n.items())},
           "need_over_budget": dict(need_cut), "seconds": round(time.time() - t0), **st,
           "binaries_in_several_parts": len(sp["copies"])}
    json.dump(rep, open(run / "done.json", "w"), indent=1)
    log("done", json.dumps(rep))
    print(run)


if __name__ == "__main__":
    main()
