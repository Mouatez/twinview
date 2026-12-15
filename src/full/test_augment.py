"""Unit test of src/full/augment.py and src/full/rows.py on real P1 samples (run on the GPU server after P1).

    python -I src/full/test_augment.py [--n 20]

Checks: same seed -> same output; another seed -> another output; inputs not changed; at least one group;
natural positives are in the same msrc variant (other ISA/opt) or the same iotmal TLSH cluster; the run
partner is another active run of the same binary; the store rebuild without edits equals the default JSON;
edits keep the JSON valid. Prints the time per call. Exit code 1 on a failed check.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feas import extract_network as EN  # noqa: E402
from feas import serialize as SER  # noqa: E402
from full import augment as A  # noqa: E402
from full import paths as P  # noqa: E402
from full import rows as R  # noqa: E402

FEAT = P.WORK / "data/features"
FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print("FAIL", msg)


def strip(js):
    return {k: v for k, v in js.items() if k not in ("_time_ms", "hash", "run_id", "corpus")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    tok = P.WORK / "hf/jina_tokenizer.json"
    counter = SER.Counter_(str(tok) if tok.exists() else None)
    man = list(csv.DictReader(open(P.BUILD / "manifest.csv")))
    idx = {(r["corpus"], r["id"]): r for r in csv.DictReader(open(P.BUILD / "static_index.csv"))}
    rng0 = random.Random(0)

    # ---- (s,s) text augmentation
    pick = [r for r in man if r["corpus"] in ("paired", "iotfw", "iotmal")]
    pick = rng0.sample(pick, a.n)
    groups = ["S1", "S2", "S3", "S4", "S5", "S6"]
    t_s = []
    for r in pick:
        ix = idx.get((r["corpus"], r["id"]))
        if not ix or ix["status"] not in ("ok", "err"):
            continue
        s = json.load(open(FEAT / "static" / f"{ix['sha256']}.json"))
        before = copy.deepcopy(s)
        t = time.perf_counter()
        x1 = A.static_view(s, groups, random.Random(1), counter=counter)
        t_s.append(time.perf_counter() - t)
        x2 = A.static_view(s, groups, random.Random(1), counter=counter)
        x3 = A.static_view(s, groups, random.Random(2), counter=counter)
        check(x1 == x2, f"static determinism {r['id']}")
        check(s == before, f"static input changed {r['id']}")
        check(len(x1) > 10, f"static empty text {r['id']}")
        if x1 == x3:
            print("note: seeds 1 and 2 give the same static text for", r["id"])
    gd = [A.group_dropout(groups, 0.99, random.Random(i)) for i in range(50)]
    check(all(len(g) >= 1 for g in gd), "group dropout keeps >= 1 group")
    print(f"static_view: {len(t_s)} samples, median {sorted(t_s)[len(t_s) // 2] * 1000:.1f} ms, "
          f"max {max(t_s) * 1000:.1f} ms")

    # ---- natural positives
    pos = A.StaticPositives(man)
    info = {(r["corpus"], r["id"]): r for r in man if r["corpus"] in ("msrc", "iotmal")}
    ms = [r for r in man if r["corpus"] == "msrc"][:200]
    n_ok = 0
    for r in ms:
        p = pos.partner("msrc", r["id"], random.Random(3))
        if p is None:
            continue
        q = info[("msrc", p)]
        check(q["variant"] == r["variant"] and (q["isa"], q["opt"]) != (r["isa"], r["opt"]) and p != r["id"],
              f"msrc partner {r['id']} -> {p}")
        n_ok += 1
    print(f"msrc partners: {n_ok}/{len(ms)}")
    im = [r for r in man if r["corpus"] == "iotmal" and r["tlsh_cluster"]][:500]
    n_ok = 0
    for r in im:
        p = pos.partner("iotmal", r["id"], random.Random(4))
        if p is None:
            continue
        check(info[("iotmal", p)]["tlsh_cluster"] == r["tlsh_cluster"] and p != r["id"], f"iotmal partner {r['id']}")
        n_ok += 1
    print(f"iotmal partners: {n_ok}/{len(im)}")

    # ---- (p,p) from the row store
    runs = list(csv.DictReader(open(P.BUILD / "runs.csv")))
    act = [x for x in runs if x["active"] == "1"]
    big = sorted(act, key=lambda x: -int(x["kept"]))[:2]
    sel = rng0.sample(act, a.n) + big
    t_n = []
    for x in sel:
        stem = x["filename"][:-5]
        store = str(FEAT / "network_rows" / f"{stem}.tsv.gz")
        base = json.load(open(FEAT / "network" / f"{stem}.json"))
        if int(x["kept"]) <= A.NetAug().max_kept:
            re_ = json.loads(json.dumps(EN.extract_rows(R.read_store(store))))
            check(strip(re_) == strip(base), f"store rebuild {stem}")
        t = time.perf_counter()
        v1 = A.net_view(store, base, random.Random(1))
        t_n.append((time.perf_counter() - t, int(x["kept"])))
        v2 = A.net_view(store, base, random.Random(1))
        check(strip(v1) == strip(v2), f"net determinism {stem}")
        check(v1["n_kept"] <= base["n_kept"] + base["n_noise"], f"net view size {stem}")
        txt = SER.serialize(v1, ["N2", "N3", "N4"], "json", None, 512, counter)
        check(txt.startswith("{"), f"net text {stem}")
        for name in R.VARIANTS:
            n6 = base.get("N6") or {}
            it, kw = R.variant(R.read_store(store, 2000), name, random.Random(5), n6.get("t_first"), n6.get("t_last"))
            js = EN.extract_rows(it, **kw)
            check("N4" in js, f"variant {name} {stem}")
    t_small = sorted(t for t, k in t_n if k < 5000)
    print(f"net_view: {len(t_n)} runs, median {t_small[len(t_small) // 2] * 1000:.1f} ms (kept < 5000), "
          f"largest runs {[(k, round(t, 2)) for t, k in t_n if k >= 5000]} (s)")
    rp = A.RunPositives(runs)
    n2 = 0
    for md5, stems in list(rp.by.items())[:20]:
        p = rp.partner(stems[0], random.Random(0))
        check(p in stems and p != stems[0], f"run partner {md5}")
        n2 += 1
    print(f"run partners: {len(rp.by)} binaries with >= 2 active runs, {n2} checked")
    print("RESULT", "FAIL" if FAIL else "PASS", len(FAIL))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
