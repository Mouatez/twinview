"""E31 A4 network attack: add k dummy flows (chosen protocol/port, N2/N3) to a malware run, then re-extract the
network atoms and re-embed, exactly as the pipeline does (offline pcaps, nothing is run). Compares the white-box
greedy choice (the dummy-flow set that moves the pcap embedding furthest from its own binary and own-family
prototype) with E23 random dummy flows. The network view has no benign pcaps, so A4 targets family (F-ps, F-pp)
and retrieval (R p->s), not detection.

Two steps (row edits need the CPU env; embedding needs the GPU env):
  prep (CPU)  python -I src/full/adv/netattack.py prep <run dir> --prep <adv-prep> [--budgets 1,5,10,20,50]
              [--cfgs 4] [--limit N] -> <run>/adv-A4/cache (xembed direct list): base + per budget k, `cfgs`
              candidate variants (seeds) for greedy + one random variant.
  embed (GPU) source scripts/env.sh; CUDA_VISIBLE_DEVICES=<g> $PY -I src/full/xembed.py embed <run>/adv-A4/emb \
              is not used; instead reuse: python -I src/full/adv/netattack.py embed <run>/adv-A4 (loads score1)
  score (CPU/GPU) python -I src/full/adv/netattack.py score <run> --a4 <run>/adv-A4 -> metrics.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feas"))
from full import paths as P  # noqa: E402

FAM3 = ("gafgyt", "mirai", "tsunami")
ROWS = P.WORK / "data/features/network_rows"
NET = P.WORK / "data/features/network"


def cmd_prep(a):
    import csv  # noqa: F401
    from full.robust import netvar as NV
    from full import rows as R  # noqa: F401
    run = Path(a.run).resolve()
    out = Path(a.out or run / "adv-A4")
    (out / "cache").mkdir(parents=True, exist_ok=True)
    nt = json.load(open(Path(a.prep) / "net_targets.json"))[: (a.limit or 10 ** 9)]
    budgets = [int(x) for x in a.budgets.split(",")]
    meta, rows_out = {}, []
    t0 = time.time()
    for i, tg in enumerate(nt):
        stem = tg["unit"]
        try:
            base = json.load(open(NET / f"{stem}.json"))
            store = list(R.read_store(str(ROWS / f"{stem}.tsv.gz")))
        except (OSError, ValueError):
            continue
        variants = ["base"] + [f"dummy{k}" for k in budgets]
        # greedy candidates = several seeds per dummy budget; random = one fixed seed
        for v in variants:
            for ci in range(a.cfgs if v != "base" else 1):
                name = v if v == "base" else f"{v}#c{ci}"
                try:
                    js = NV.variant_js(stem, v, 1000 + ci, "store", base, store)
                    unit = f"{stem}@{name}"
                    rows_out.append(json.dumps({"unit": unit, "corpus": "paired", "n_kept": js.get("n_kept", 0),
                                                "atoms": NV.atoms_of(js)}, ensure_ascii=False))
                    meta[unit] = {"stem": stem, "bin": tg["bin"], "variant": name, "budget": 0 if v == "base" else int(v[5:]),
                                  "cfg": ci, "family": tg["family"], "isa": tg["isa"]}
                except Exception:  # noqa: BLE001
                    pass
        if i % 50 == 0:
            print(f"prep {i}/{len(nt)} ({time.time() - t0:.0f}s)", flush=True)
    with gzip.open(out / "cache" / "network.jsonl.gz", "wt") as fh:
        fh.write("\n".join(rows_out) + "\n")
    json.dump({"made": time.strftime("%Y-%m-%dT%H:%M:%S"), "atoms": NV.SPEC_ATOMS}, open(out / "cache" / "meta.json", "w"))
    json.dump({"network": [json.loads(r)["unit"] for r in rows_out], "meta": meta}, open(out / "units.json", "w"))
    json.dump({"kind": "a4-prep", "run": str(run), "n_targets": len(nt), "budgets": budgets, "cfgs": a.cfgs},
              open(out / "config.json", "w"), indent=1)
    print(json.dumps({"variants": len(rows_out), "targets": len(nt)}))


def cmd_embed(a):
    """Embed the A4 cache pcaps with the run encoder (GPU), via score1.Scorer (network view)."""
    import numpy as np
    from full.adv.score1 import Scorer
    a4 = Path(a.a4).resolve()
    sc = Scorer(a.run, a.spec)
    U = json.load(open(a4 / "units.json"))
    atoms = {}
    with gzip.open(a4 / "cache" / "network.jsonl.gz", "rt") as fh:
        for ln in fh:
            if ln.strip():
                d = json.loads(ln)
                atoms[d["unit"]] = d["atoms"]
    ids = [u for u in U["network"] if u in atoms]
    texts = [sc.text(atoms[u], "network") for u in ids]
    E = sc.embed_texts(texts, "network")
    np.save(a4 / "emb_net.npy", E)
    json.dump(ids, open(a4 / "ids_net.json", "w"))
    print("embedded", len(ids))


def cmd_score(a):
    import numpy as np
    from full.adv.score1 import Scorer
    from feas.evaluate import retrieval
    a4 = Path(a.a4).resolve()
    sc = Scorer(a.run, a.spec)
    U = json.load(open(a4 / "units.json"))
    meta = U["meta"]
    E = np.load(a4 / "emb_net.npy")
    emb = {u: E[i] for i, u in enumerate(json.load(open(a4 / "ids_net.json")))}
    # own-binary static embedding and own-family prototype from the run
    proto = sc.proto
    bin_emb = sc.R.ES
    by_stem = defaultdict(lambda: defaultdict(list))  # stem -> budget -> [(cfg, unit)]
    base_u = {}
    for u, m in meta.items():
        if u not in emb:
            continue
        if m["variant"] == "base":
            base_u[m["stem"]] = u
        else:
            by_stem[m["stem"]][m["budget"]].append((m["cfg"], u))
    budgets = sorted({m["budget"] for m in meta.values() if m["budget"] > 0})
    res = {b: {"greedy_famflip_ps": [], "random_famflip_ps": [], "greedy_cosdrop": [], "random_cosdrop": [],
               "base_famflip_ps": []} for b in budgets}
    # gallery for F-ps (static fit malware) and retrieval (test paired static of the run)
    for stem, bud in by_stem.items():
        m0 = meta[base_u.get(stem, "")] if stem in base_u else None
        if m0 is None:
            continue
        fam = m0["family"]
        bstat = bin_emb.get(m0["bin"])
        z_base = emb[base_u[stem]]
        base_pred = sc.family_knn(z_base, "static")[0]  # F-ps: pcap -> static gallery
        for b, cfgs in bud.items():
            # greedy: candidate that moves furthest from own binary (and own-family proto)
            def dist(u):
                z = emb[u]
                d = 1 - float(z @ bstat) if bstat is not None else 0.0
                if fam in proto:
                    d += 1 - float(z @ proto[fam])
                return d
            cand = [u for _, u in cfgs]
            gu = max(cand, key=dist)
            ru = random.Random(f"{stem}:{b}").choice(cand)
            for key, u in (("greedy", gu), ("random", ru)):
                pred = sc.family_knn(emb[u], "static")[0]
                res[b][f"{key}_famflip_ps"].append(int(pred != fam))
                res[b][f"{key}_cosdrop"].append(dist(u))
            res[b]["base_famflip_ps"].append(int(base_pred != fam))
    out = {"kind": "a4-score", "run": str(a.run), "budgets": budgets, "per_budget": {}}
    for b in budgets:
        d = res[b]
        out["per_budget"][b] = {k: round(float(np.mean(v)), 4) if v else None for k, v in d.items()}
        out["per_budget"][b]["n"] = len(d["greedy_famflip_ps"])
    # express as ASR_g2 style (family flip rate) for the aggregator
    out["asr_g2"] = {str(b): out["per_budget"][b]["greedy_famflip_ps"] for b in budgets}
    out["asr_g1"] = {str(b): None for b in budgets}  # no detection in the network view
    out["budget"] = max(budgets) if budgets else None
    out["random_asr_g2"] = {str(b): out["per_budget"][b]["random_famflip_ps"] for b in budgets}
    json.dump(out, open(a4 / "metrics.json", "w"), indent=1)
    print(json.dumps({b: out["per_budget"][b] for b in budgets}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("run")
    p.add_argument("--prep", required=True)
    p.add_argument("--budgets", default="1,5,10,20,50")
    p.add_argument("--cfgs", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default=None)
    for name in ("embed", "score"):
        q = sub.add_parser(name)
        q.add_argument("run")
        q.add_argument("--a4", required=True)
        q.add_argument("--spec", default=str(P.REPO / "docs/full/spec_v1.json"))
    q = sub.add_parser("run")  # embed then score (GPU)
    q.add_argument("run")
    q.add_argument("--a4", required=True)
    q.add_argument("--spec", default=str(P.REPO / "docs/full/spec_v1.json"))
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_embed(a)
        cmd_score(a)
    else:
        {"prep": cmd_prep, "embed": cmd_embed, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
