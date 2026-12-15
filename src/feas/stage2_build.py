"""Stage 2 inputs: one JSONL (data contract, feasibility note gpu_env.md (not released)) per serialization variant.

Static specs (one view is varied, the other view is the default "all" text):
  sS1..sS7          one static group alone, kv, budget 1024
  sall-<fmt>-<B>    S1..S7, fmt kv/json/sent, B 512/1024/2048     (sall-kv-1024 = default static text)
Network specs:
  nN1,nN3..nN6      one network group alone, kv, budget 512
  nN2raw/nN2masked/nN2scan   N2 alone with dst raw / masked (/16 nets) / scan summary
  nall-<fmt>-<B>    N1..N6 (N2 dst raw+scan), fmt kv/json/sent, B 256/512  (nall-kv-512 = default)
Probe specs (Ghidra probe binaries only): pS8 (S8 pseudo-C, kv 1024), pS5 (S5, kv 1024).

A static spec file holds the spec text as static_text and nall-kv-512 as net_text; a network spec
file holds sall-kv-1024 as static_text. embed_frozen.py --views embeds only the varied view.
Extra fields beyond the contract: isa, n_kept (non-noise packets of the run), bin_activity,
group (benign build group), family_c (C family; small families -> "other").
"active" = the run has >= 1 non-noise packet (else the network text is only "none" values).

Outputs in --out: <spec>.jsonl, meta.jsonl (all rows, no texts), specs.json, tokstats.json
(token length percentiles and per-group truncation rates, real tokenizer).

Run on the GPU server:  $PY src/feas/stage2_build.py --work $WORK --out $WORK/data/stage2 --jobs 64
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serialize as SER  # noqa: E402

STATIC_G = SER.STATIC
NET_G = SER.NETWORK
MAIN_FAMS = ("mirai", "gafgyt", "tsunami")


def specs():
    st, nt = {}, {}
    for g in STATIC_G:
        st[f"s{g}"] = {"groups": [g], "fmt": "kv", "budget": 1024}
    for f in ("kv", "json", "sent"):
        for b in (512, 1024, 2048):
            st[f"sall-{f}-{b}"] = {"groups": STATIC_G, "fmt": f, "budget": b}
    for g in NET_G:
        if g != "N2":
            nt[f"n{g}"] = {"groups": [g], "fmt": "kv", "budget": 512, "dst": "raw+scan"}
    for v in ("raw", "masked", "scan"):
        nt[f"nN2{v}"] = {"groups": ["N2"], "fmt": "kv", "budget": 512, "dst": v}
    for f in ("kv", "json", "sent"):
        for b in (256, 512):
            nt[f"nall-{f}-{b}"] = {"groups": NET_G, "fmt": f, "budget": b, "dst": "raw+scan"}
    probe = {"pS8": {"groups": ["S8"], "fmt": "kv", "budget": 1024},
             "pS5": {"groups": ["S5"], "fmt": "kv", "budget": 1024}}
    return st, nt, probe


_CNT = None


def _init():
    global _CNT
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import model as M
    _CNT = SER.Counter_(M.load_tokenizer().backend_tokenizer)


def _ser(sample, sp):
    text, meta = SER.serialize(sample, sp["groups"], sp["fmt"], None, sp["budget"], _CNT,
                               sp.get("dst", "raw+scan"), return_meta=True)
    return text, {"n": meta["n_tokens"], "need": meta["need"], "share": meta["share"]}


def job_static(args):
    path, sps, ghidra = args
    s = json.load(open(path))
    if ghidra:
        fn = [json.loads(x) for x in open(ghidra) if x.strip()][1:]
        s["S8"] = fn
    return {k: _ser(s, sp) for k, sp in sps.items()}


def job_net(args):
    path, sps = args
    s = json.load(open(path))
    return {k: _ser(s, sp) for k, sp in sps.items()}


def pct(x):
    x = np.asarray(x, dtype=float)
    return {f"p{q}": float(np.percentile(x, q)) for q in (10, 50, 90, 99)} | {"mean": float(x.mean()),
                                                                              "max": float(x.max())}


def tokstats(units, res, sps, by):
    """units: list of (unit id, stratum); res[unit][spec] = (text, meta)."""
    out = {}
    for k, sp in sps.items():
        d = {}
        strata = sorted({s for _, s in units})
        for s in ["all"] + strata:
            us = [u for u, t in units if s == "all" or t == s]
            if not us:
                continue
            m = [res[u][k][1] for u in us]
            e = {"n": len(us), "n_tokens": pct([x["n"] for x in m]), "groups": {}}
            for g in sp["groups"]:
                need = [x["need"][g] for x in m]
                trunc = [x["need"][g] > x["share"][g] for x in m]
                e["groups"][g] = {"need": pct(need), "trunc_rate": float(np.mean(trunc)),
                                  "need_gt_budget": float(np.mean([n > sp["budget"] for n in need]))}
            d[s] = e
        out[k] = {"by": by, **d}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=os.environ.get("WORK", "."))
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=64)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    sub = os.path.join(a.work, "data", "subset")
    feat = os.path.join(a.work, "data", "features")
    man = list(csv.DictReader(open(os.path.join(sub, "manifest.csv"))))
    weak = {r["hash"]: (r["weak_label"] or None) for r in csv.DictReader(open(os.path.join(sub, "weak_labels.csv")))}
    camp = {r["hash"]: (None if r["campaign"] in ("", "none") else r["campaign"])
            for r in csv.DictReader(open(os.path.join(sub, "campaigns.csv")))}
    ghd = os.path.join(feat, "ghidra_probe")
    probe = set()
    for f in os.listdir(ghd):
        if f.endswith(".jsonl"):
            lines = [x for x in open(os.path.join(ghd, f)) if x.strip()]
            if len(lines) > 1:  # at least one decompiled function
                probe.add(f[:-6])
    st, nt, pr = specs()
    json.dump({"static": st, "net": nt, "probe": pr}, open(os.path.join(a.out, "specs.json"), "w"), indent=1)

    # static texts: one job per binary (all static specs, + probe specs for probe binaries)
    sjobs = []
    for r in man:
        sps = dict(st)
        g = None
        if r["hash"] in probe:
            sps.update(pr)
            g = os.path.join(ghd, r["hash"] + ".jsonl")
        sjobs.append((os.path.join(feat, "static", r["hash"] + ".json"), sps, g))
    njobs, nrows = [], []
    for r in man:
        if r["corpus"] != "paired":
            continue
        for run, kept in zip(r["runs"].split(";"), r["runs_kept"].split(";")):
            p = os.path.join(feat, "network", f"{r['hash']}_{run}.json")
            if not os.path.exists(p):
                continue
            njobs.append((p, nt))
            nrows.append((r, run))
    with ProcessPoolExecutor(a.jobs, initializer=_init) as ex:
        sres = list(ex.map(job_static, sjobs, chunksize=8))
        nres = list(ex.map(job_net, njobs, chunksize=8))
    print(f"serialized {len(sres)} binaries, {len(nres)} runs in {time.time() - t0:.0f} s", flush=True)
    sres = {r["hash"]: x for r, x in zip(man, sres)}

    # rows (data contract + extras)
    rows = []
    for (r, run), x in zip(nrows, nres):
        nk = json.load(open(os.path.join(feat, "network", f"{r['hash']}_{run}.json")))["n_kept"]
        rows.append({"id": f"{r['md5']}_{run}", "md5": r["md5"], "sha256": r["sha256"], "corpus": "paired",
                     "split": r["split"], "arch": r["arch_group"], "isa": r["isa"], "family": None,
                     "family_c": None, "weak_family": weak.get(r["hash"]), "campaign": camp.get(r["hash"]),
                     "run_id": run, "upx": r["upx"] == "1", "active": int(nk) > 0, "n_kept": int(nk),
                     "bin_activity": r["activity"], "source": None, "group": None, "_h": r["hash"], "_n": x})
    for r in man:
        if r["corpus"] == "paired":
            continue
        corpus = "static_only" if r["corpus"] == "static" else "benign"
        fam = r["family_norm"] if corpus == "static_only" else None
        rows.append({"id": r["sha256"], "md5": r["md5"] or None, "sha256": r["sha256"], "corpus": corpus,
                     "split": r["split"], "arch": r["arch_group"], "isa": r["isa"], "family": fam,
                     "family_c": (fam if fam in MAIN_FAMS else "other") if fam else None, "weak_family": None,
                     "campaign": None, "run_id": None, "upx": r["upx"] == "1", "active": None, "n_kept": None,
                     "bin_activity": None, "source": r["source"] if corpus == "benign" else None,
                     "group": r["group"] or None, "_h": r["hash"], "_n": None})
    with open(os.path.join(a.out, "meta.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}) + "\n")

    def write(name, rs, stext, ntext):
        with open(os.path.join(a.out, name + ".jsonl"), "w") as f:
            for r in rs:
                d = {k: v for k, v in r.items() if not k.startswith("_")}
                d["static_text"] = stext(r)
                d["net_text"] = ntext(r) if r["corpus"] == "paired" else None
                f.write(json.dumps(d) + "\n")

    def_s = lambda r: sres[r["_h"]]["sall-kv-1024"][0]  # noqa: E731
    def_n = lambda r: r["_n"]["nall-kv-512"][0]  # noqa: E731
    for k in st:
        write(k, rows, lambda r, k=k: sres[r["_h"]][k][0], def_n)
    for k in nt:
        write(k, rows, def_s, lambda r, k=k: r["_n"][k][0])
    prows = [r for r in rows if r["_h"] in probe]
    for k in pr:
        write(k, prows, lambda r, k=k: sres[r["_h"]][k][0], def_n)

    # token statistics: static per binary (stratum = corpus), network per run (stratum = active/silent)
    sunits = [(r["hash"], r["corpus"]) for r in man]
    nunits = list(range(len(nres)))
    nres_d = {i: x for i, x in enumerate(nres)}
    nstrat = [(i, "active" if rows[i]["active"] else "silent") for i in nunits]
    pres = {h: sres[h] for h in probe}
    ts = {"static": tokstats(sunits, sres, st, "corpus"), "net": tokstats(nstrat, nres_d, nt, "activity"),
          "probe": tokstats([(r["hash"], r["corpus"]) for r in man if r["hash"] in probe], pres, pr, "corpus"),
          "n_probe": len(probe), "tokenizer": "jina-code-embeddings-0.5b (real), counts without the prefix"}
    json.dump(ts, open(os.path.join(a.out, "tokstats.json"), "w"), indent=1)
    print(f"wrote {len(st) + len(nt) + len(pr)} spec files, {len(rows)} rows, probe {len(probe)} binaries, "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
