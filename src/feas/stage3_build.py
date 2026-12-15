"""Stage 3 inputs: one JSONL (data contract, feasibility note gpu_env.md (not released)) per (static spec, network spec) pair.

Spec names: <view letter><group digits>-<fmt>-<budget>, for example
  S123456-sent-512   static groups S1..S6, sentence format, budget 512 tokens
  N2346-json-512     network groups N2 (dst raw+scan), N3, N4, N6, JSON, budget 512
A pair file is <static spec>__<network spec>.jsonl. Rows, ids, splits and labels are copied from the
Stage 2 meta.jsonl (same rows, same split), so the runs of Stage 2 and Stage 3 are comparable.

Run on the GPU server:  $PY src/feas/stage3_build.py --work $WORK --stage2 $WORK/data/stage2 --out $WORK/data/stage3 \
                 --pairs S123456-sent-512__N2346-json-512,S12456-sent-512__N2346-json-512 --jobs 64
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serialize as SER  # noqa: E402

SPEC_RE = re.compile(r"^([SN])(\d+)-(kv|json|sent)-(\d+)$")


def parse_spec(name):
    m = SPEC_RE.match(name)
    if not m:
        raise SystemExit(f"bad spec name {name!r}")
    v, digits, fmt, budget = m.groups()
    return {"view": "static" if v == "S" else "net", "groups": [v + d for d in digits], "fmt": fmt,
            "budget": int(budget), "dst": "raw+scan"}


_CNT = None


def _init():
    global _CNT
    import model as M
    _CNT = SER.Counter_(M.load_tokenizer().backend_tokenizer)


def _job(args):
    path, sps = args
    s = json.load(open(path))
    out = {}
    for k, sp in sps.items():
        text, meta = SER.serialize(s, sp["groups"], sp["fmt"], None, sp["budget"], _CNT, sp["dst"], return_meta=True)
        out[k] = (text, meta["n_tokens"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=os.environ.get("WORK", "."))
    ap.add_argument("--stage2", required=True, help="dir with the Stage 2 meta.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", required=True, help="comma list of <static spec>__<network spec>")
    ap.add_argument("--jobs", type=int, default=64)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    pairs = [p.split("__") for p in a.pairs.split(",") if p]
    sspecs = {s: parse_spec(s) for s, _ in pairs}
    nspecs = {n: parse_spec(n) for _, n in pairs}
    assert all(v["view"] == "static" for v in sspecs.values()) and all(v["view"] == "net" for v in nspecs.values())
    feat = os.path.join(a.work, "data", "features")
    man = list(csv.DictReader(open(os.path.join(a.work, "data", "subset", "manifest.csv"))))
    h_of = {r["sha256"]: r["hash"] for r in man}
    meta = [json.loads(x) for x in open(os.path.join(a.stage2, "meta.jsonl")) if x.strip()]
    sh = sorted({h_of[r["sha256"]] for r in meta})
    nr = [r for r in meta if r["corpus"] == "paired"]
    sj = [(os.path.join(feat, "static", h + ".json"), sspecs) for h in sh]
    nj = [(os.path.join(feat, "network", f"{h_of[r['sha256']]}_{r['run_id']}.json"), nspecs) for r in nr]
    with ProcessPoolExecutor(a.jobs, initializer=_init) as ex:
        sres = dict(zip(sh, ex.map(_job, sj, chunksize=8)))
        nres = dict(zip([r["id"] for r in nr], ex.map(_job, nj, chunksize=8)))
    print(f"serialized {len(sres)} binaries, {len(nres)} runs in {time.time() - t0:.0f} s", flush=True)
    stats = {}
    for s, n in pairs:
        name = f"{s}__{n}"
        ns, nn = [], []
        with open(os.path.join(a.out, name + ".jsonl"), "w") as f:
            for r in meta:
                d = dict(r)
                st = sres[h_of[r["sha256"]]][s]
                d["static_text"] = st[0]
                ns.append(st[1])
                if r["corpus"] == "paired":
                    t = nres[r["id"]][n]
                    d["net_text"] = t[0]
                    nn.append(t[1])
                else:
                    d["net_text"] = None
                f.write(json.dumps(d) + "\n")
        stats[name] = {"static": sspecs[s], "net": nspecs[n], "rows": len(meta),
                       "static_tokens_max": max(ns), "net_tokens_max": max(nn)}
    with open(os.path.join(a.out, f"build-{time.strftime('%Y%m%d-%H%M%S')}.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))
    print(f"wrote {len(pairs)} files in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
