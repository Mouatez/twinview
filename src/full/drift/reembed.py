"""E30 T1 (head-only update): embed all units of another views dir with the encoder of an earlier run (GPU).

    source scripts/env.sh; CUDA_VISIBLE_DEVICES=0 $PY -I src/full/drift/reembed.py --parent <t0 run> \
        --views <views dir of cut t> --name e30-t1-<cut>-s<k>

The encoder (base jina + the parent LoRA adapter, xembed.load_encoder) does not change. The output is a run dir in
the train_xv.py layout (units.jsonl + split.json of the new views, emb_*.npy + ids_*.json of the base texts k = 0,
config.json with the parent run, done.json), so xeval.py refits the downstream models (LR, kNN gallery, ...) on the
fit part of cut t. The texts are the views base texts (the same text for a unit in every views dir).
Output (new dir): runs/<YYYY-MM-DD-HHMM>-xv-<name>/ ; the adapter is not copied (config "parent_run").
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feas"))
import model as M  # noqa: E402
from full import xembed as XE  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--views", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs-dir", default=os.environ.get("RUNS", "runs"))
    ap.add_argument("--max-tokens", type=int, default=16384)
    a = ap.parse_args()
    import numpy as np
    import torch
    parent, vd = Path(a.parent).resolve(), Path(a.views).resolve()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = Path(M.new_run_dir(a.runs_dir, "xv-" + a.name))
    log = M.Tee(str(run / "log.txt"))
    for f in ("units.jsonl", "split.json"):
        shutil.copy(vd / f, run / f)
    model, tok, pa, pcfg = XE.load_encoder(parent, dev)
    args = dict(pa, views=str(vd), name=a.name)
    vcfg = json.load(open(vd / "config.json"))
    cfg = {"kind": "e30-reembed", "args": args, "git": M.git_hash(), "seed": pcfg.get("seed"), "views": str(vd),
           "views_git": vcfg.get("git"), "spec": vcfg.get("spec"), "model": M.MODEL, "revision": M.REVISION,
           "parent_run": str(parent), "parent_git": pcfg.get("git"), "parent_views": pcfg.get("views"),
           "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "host": os.uname().nodename}
    json.dump(cfg, open(run / "config.json", "w"), indent=1)
    log(f"run {run}; parent {parent}; views {vd}")
    pre = M.PREFIXES[pa.get("prefix_set", "jina")]
    units = [json.loads(x) for x in open(vd / "units.jsonl")]
    text = {}
    with gzip.open(vd / "texts.jsonl.gz", "rt") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r["k"] == 0:
                text[("s" if r["view"] == "static" else "n", r["unit"])] = r["text"]
    t0 = time.time()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    n = {}
    for v, key, pk in (("static", "s", "static"), ("net", "n", "net")):
        ids = [u["unit"] for u in units if u["view"] == ("static" if v == "static" else "network")
               and (key, u["unit"]) in text]
        seqs = [M.tokenize(tok, [pre[pk] + text[(key, u)]], pa.get("max_len", 640))[0] for u in ids]
        E = M.embed_ids(model, tok, seqs, dev, pa.get("pool", "mean"), max_tokens=a.max_tokens, fp16=dev.type == "cuda")
        np.save(run / f"emb_{v}.npy", E)
        json.dump(ids, open(run / f"ids_{v}.json", "w"))
        json.dump([len(s) for s in seqs], open(run / f"ntok_{v}.json", "w"))
        n[v] = len(ids)
        log(f"{v}: {len(ids)} units, {time.time() - t0:.0f}s")
    done = {"kind": "e30-reembed", "n_emb": n, "embed_s": round(time.time() - t0, 1), "parent_run": str(parent),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if dev.type == "cuda" else None}
    json.dump(done, open(run / "done.json", "w"), indent=1)
    log(f"done: {json.dumps(done)}")
    print(run)


if __name__ == "__main__":
    main()
