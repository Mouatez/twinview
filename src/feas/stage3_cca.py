"""Frozen + CCA baseline as a run dir: evaluate.py and compare.py then treat it like a trained run.

Reads a frozen run dir (embed_frozen.py, both views). Fits the regularized CCA of Stage 2
(stage2_eval.cca_fit) on the train pairs (static of the binary, each active run). PCA dim and k come from
an inner 80/20 split of the train binaries (s->n MRR, same grid as Stage 2). Writes a NEW run dir with
the CCA-projected, L2-normalized embeddings of all binaries and all runs, plus config.json (source run,
chosen pdim / k, canonical correlations), split.json, meta.jsonl, ids, done.json.

Run:  $PY src/feas/stage3_cca.py --src $RUNS/<date>-s3-frozen-last --runs-dir $RUNS --name s3-frozen-last-cca
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402
from evaluate import retrieval  # noqa: E402
from stage2_eval import cca_apply, cca_fit, cca_pre  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--runs-dir", default=os.environ.get("RUNS", "runs"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    meta = [json.loads(x) for x in open(os.path.join(a.src, "meta.jsonl")) if x.strip()]
    row = {r["id"]: r for r in meta}
    S = np.load(os.path.join(a.src, "emb_static.npy"))
    N = np.load(os.path.join(a.src, "emb_net.npy"))
    sk = json.load(open(os.path.join(a.src, "ids_static.json")))
    nk = json.load(open(os.path.join(a.src, "ids_net.json")))
    si = {k: i for i, k in enumerate(sk)}
    tr = [j for j, i in enumerate(nk) if row[i]["split"] == "train" and row[i]["corpus"] == "paired"
          and row[i].get("active")]
    trk = [M.binary_key(row[nk[j]]) for j in tr]
    Xs, Yn = S[[si[k] for k in trk]], N[tr]
    rng = np.random.default_rng(a.seed)
    tb = sorted(set(trk))
    rng.shuffle(tb)
    inner = set(tb[: int(0.2 * len(tb))])
    fit = np.array([k not in inner for k in trk])
    ib = sorted(inner)
    irr = [j for j, k in zip(tr, trk) if k in inner]
    irk = [k for k in trk if k in inner]
    pre = cca_pre(Xs[fit], Yn[fit])
    best, grid = None, {}
    for pdim in (64, 128, 256):
        for k in (8, 16, 32, 64):
            if k > pdim:
                continue
            m = cca_fit(Xs[fit], Yn[fit], pdim, k, pre=pre)
            r = retrieval(cca_apply(m, S[[si[x] for x in ib]], "s"), ib, cca_apply(m, N[irr], "n"), irk)
            grid[f"{pdim}/{k}"] = r["MRR"]
            if best is None or r["MRR"] > best[0]:
                best = (r["MRR"], pdim, k)
    m = cca_fit(Xs, Yn, best[1], best[2])
    run = M.new_run_dir(a.runs_dir, a.name)
    np.save(os.path.join(run, "emb_static.npy"), cca_apply(m, S, "s").astype(np.float32))
    np.save(os.path.join(run, "emb_net.npy"), cca_apply(m, N, "n").astype(np.float32))
    for f in ("ids_static.json", "ids_net.json", "meta.jsonl", "split.json"):
        shutil.copy(os.path.join(a.src, f), os.path.join(run, f))
    cfg = {"kind": "cca", "src": os.path.abspath(a.src), "git": M.git_hash(), "seed": a.seed,
           "n_train_pairs": len(tr), "pdim": best[1], "k": best[2], "inner_MRR": best[0], "grid": grid,
           "rho_top5": [float(x) for x in m["rho"][:5]],
           "src_config": json.load(open(os.path.join(a.src, "config.json")))}
    json.dump(cfg, open(os.path.join(run, "config.json"), "w"), indent=1)
    json.dump({"runtime_s": round(time.time() - t0, 1)}, open(os.path.join(run, "done.json"), "w"))
    print(f"pdim {best[1]} k {best[2]} inner MRR {best[0]:.3f}; {len(tr)} train pairs")
    print(run)


if __name__ == "__main__":
    main()
