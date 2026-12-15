"""F4 cross-view CCA baselines (E25): one shared space from two separate views, written as an xeval run dir.

    nix-shell nix/cpu.nix --run 'python -I src/full/baselines/cca.py --views runs/<views f-srand> --name f-srand-cca-hc \
        --source hc [--drop tool] [--seed 0]'
    nix-shell nix/cpu.nix --run 'python -I src/full/baselines/cca.py --views runs/<views f-srand> --name f-srand-cca-frozen \
        --source emb:runs/<frozen train_xv run (X0, --frozen)>'
    then: nix-shell nix/cpu.nix --run 'python -I src/full/xeval.py runs/<date>-bl-<name>'   (all xeval tasks)

Sources:
  hc          handcrafted static features (static_feats.py cache) x flow statistics (net_feats.py cache);
              z-scored with the train-pair mean and SD (--drop tool removes the *.tool.* shortcut columns)
  emb:<run>   the emb_static / emb_net files of any train_xv run on the same units (frozen jina = X0 run;
              the plan "frozen jina + CCA" of src/feas/stage3_cca.py on the full units)
Fit (src/feas/stage2_eval.cca_fit, as stage3_cca.py): regularized CCA on the train pairs (static view of a paired
train binary, each of its active runs). PCA dim and k from an inner 80/20 split of the train binaries (seeded
shuffle; s->p MRR, grid pdim 64/128/256 x k 8/16/32/64). Every static unit and every run is projected and
L2-normalized. The views split, so no val or test unit is used in the fit.
Output: WORK/runs/<date>-bl-<name>/ in the train_xv layout (units.jsonl + split.json of the views,
emb_static.npy + ids_static.json, emb_net.npy + ids_net.json, config.json with the source, grid, chosen
pdim / k, canonical correlations, done.json). xeval.py then gives D-ss, D-sp, D-ps, F-*, R (+ L3) as for a run.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feas"))
from full.baselines import common as C  # noqa: E402
from evaluate import retrieval  # noqa: E402
from stage2_eval import cca_apply, cca_fit, cca_pre  # noqa: E402


def load_source(src: str, drop: str):
    """-> (static unit -> row, XS, run -> row, XN, info)."""
    if src == "hc":
        sp, np_ = C.CACHE / "static_hc.npz", C.CACHE / "net_flow.npz"
        si, XS, sn = C.load_cache(sp)
        ni, XN, _ = C.load_cache(np_)
        if drop == "tool":
            XS = XS[:, [i for i, n in enumerate(sn) if ".tool." not in n]]
        return si, XS, ni, XN, {"static_cache_sha256": C.sha_file(sp), "net_cache_sha256": C.sha_file(np_)}
    if src.startswith("emb:"):
        run = Path(src[4:])
        si = {u: i for i, u in enumerate(json.load(open(run / "ids_static.json")))}
        ni = {u: i for i, u in enumerate(json.load(open(run / "ids_net.json")))}
        return si, np.load(run / "emb_static.npy"), ni, np.load(run / "emb_net.npy"), \
            {"emb_run": str(run.resolve()), "emb_run_config": json.load(open(run / "config.json")).get("args")}
    raise SystemExit(f"bad --source {src}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--views", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--source", required=True, help="hc | emb:<run dir>")
    ap.add_argument("--drop", default="", help="hc: tool = drop the *.tool.* columns")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    S, N = C.load_units(a.views)
    si, XS, ni, XN, info = load_source(a.source, a.drop)
    sk = [u["unit"] for u in S if u["unit"] in si]
    nk = [u["unit"] for u in N if u["unit"] in ni]
    tr = [u for u in N if u["part"] == "train" and u["active"] == 1 and u["unit"] in ni and u["bin"] in si]
    trk = [u["bin"] for u in tr]
    Xs = XS[[si[b] for b in trk]].astype(np.float64)
    Yn = XN[[ni[u["unit"]] for u in tr]].astype(np.float64)
    if a.source == "hc":  # z-score with the train-pair statistics
        mx, sx = Xs.mean(0), Xs.std(0)
        my, sy = Yn.mean(0), Yn.std(0)
        sx[sx == 0], sy[sy == 0] = 1, 1
        zs = lambda X: (X - mx) / sx  # noqa: E731
        zn = lambda Y: (Y - my) / sy  # noqa: E731
    else:
        zs = zn = lambda X: X  # noqa: E731
    Xs, Yn = zs(Xs), zn(Yn)
    rng = np.random.default_rng(a.seed)
    tb = sorted(set(trk))
    rng.shuffle(tb)
    inner = set(tb[: int(0.2 * len(tb))])
    fit = np.array([k not in inner for k in trk])
    ib = sorted(inner)
    irr = [i for i, k in enumerate(trk) if k in inner]
    pre = cca_pre(Xs[fit], Yn[fit])
    best, grid = None, {}
    XSi = zs(XS[[si[b] for b in ib]].astype(np.float64))
    for pdim in (64, 128, 256):
        for k in (8, 16, 32, 64):
            if k > pdim:
                continue
            m = cca_fit(Xs[fit], Yn[fit], pdim, k, pre=pre)
            r = retrieval(cca_apply(m, XSi, "s"), ib, cca_apply(m, Yn[irr], "n"), [trk[i] for i in irr])
            grid[f"{pdim}/{k}"] = r["MRR"]
            if best is None or r["MRR"] > best[0]:
                best = (r["MRR"], pdim, k)
    m = cca_fit(Xs, Yn, best[1], best[2])
    run = C.new_run(a.name)
    ES = cca_apply(m, zs(XS[[si[u] for u in sk]].astype(np.float64)), "s").astype(np.float32)
    EN = cca_apply(m, zn(XN[[ni[u] for u in nk]].astype(np.float64)), "n").astype(np.float32)
    np.save(run / "emb_static.npy", ES)
    np.save(run / "emb_net.npy", EN)
    json.dump(sk, open(run / "ids_static.json", "w"))
    json.dump(nk, open(run / "ids_net.json", "w"))
    for f in ("units.jsonl", "split.json"):
        shutil.copy(Path(a.views) / f, run / f)
    cfg = {"kind": "baseline-cca", "args": vars(a), "git": C.git_hash(), "seed": a.seed,
           "views": str(Path(a.views).resolve()), "views_split_sha256": C.sha_file(Path(a.views) / "split.json"),
           "n_train_pairs": len(tr), "n_train_binaries": len(tb), "pdim": best[1], "k": best[2],
           "inner_MRR": best[0], "grid": grid, "rho_top5": [float(x) for x in m["rho"][:5]],
           "n_static": len(sk), "n_net": len(nk), "dim_in": [int(XS.shape[1]), int(XN.shape[1])], **info}
    json.dump(cfg, open(run / "config.json", "w"), indent=1)
    json.dump({"seconds": round(time.time() - t0, 1)}, open(run / "done.json", "w"))
    print(f"pdim {best[1]} k {best[2]} inner MRR {best[0]:.4f}; {len(tr)} train pairs; static {len(sk)} runs {len(nk)}")
    print(run)


if __name__ == "__main__":
    main()
