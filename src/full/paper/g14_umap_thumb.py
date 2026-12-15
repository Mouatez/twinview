"""G14 UMAP thumbnail for the TikZ overview: one joint 2-D UMAP (cosine, seed 0) of the shared space of the
S-rand v2 seed-0 run, test part: the paired binaries that have an active test pcap (static view, circles) and those
pcaps (network view, triangles), coloured by fam3 family; a few binary-pcap links drawn. Square, no axes. Gafgyt
dominates the paired test set, so the fit uses all other pairs and 250 random gafgyt binaries (rng 0).
Also writes g14_umap_thumb.csv (the drawn points) and g14_umap_thumb_links.csv (the drawn links)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FAM_COL, SRAND, fam3, jload, rp, units  # noqa: E402
from full.paper.tops import FAM_T, FIGS, bare, save, style  # noqa: E402

N_LINKS = 12
MAX_G = 250
UMAP_ARGS = {"n_neighbors": 50, "min_dist": 0.8, "metric": "cosine", "random_state": 0}


def main():
    plt = style()
    import umap
    run = rp(SRAND[0])
    U = units(run)
    ids_s, ids_n = jload(run / "ids_static.json"), jload(run / "ids_net.json")
    Xs, Xn = np.load(run / "emb_static.npy").astype(np.float32), np.load(run / "emb_net.npy").astype(np.float32)
    si = {u: i for i, u in enumerate(ids_s)}
    net = [(i, u) for i, u in enumerate(ids_n) if U.get(u, {}).get("part") == "test" and U[u].get("active") == 1
           and U[u].get("bin") in si]
    bins = sorted({U[u]["bin"] for _, u in net})
    fam_s = [fam3(U[b].get("family", "")) for b in bins]
    fam_n = [fam3(U[u].get("family", "") or U.get(U[u]["bin"], {}).get("family", "")) for _, u in net]
    # fit and draw: all non-gafgyt pairs + MAX_G random gafgyt binaries (gafgyt dominates the paired test set) with
    # their pcaps; points outside the 5-95 % box of the layout (a few far, small clusters) are not drawn
    rng = np.random.default_rng(0)
    bidx = {b: k for k, b in enumerate(bins)}
    gbins = [k for k, f in enumerate(fam_s) if f == "gafgyt"]
    keep_b = set(k for k, f in enumerate(fam_s) if f != "gafgyt") | set(
        rng.choice(gbins, min(MAX_G, len(gbins)), replace=False).tolist())
    kb = sorted(keep_b)
    kn = [k for k, (_, u) in enumerate(net) if bidx[U[u]["bin"]] in keep_b]
    X = np.concatenate([Xs[[si[bins[k]] for k in kb]], Xn[[net[k][0] for k in kn]]])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Y = umap.UMAP(**UMAP_ARGS).fit_transform(X)
    Ys = np.full((len(bins), 2), np.nan)
    Yn = np.full((len(net), 2), np.nan)
    Ys[kb] = Y[:len(kb)]
    Yn[kn] = Y[len(kb):]
    lo, hi = np.percentile(Y, 5, axis=0), np.percentile(Y, 95, axis=0)
    pad = 0.1 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    inbox = lambda y: bool(np.all(y >= lo) and np.all(y <= hi))  # noqa: E731
    ds = [k for k in kb if inbox(Ys[k])]
    dn = [k for k in kn if inbox(Yn[k])]
    fig, ax = plt.subplots(figsize=(1.8, 1.8))
    order = ["none", "other", "gafgyt", "tsunami", "mirai"]
    for f in order:
        ks = [k for k in ds if fam_s[k] == f]
        if ks:
            ax.scatter(Ys[ks, 0], Ys[ks, 1], s=3.5, marker="o", c=FAM_T[f], lw=0, alpha=0.85, rasterized=True)
        ks = [k for k in dn if fam_n[k] == f]
        if ks:
            ax.scatter(Yn[ks, 0], Yn[ks, 1], s=5, marker="^", c=FAM_T[f], lw=0, alpha=0.85, rasterized=True)
    links = []
    dset = set(ds)
    for f in ("gafgyt", "mirai", "tsunami"):
        cand = [k for k in dn if fam_n[k] == f and bidx[U[net[k][1]]["bin"]] in dset]
        for k in (rng.choice(cand, min(N_LINKS // 3 + 1, len(cand)), replace=False) if cand else []):
            b = bidx[U[net[k][1]]["bin"]]
            ax.plot([Ys[b, 0], Yn[k, 0]], [Ys[b, 1], Yn[k, 1]], color=C["ink"], lw=0.5, alpha=0.85)
            links.append((bins[b], net[k][1], *Ys[b], *Yn[k]))
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    bare(ax)
    fig.subplots_adjust(0, 0, 1, 1)
    FIGS.mkdir(parents=True, exist_ok=True)
    with open(FIGS / "g14_umap_thumb.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["unit", "view", "family", "x", "y"])
        for k in ds:
            w.writerow([bins[k], "static", fam_s[k], f"{Ys[k, 0]:.5f}", f"{Ys[k, 1]:.5f}"])
        for k in dn:
            w.writerow([net[k][1], "network", fam_n[k], f"{Yn[k, 0]:.5f}", f"{Yn[k, 1]:.5f}"])
    with open(FIGS / "g14_umap_thumb_links.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bin", "pcap", "x_static", "y_static", "x_net", "y_net"])
        for r in links:
            w.writerow([r[0], r[1]] + [f"{v:.5f}" for v in r[2:]])
    from collections import Counter
    save(fig, "g14_umap_thumb", {
        "shows": "joint UMAP of test binaries (circles) and their active pcaps (triangles), fam3 colours, links",
        "sources": [str(run / f) for f in ("emb_static.npy", "emb_net.npy", "ids_static.json", "ids_net.json",
                                           "units.jsonl")],
        "seed": 0, "umap": UMAP_ARGS,
        "n_static_test_pairs": len(bins), "n_network_test_active": len(net), "n_static_fit": len(kb),
        "n_network_fit": len(kn), "n_static_drawn": len(ds), "n_network_drawn": len(dn),
        "n_links": len(links), "draw_rule": f"UMAP fit on all non-gafgyt pairs + {MAX_G} random gafgyt binaries (rng 0) "
        "with their active test pcaps; points outside the 5-95 % box (+10 % pad) of the layout are not drawn",
        "families_drawn_static": dict(Counter(fam_s[k] for k in ds)),
        "families_static": dict(Counter(fam_s)), "families_network": dict(Counter(fam_n)),
        "csv": ["g14_umap_thumb.csv", "g14_umap_thumb_links.csv"],
        "colours": {k: FAM_T[k] for k in order}})


if __name__ == "__main__":
    main()
