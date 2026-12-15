"""G16 UMAP before / after (E5), paper replacement of F4: rows static / network; columns hand-made features, frozen
jina, ours. Stored 2-D UMAPs (cosine, seed 0) of the cluster dir of the S-rand v2 seed-0 run (test part; static =
malware + iotfw sample, network = active pcaps) with their silhouette (family, cosine) and 1-NN family accuracy.
There is no hand-made network space in the cluster pass; that panel shows the network side of the hand-made
static x flow CCA baseline (bl-f-srand-cca-hc-s0, the same test pcaps), with a UMAP (cosine, seed 0) and the two
scores computed here the same way (fam3 units, cosine)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, SRAND, fam3, group, jload, rp, units  # noqa: E402
from full.paper.tops import BENIGN_L, FAM_T, TW, bare, save, style  # noqa: E402

UNL = "#707070"  # other / no family: darker than the benign grey
TITLE = {"handcrafted": "hand-made features", "frozen": "frozen encoder", "ours": "TwinView"}


def cdir(run):
    ds = sorted([d for d in run.glob("cluster*") if (d / "umap_ours_static.npy").exists()],
                key=lambda p: (len(p.name), p.name))
    return ds[-1]


def label_of(e, U):
    u = e["unit"] if isinstance(e, dict) else e
    r = U.get(u, e if isinstance(e, dict) else {})
    if r.get("label") == 0 or r.get("corpus") == "iotfw":
        return "benign"
    f = fam3(r.get("family", "") or (e.get("family", "") if isinstance(e, dict) else ""))
    return f


def scores(X, lab):
    from sklearn.metrics import silhouette_score
    m = np.isin(lab, ["gafgyt", "mirai", "tsunami"])
    Z = X[m] / np.linalg.norm(X[m], axis=1, keepdims=True)
    y = lab[m]
    S = Z @ Z.T
    np.fill_diagonal(S, -np.inf)
    nn1 = float((y[S.argmax(1)] == y).mean())
    return float(silhouette_score(Z, y, metric="cosine")), nn1, int(m.sum())


def cca_net(ids, U):
    """UMAP of the hand-made CCA baseline's network embeddings on the ids of the ours network UMAP."""
    runs = group("bl-f-srand-cca-hc", range(1))
    if not runs:
        return None
    r = runs[0]
    idn = {u: i for i, u in enumerate(jload(r / "ids_net.json"))}
    keep = [k for k, e in enumerate(ids) if (e["unit"] if isinstance(e, dict) else e) in idn]
    X = np.load(r / "emb_net.npy").astype(np.float32)[[idn[(ids[k]["unit"] if isinstance(ids[k], dict) else ids[k])]
                                                       for k in keep]]
    import umap
    Y = umap.UMAP(metric="cosine", random_state=0).fit_transform(X / np.linalg.norm(X, axis=1, keepdims=True))
    lab = np.array([label_of(ids[k], U) for k in keep])
    sil, nn1, n = scores(X, lab)
    return Y, lab, sil, nn1, n, r.name


def main():
    plt = style()
    run = rp(SRAND[0])
    d = cdir(run)
    M = jload(d / "metrics.json")
    U = units(run)
    fig, axs = plt.subplots(2, 3, figsize=(TW, 3.85))
    key = {}
    for i, view in enumerate(("static", "network")):
        for j, src in enumerate(("handcrafted", "frozen", "ours")):
            ax = axs[i, j]
            bare(ax)
            f = d / f"umap_{src}_{view}.npy"
            tag = "abcdef"[3 * i + j]
            note = ""
            if f.exists():
                Y = np.load(f)
                lab = np.array([label_of(e, U) for e in jload(d / f"umap_{src}_{view}_ids.json")])
                mm = M.get(src, {}).get(view, {}).get("family", {})
                sil, nn1, n = mm.get("silhouette_cos"), mm.get("knn1_acc"), mm.get("n")
                title = f"({tag}) {TITLE[src]}"
            else:
                ids = jload(d / f"umap_ours_{view}_ids.json")
                res = cca_net(ids, U) if view == "network" and src == "handcrafted" else None
                if res is None:
                    ax.text(0.5, 0.5, "no hand-made\nnetwork space", ha="center", va="center", fontsize=6.5,
                            color=C["ink2"], transform=ax.transAxes)
                    ax.set_title(f"({tag}) {TITLE[src]}", loc="left", fontsize=7)
                    continue
                Y, lab, sil, nn1, n, bl = res
                title = f"({tag}) hand-made features + CCA"
                note = f"*{bl}, scores computed here"
            for k in ("benign", "none", "other", "gafgyt", "mirai", "tsunami"):
                m = lab == k
                if not m.any():
                    continue
                big = k in ("gafgyt", "mirai", "tsunami")
                ax.scatter(Y[m, 0], Y[m, 1], s=((4 if k == "tsunami" else 1.6) if big else 0.7) * (2.2 if view == "network" else 1),
                           c=BENIGN_L if k == "benign" else UNL if k in ("none", "other") else FAM_T[k], lw=0, alpha=0.85 if big else 0.45,
                           rasterized=True, zorder=2 if big else 1)
            ax.set_title(title, loc="left", fontsize=7)
            ax.text(0.02, 0.02, f"silhouette {sil:.2f}, 1-NN {nn1:.3f}", transform=ax.transAxes, fontsize=6.5,
                    color=C["ink"], bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 0.5}, zorder=5)
            key[f"{view}/{src}"] = {"silhouette_cos_family": sil, "knn1_acc_family": nn1, "n_family": n,
                                    "n_points": int(len(Y)), "counts": {k: int((lab == k).sum()) for k in set(lab)},
                                    **({"note": note} if note else {})}
    for a, t in ((axs[0, 0], "static view"), (axs[1, 0], "network view")):
        a.text(-0.06, 0.5, t, transform=a.transAxes, rotation=90, ha="center", va="center", fontsize=7)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", lw=0, ms=4, color=FAM_T[k], label=k) for k in ("gafgyt", "mirai", "tsunami")]
    h += [Line2D([], [], marker="o", lw=0, ms=4, color=UNL, label="other / no family"),
          Line2D([], [], marker="o", lw=0, ms=4, color=BENIGN_L, mec=C["gray"], mew=0.3, label="firmware benign (static)")]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.5, 0.0), handletextpad=0.2,
               columnspacing=1.0)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.95, bottom=0.1, wspace=0.04, hspace=0.12)
    save(fig, "g16_umap", {
        "shows": "UMAP of hand-made, frozen-encoder and TwinView spaces, static and network view, random-split test, seed-0 run",
        "sources": [str(d / "umap_*_{static,network}.npy"), str(d / "metrics.json"), str(run / "units.jsonl"),
                    "runs/*-bl-f-srand-cca-hc-s0/emb_net.npy (panel d)"],
        "seed": 0, "values": key,
        "note": "iotfw benign drawn underneath in light grey; other/none in dark grey"})


if __name__ == "__main__":
    main()
