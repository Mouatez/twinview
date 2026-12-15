"""F6 (E6): (a) C2 sharing between families (Jaccard of the campaign sets); (b) family centroid cosine, static
view; (c) static vs network cluster agreement and same-campaign 1-NN, ours vs frozen jina. Source: cluster dirs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FULL, SRAND, f5m, jload, rp, save, style  # noqa: E402
from full.paper.f04_umap import cdir  # noqa: E402


def heat(ax, M, labels, title, cmap, vmin, vmax):
    ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{M[i][j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if (M[i][j] - vmin) / (vmax - vmin) > 0.6 else "#191919")
    ax.set_xticks(range(len(labels)), labels, rotation=35)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title(title, loc="left")
    ax.grid(False)


def main():
    plt = style()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9cc3ef", "#257de0", "#0b3d78"])
    d = cdir(rp(SRAND[0]))
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.4), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    c2 = jload(d / "c2_matrix.json")
    labs = [f"{f} ({c2['n_campaigns'][f]})" for f in c2["families"]]
    heat(axs[0], np.array(c2["jaccard"]), labs, "(a) shared C2 (Jaccard)", cmap, 0, 1)
    fs = jload(d / "famsim_ours_static.json")
    heat(axs[1], np.array(fs["cos"]), fs["classes"], "(b) centroid cosine, static", cmap, 0.5, 1)
    ax = axs[2]
    M = f5m("srand")
    fz = jload(d / "metrics.json")["frozen"]["agreement"]
    keys = [("ARI_static_vs_network", "ARI static vs\nnetwork clusters"), ("NMI_static_vs_network", "NMI"),
            ("same_campaign_1nn_both", "same-campaign\n1-NN, both views")]
    x = np.arange(len(keys))
    ours = [M[f"cluster/ours/agreement/{k}"]["mean"] for k, _ in keys]
    sd = [M[f"cluster/ours/agreement/{k}"]["sd"] for k, _ in keys]
    ax.bar(x - 0.2, ours, 0.38, yerr=sd, color=C["blue"], label="ours (5 seeds)", capsize=2)
    ax.bar(x + 0.2, [fz[k] for k, _ in keys], 0.38, color=C["gray"], label="frozen jina (1)")
    ax.set_xticks(x, [l for _, l in keys], fontsize=6.5)
    ax.set_ylim(0, 0.85)
    ax.set_title("(c) static vs network", loc="left")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "f6_c2_agreement")


if __name__ == "__main__":
    main()
