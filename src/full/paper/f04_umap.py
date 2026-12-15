"""F4 UMAP before / after (E5): handcrafted, frozen jina, ours; static (families + iotfw sample) and network (active
runs). Source: cluster dir of f-srand-jv3-s0 (UMAP cosine, seed 0) and its metrics (silhouette, 1-NN accuracy)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FAM_COL, FULL, SRAND, fam3, jload, rp, save, style, units  # noqa: E402


def cdir(run):
    ds = sorted([d for d in run.glob("cluster*") if (d / "umap_ours_static.npy").exists()],
                key=lambda p: (len(p.name), p.name))
    return ds[-1]


def main():
    plt = style()
    run = rp(SRAND[0])
    d = cdir(run)
    M = jload(d / "metrics.json")
    U = units(run)
    fig, axs = plt.subplots(2, 3, figsize=(FULL, 4.4))
    for i, view in enumerate(("static", "network")):
        for j, src in enumerate(("handcrafted", "frozen", "ours")):
            ax = axs[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            f = d / f"umap_{src}_{view}.npy"
            title = {"handcrafted": "handcrafted features", "frozen": "frozen jina", "ours": "ours (jina + LoRA)"}[src]
            ax.set_title(f"({'abcdef'[3 * i + j]}) {title}, {view}", loc="left")
            if not f.exists():
                ax.text(0.5, 0.5, "no handcrafted\nnetwork space here\n(flow features: T3)", ha="center",
                        va="center", color=C["ink2"], fontsize=7, transform=ax.transAxes)
                continue
            Y = np.load(f)
            ids = jload(d / f"umap_{src}_{view}_ids.json")
            lab = []
            for e in ids:
                u = e["unit"] if isinstance(e, dict) else e
                r = U.get(u, e if isinstance(e, dict) else {})
                lab.append("benign" if r.get("label") == 0 or r.get("corpus") == "iotfw" else fam3(r.get("family", "")))
            lab = np.array(lab)
            for k in ("benign", "none", "other", "tsunami", "mirai", "gafgyt"):
                m = lab == k
                if m.any():
                    ax.scatter(Y[m, 0], Y[m, 1], s=1.2 if k != "tsunami" else 3, c=FAM_COL[k], linewidths=0,
                               alpha=0.7 if k in ("benign", "none", "other") else 0.9, rasterized=True,
                               label={"benign": "iotfw benign", "none": "no family", "other": "other family"}.get(k, k))
            mm = M.get(src, {}).get(view, {}).get("family", {})
            if mm:
                ax.text(0.02, 0.02, f"sil {mm.get('silhouette_cos', float('nan')):.2f}  1-NN {mm.get('knn1_acc', float('nan')):.3f}",
                        transform=ax.transAxes, fontsize=6.5, color=C["ink"])
    h, l = axs[0, 2].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, markerscale=5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "f4_umap")


if __name__ == "__main__":
    main()
