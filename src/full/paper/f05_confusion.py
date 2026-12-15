"""F5 family confusion matrices (E7), S-rand v2 test, summed over the 5 seeds, row-normalized: F-ss (static),
F-pp (network), F-sp and F-ps (cross-view transfer). Val-chosen clf model per task."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import CLF, FULL, SRAND, jsonl, rp, save, style, val_pick, xeval_dir  # noqa: E402

CL = ["gafgyt", "mirai", "tsunami"]


def main():
    plt = style()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9cc3ef", "#257de0", "#0b3d78"])
    runs = [rp(r) for r in SRAND]
    tasks = [("F-ss@fam3", "(a) static → static"), ("F-pp@fam3", "(b) pcap → pcap"),
             ("F-sp@fam3", "(c) static → pcap fit"), ("F-ps@fam3", "(d) pcap → static fit")]
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.0))
    for ax, (t, title) in zip(axs, tasks):
        m = val_pick(runs, t, "macroF1", CLF)
        cm = np.zeros((3, 3))
        for r in runs:
            for p in jsonl(xeval_dir(str(r), "test") / "preds.jsonl.gz"):
                if p["task"] == t and p["model"] == m and p["part"] == "test" and p["y"] in CL and p["pred"] in CL:
                    cm[CL.index(p["y"]), CL.index(p["pred"])] += 1
        n = cm.sum(1, keepdims=True)
        cn = cm / np.maximum(1, n)
        ax.imshow(cn, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cn[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if cn[i, j] > 0.55 else "#191919")
        ax.set_xticks(range(3), CL, rotation=30)
        ax.set_yticks(range(3), [f"{c} ({int(n[i, 0] / len(runs))})" for i, c in enumerate(CL)] if ax is axs[0] else [])
        ax.set_title(f"{title}\n{m}", loc="left", fontsize=7)
        ax.grid(False)
        ax.set_xlabel("predicted")
    axs[0].set_ylabel("AVClass (test units per seed)")
    fig.tight_layout()
    save(fig, "f5_confusion")


if __name__ == "__main__":
    main()
