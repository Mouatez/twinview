"""F9 ablation bars (E3, E26, RQ1 confirm): Δ vs the full model (test, val-chosen models), mean ± SD over seeds.
Same data as T6 (t06_ablation.build)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FULL, save, style  # noqa: E402
from full.paper.t06_ablation import build  # noqa: E402

PANELS = [("D-ps F1", "(a) D-ps F1"), ("F-ps", "(b) F-ps fam3"), ("F-sp", "(c) F-sp fam3"), ("R p→s", "(d) R p→s MRR")]


def main():
    plt = style()
    data = build()
    ref = data["full jina v3"]["cols"]
    labels = [k for k in data if k != "full jina v3"]
    y = np.arange(len(labels))[::-1]
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 3.6), sharey=True)
    for ax, (col, title) in zip(axs, PANELS):
        r0, s0 = ref[col][0], ref[col][1] or 0
        dm = np.array([data[k]["cols"][col][0] - r0 if data[k]["cols"][col][0] is not None else np.nan for k in labels])
        sd = np.array([data[k]["cols"][col][1] or 0 for k in labels])
        cols = [C["blue"] if data[k]["n"] >= 3 else C["gray"] for k in labels]
        ax.barh(y, dm, xerr=sd, color=cols, height=0.65, error_kw={"lw": 0.8, "capsize": 1.5})
        ax.axvspan(-2 * s0, 2 * s0, color=C["light"], alpha=0.6, lw=0)
        ax.axvline(0, color=C["ink2"], lw=0.6)
        ax.set_title(title, loc="left", fontsize=7)
        ax.set_xlabel(f"Δ vs full ({r0:.3f})")
        ax.grid(axis="y", visible=False)
        lo = np.nanmin(dm - sd)
        ax.set_xlim(min(-0.05, lo * 1.08), max(0.05, np.nanmax(dm + sd) * 1.15))
    axs[0].set_yticks(y, [f"{k} ({data[k]['n']})" for k in labels], fontsize=6.5)
    fig.text(0.01, 0.005, "blue: 3 seeds; gray: 1 run; band: ±2 SD of the full model (5 seeds)", fontsize=6,
             color=C["ink2"])
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save(fig, "f9_ablation")


if __name__ == "__main__":
    main()
