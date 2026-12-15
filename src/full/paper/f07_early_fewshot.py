"""F7: (a) early detection (E8): metrics vs the first N kept packets; (b) vs the first T seconds; (c) few-shot (E13)
macro-F1 vs shots per family. Sources: runs/<F5AGG>/robust_net-srand.json, f5_f-srand-jv3.json (5 seeds)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FULL, f5m, robust, save, style  # noqa: E402

MET = [("F-pp", "F-pp (pcap → pcap)", C["blue"]), ("F-sp", "F-sp (static → pcap)", C["orange"]),
       ("p2s_isa_MRR", "R p→s MRR", C["aqua"])]


def series(R, keys, met):
    m = np.array([R[k][met]["mean"] if k in R and R[k].get(met) else np.nan for k in keys])
    s = np.array([R[k][met]["sd"] if k in R and R[k].get(met) else np.nan for k in keys])
    return m, s


def main():
    plt = style()
    R = robust("net-srand")
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.5))
    for ax, keys, xs, xl, title in (
            (axs[0], ["n1", "n3", "n5", "n10", "n20", "base"], [1, 3, 5, 10, 20, 40], "first N kept packets (40 = all)",
             "(a) early detection: packets"),
            (axs[1], ["t5", "t10", "t30", "t60", "base"], [5, 10, 30, 60, 120], "first T seconds (120 = all)",
             "(b) early detection: time")):
        for met, lab, col in MET:
            m, s = series(R, keys, met)
            ax.errorbar(xs, m, yerr=s, color=col, marker="o", ms=3, capsize=2, label=lab)
        ax.set_xscale("log")
        ax.set_xticks(xs, [str(x) if k != "base" else "all" for x, k in zip(xs, keys)])
        ax.set_xlabel(xl)
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left")
    axs[0].set_ylabel("test value (5 seeds)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.36, -0.02), fontsize=6)
    M = f5m("srand")
    shots = [1, 5, 10, 50]
    for (t, lab), col in zip((("F-ss", "F-ss"), ("F-pp", "F-pp"), ("F-sp", "F-sp"), ("F-ps", "F-ps")),
                             (C["blue"], C["orange"], C["aqua"], C["violet"])):
        m = [M.get(f"E13/{t}/n{k}/lr/mean", {}).get("mean", np.nan) for k in shots]
        s = [M.get(f"E13/{t}/n{k}/lr/mean", {}).get("sd", np.nan) for k in shots]
        axs[2].errorbar(shots, m, yerr=s, marker="o", ms=3, capsize=2, color=col, label=lab)
    axs[2].set_xscale("log")
    axs[2].set_xticks(shots, [str(k) for k in shots])
    axs[2].set_xlabel("labelled samples per family")
    axs[2].set_ylabel("family macro-F1")
    axs[2].set_ylim(0.5, 1)
    axs[2].set_title("(c) few-shot attribution", loc="left")
    axs[2].legend(loc="lower right", ncol=2, fontsize=6)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "f7_early_fewshot")


if __name__ == "__main__":
    main()
