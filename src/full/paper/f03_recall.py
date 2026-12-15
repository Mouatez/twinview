"""F3 Recall@k curves (same-ISA gallery, S-rand v2 test): s->p and p->s; ours vs frozen jina (+CCA) and handcrafted
CCA; L3 string match (leak bound) as points. Ranks from xeval preds.jsonl.gz (task R)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import (C, FULL, SRAND, X0, get, group, jsonl, metrics, rp, save, style,  # noqa: E402
                               xeval_dir)

K = np.arange(1, 51)


def ranks(run, d):
    xd = xeval_dir(str(run), "test")
    return np.array([r["score"] for r in jsonl(xd / "preds.jsonl.gz")
                     if r["task"] == "R" and r["model"] == f"{d}|same_isa" and r["part"] == "test"], float)


def curve(runs, d):
    cs = []
    for r in runs:
        rk = ranks(r, d)
        if len(rk):
            cs.append([(rk <= k).mean() for k in K])
    return np.array(cs)


def main():
    plt = style()
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.6), sharey=True)
    srcs = [("TwinView", [rp(r) for r in SRAND], C["blue"], "-"),
            ("frozen encoder + CCA", group("bl-f-srand-cca-frozen"), C["orange"], "-"),
            ("hand-made features + CCA", group("bl-f-srand-cca-hc"), C["aqua"], "-"),
            ("frozen encoder, no CCA", [rp(X0)], C["gray"], "--")]
    for ax, d, title in zip(axs, ("s2p", "p2s"), ("(a) binary → its traffic (s→p)", "(b) traffic → its binary (p→s)")):
        for lab, runs, col, ls in srcs:
            cs = curve(runs, d)
            if not len(cs):
                continue
            m = cs.mean(0)
            ax.plot(K, m, color=col, ls=ls, label=f"{lab} (n={len(cs)})")
            if len(cs) > 1:
                ax.fill_between(K, cs.min(0), cs.max(0), color=col, alpha=0.18, linewidth=0)
        M = metrics(str(rp(SRAND[0])))
        l3 = [get(M, "R", "L3", f"{d}|same_isa", k) for k in ("R@1", "R@10")]
        ax.plot([1, 10], l3, "D", color=C["red"], ms=5, label="C2 string match (leak)")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
        ax.set_xlabel("k (same-ISA gallery)")
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1)
    axs[0].set_ylabel("Recall@k")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "f3_recall")


if __name__ == "__main__":
    main()
