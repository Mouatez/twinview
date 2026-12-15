"""G04 split violins: rank of the true partner (log scale) per ISA, s→p (left half) and p→s (right half), same-ISA
gallery, S-rand v2 test, 5 seeds pooled. Source: xeval preds.jsonl.gz task R (score = rank of the true partner)."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, SRAND, jsonl, rp, units, xeval_dir  # noqa: E402
from full.paper.tops import NETWORK, STATIC, TW, save, style  # noqa: E402


def main():
    plt = style()
    R = {"s2p": defaultdict(list), "p2s": defaultdict(list)}
    srcs = []
    for r in SRAND:
        run = rp(r)
        U = units(run)
        d = xeval_dir(str(run), "test")
        srcs.append(str(d / "preds.jsonl.gz"))
        for rec in jsonl(d / "preds.jsonl.gz"):
            if rec["task"] != "R" or rec["part"] != "test" or not rec["model"].endswith("|same_isa"):
                continue
            dr = rec["model"].split("|")[0]
            isa = U.get(rec["unit"], {}).get("isa", "?")
            R[dr][isa].append(rec["score"])
    isas = sorted(set(R["s2p"]) | set(R["p2s"]), key=lambda i: -len(R["p2s"].get(i, [])))
    from scipy.stats import gaussian_kde
    fig, ax = plt.subplots(figsize=(TW, 2.3))
    key = {}
    for j, isa in enumerate(isas):
        for side, dr, col in ((-1, "s2p", STATIC), (1, "p2s", NETWORK)):
            v = np.asarray(R[dr].get(isa, []), float)
            if len(v) < 3:
                continue
            lv = np.log10(v)
            ys = np.linspace(0, lv.max() + 0.05, 200)
            k = gaussian_kde(lv, bw_method=0.25)(ys) if np.ptp(lv) > 0 else np.ones_like(ys)
            k = k / k.max() * 0.4
            ax.fill_betweenx(ys, j, j + side * k, color=col, alpha=0.7, lw=0)
            med = np.median(v)
            q1, q3 = np.percentile(v, [25, 75])
            ax.plot([j + side * 0.06] * 2, [np.log10(q1), np.log10(q3)], color=C["ink"], lw=1.4, solid_capstyle="butt")
            ax.plot([j + side * 0.06], [np.log10(med)], marker="o", ms=2.6, color="white", mec=C["ink"], mew=0.6)
            key.setdefault(isa, {})[dr] = {"n": int(len(v)), "median_rank": float(med), "MRR": float(np.mean(1 / v)),
                                           "R@10": float((v <= 10).mean()), "max_rank": float(v.max())}
    xl = [f"{isa}\n{len(R['s2p'].get(isa, [])) // len(SRAND)} / {len(R['p2s'].get(isa, [])) // len(SRAND)}"
          for isa in isas]
    ax.set_xticks(range(len(isas)), xl, fontsize=6.5)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_yticks([0, 1, 2, 3], ["1", "10", "100", "1000"])
    ax.set_ylim(-0.05, None)
    ax.set_ylabel("rank of the true partner")
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=STATIC, alpha=0.7, label="s→p: binary finds its traffic"),
                       Patch(color=NETWORK, alpha=0.7, label="p→s: traffic finds its binary")],
              loc="upper right", fontsize=6.5, ncol=2, bbox_to_anchor=(1, 1.13))
    ax.set_xlabel("ISA; queries per seed s→p / p→s (5 seeds pooled)", fontsize=6.5)
    fig.tight_layout()
    save(fig, "g04_violin", {
        "shows": "rank of the true partner per ISA (same-ISA gallery), random-split test, split violin s→p | p→s; dot = median, bar = IQR",
        "sources": srcs, "seeds": [0, 1, 2, 3, 4], "pooled": "5 seeds pooled", "values": key})


if __name__ == "__main__":
    main()
