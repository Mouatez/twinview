"""G22 cross-view retrieval, random-split test, same-ISA gallery (paper merge of F3 and G04).
(a, b) Recall@k for binary → its traffic (s→p) and traffic → its binary (p→s): TwinView (5 seeds, band = min-max),
frozen encoder + CCA, hand-made features + CCA (5 seeds each), frozen encoder without CCA (1 run); diamonds = the C2
string match (leak) at k = 1 and 10 (seed-0 run). (c) rank of the true partner per ISA, both directions side by side
(TwinView, 5 seeds pooled): box = IQR, line = median, whiskers = 5-95 %; under each ISA the gallery size per seed
(s→p: active test pcaps of the ISA; p→s: test binaries of the ISA with an active pcap).
Source: xeval test preds.jsonl.gz (task R, model <dir>|same_isa; score = rank), units.jsonl, metrics.json (L3)."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, SRAND, X0, get, group, jsonl, metrics, rp, units, xeval_dir  # noqa: E402
from full.paper.tops import ATTACK, NETWORK, STATIC, TW, nm, panel, save, style  # noqa: E402

K = np.arange(1, 51)
SHOW = {"x86_64": "x64"}  # tick label only, so that x86_64 and mipsel do not touch
DIRS = (("s2p", "binary → traffic (s→p)"), ("p2s", "traffic → binary (p→s)"))


def ranks(run, with_isa=False):
    """dir -> ranks (and dir -> isa -> ranks) of one run."""
    xd = xeval_dir(str(run), "test")
    U = units(run) if with_isa else {}
    out, per = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for r in jsonl(xd / "preds.jsonl.gz"):
        if r["task"] != "R" or r["part"] != "test" or not r["model"].endswith("|same_isa"):
            continue
        d = r["model"].split("|")[0]
        out[d].append(r["score"])
        if with_isa:
            per[d][U.get(r["unit"], {}).get("isa", "?")].append(r["score"])
    return {d: np.array(v, float) for d, v in out.items()}, per, str(xd / "preds.jsonl.gz")


def main():
    plt = style()
    models = [(nm("ours"), [rp(r) for r in SRAND], STATIC, "-"),
              (nm("cca-frozen"), group("bl-f-srand-cca-frozen"), NETWORK, "-"),
              (nm("cca-hc"), group("bl-f-srand-cca-hc"), C["aqua"], "-"),
              (f"{nm('X0')}, no CCA", [rp(X0)], C["gray"], "--")]
    fig = plt.figure(figsize=(TW, 2.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 0.95, 1.5], left=0.075, right=0.99, top=0.9, bottom=0.37, wspace=0.28)
    axs = [fig.add_subplot(gs[i]) for i in range(3)]
    key = {"a": {}, "b": {}, "c": {}}
    srcs = []
    per_isa = {"s2p": defaultdict(list), "p2s": defaultdict(list)}
    curves = {}
    for name, runs, col, ls in models:
        cs = {"s2p": [], "p2s": []}
        for r in runs:
            rk, per, src = ranks(r, with_isa=name == nm("ours"))
            srcs.append(src)
            for d in cs:
                if len(rk.get(d, [])):
                    cs[d].append([(rk[d] <= k).mean() for k in K])
            for d in per:
                for isa, v in per[d].items():
                    per_isa[d][isa] += v
        curves[name] = (cs, col, ls, len(runs))
    for ax, (d, title), tag in zip(axs[:2], DIRS, "ab"):
        for name, (cs, col, ls, n) in curves.items():
            c = np.array(cs[d])
            if not len(c):
                continue
            ax.plot(K, c.mean(0), color=col, ls=ls, lw=1.2, label=f"{name} ({len(c)})")
            if len(c) > 1:
                ax.fill_between(K, c.min(0), c.max(0), color=col, alpha=0.18, lw=0)
            key[tag][name] = {f"R@{k}": float(c.mean(0)[k - 1]) for k in (1, 10, 50)}
        M = metrics(str(rp(SRAND[0])))
        l3 = [get(M, "R", "L3", f"{d}|same_isa", k) for k in ("R@1", "R@10")]
        ax.plot([1, 10], l3, "D", color=ATTACK, ms=3.6, label=nm("L3"))
        key[tag][nm("L3")] = {"R@1": l3[0], "R@10": l3[1]}
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
        ax.minorticks_off()
        ax.set_ylim(0, 1)
        ax.set_xlabel("k", labelpad=1)
        panel(ax, tag, title, fontsize=7)
    axs[0].set_ylabel("Recall@k", labelpad=1)
    # (c) rank per ISA
    from matplotlib.patches import Patch, Rectangle
    ax = axs[2]
    isas = sorted(set(per_isa["s2p"]) | set(per_isa["p2s"]), key=lambda i: -len(per_isa["p2s"].get(i, [])))
    ns = len(SRAND)
    for j, isa in enumerate(isas):
        for side, d, col in ((-1, "s2p", STATIC), (1, "p2s", NETWORK)):
            v = np.asarray(per_isa[d].get(isa, []), float)
            if len(v) < 3:
                continue
            x = j + side * 0.19
            p5, q1, med, q3, p95 = np.percentile(v, [5, 25, 50, 75, 95])
            ax.plot([x, x], [p5, p95], color=col, lw=0.8)
            ax.add_patch(Rectangle((x - 0.15, q1), 0.3, q3 - q1, facecolor=col, alpha=0.55, edgecolor=col, lw=0.6))
            ax.plot([x - 0.15, x + 0.15], [med, med], color=C["ink"], lw=1.2)
            key["c"].setdefault(isa, {})[d] = {"median_rank": float(med), "q1": float(q1), "q3": float(q3),
                                               "n_queries_pooled": int(len(v)), "MRR": float(np.mean(1 / v))}
        gal = (len(per_isa["p2s"].get(isa, [])) // ns, len(per_isa["s2p"].get(isa, [])) // ns)
        key["c"].setdefault(isa, {})["gallery_per_seed_s2p_p2s"] = gal
    ax.set_yscale("log")
    ax.set_yticks([1, 10, 100], ["1", "10", "100"])
    ax.set_ylim(0.8, 700)
    ax.set_xlim(-0.6, len(isas) - 0.4)
    ax.set_xticks(range(len(isas)), [f"{SHOW.get(i, i)}\n{key['c'][i]['gallery_per_seed_s2p_p2s'][0]}\n"
                                     f"{key['c'][i]['gallery_per_seed_s2p_p2s'][1]}" for i in isas], fontsize=6.5,
                  linespacing=1.0)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("rank of true partner", labelpad=0)
    panel(ax, "c", "rank per ISA", fontsize=7)
    # shared legend
    h, l_ = axs[0].get_legend_handles_labels()
    h += [Patch(facecolor="none", edgecolor="none", label=" "), Patch(facecolor=STATIC, alpha=0.55, edgecolor=STATIC, label="(c) s→p"),
          Patch(facecolor=NETWORK, alpha=0.55, edgecolor=NETWORK, label="(c) p→s")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, -0.015), handlelength=1.6,
               columnspacing=1.0, handletextpad=0.4, labelspacing=0.25)
    save(fig, "g22_retrieval", {
        "shows": "(a, b) Recall@k per direction, TwinView vs CCA baselines and the frozen encoder, C2 string match "
                 "(leak) at k = 1, 10; (c) rank of the true partner per ISA, both directions, TwinView 5 seeds pooled",
        "sources": sorted(set(srcs)), "seeds": {"TwinView": [0, 1, 2, 3, 4], "frozen encoder": [0]},
        "values": key,
        "note": "legend numbers = runs; (a, b) band = min-max over runs; (c) box = IQR, line = median, whiskers = "
                "5-95 %; ISA label: gallery size per seed s→p / p→s"})


if __name__ == "__main__":
    main()
