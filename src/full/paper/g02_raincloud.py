"""G02 raincloud: cosine of the true pair (binary, its own pcap) vs the hardest negative in the same-ISA test
gallery, for ours, frozen jina (X0) and the leaky model (no masks). Stored test embeddings of S-rand v2 (seed 0 run
of each model; the sidecar has the medians of all seeds).

s→p: query = a paired test binary with >= 1 active test pcap; true = max cosine to its own pcaps; hardest negative =
max cosine to the pcaps of other binaries of the same ISA. p→s: query = an active test pcap; true = cosine to its
binary; hardest negative = max cosine to the other same-ISA test binaries that have pcaps."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, SRAND, X0, group, jload, rp, units  # noqa: E402
from full.paper.tops import BENIGN, NETWORK, STATIC, TW, nm, panel, save, style  # noqa: E402


def pair_cos(run):
    U = units(run)
    ids_s, ids_n = jload(run / "ids_static.json"), jload(run / "ids_net.json")
    Xs, Xn = np.load(run / "emb_static.npy").astype(np.float32), np.load(run / "emb_net.npy").astype(np.float32)
    si = {u: i for i, u in enumerate(ids_s)}
    net = [(i, U[u]) for i, u in enumerate(ids_n) if U.get(u, {}).get("part") == "test" and U[u].get("active") == 1
           and U[u].get("bin") in si]
    bins = sorted({u["bin"] for _, u in net})
    bisa = {b: U[b]["isa"] for b in bins}
    S = Xs[[si[b] for b in bins]]
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    N = Xn[[i for i, _ in net]]
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    bidx = {b: k for k, b in enumerate(bins)}
    nb = np.array([bidx[u["bin"]] for _, u in net])
    nisa = np.array([u["isa"] for _, u in net])
    sisa = np.array([bisa[b] for b in bins])
    sim = N @ S.T  # pcaps x binaries
    out = {"p2s": ([], []), "s2p": ([], [])}
    for k in range(len(net)):
        same = sisa == nisa[k]
        own = nb[k]
        cand = same.copy()
        cand[own] = False
        if not cand.any():
            continue
        out["p2s"][0].append(sim[k, own])
        out["p2s"][1].append(sim[k, cand].max())
    by_bin = defaultdict(list)
    for k, b in enumerate(nb):
        by_bin[b].append(k)
    for b in range(len(bins)):
        same = nisa == sisa[b]
        mine = np.zeros(len(net), bool)
        mine[by_bin[b]] = True
        cand = same & ~mine
        if not cand.any():
            continue
        out["s2p"][0].append(sim[mine, b].max())
        out["s2p"][1].append(sim[cand, b].max())
    return {k: (np.array(a), np.array(b)) for k, (a, b) in out.items()}


def half_violin(ax, data, y, col, h=0.32):
    from scipy.stats import gaussian_kde
    xs = np.linspace(0.3, 1.0, 400)
    k = gaussian_kde(data, bw_method=0.2)(xs)
    k = k / k.max() * h
    ax.fill_between(xs, y, y + k, color=col, alpha=0.55, lw=0)
    ax.plot(xs, y + k, color=col, lw=0.6)


def main():
    plt = style()
    models = [(nm("ours"), [rp(r) for r in SRAND], STATIC), (nm("X0"), [rp(X0)], C["gray"]),
              ("no shortcut\nmasks (leaky)", group("xv-f-srand-leaky", range(3)), C["violet"])]
    res, allseeds = {}, {}
    for name, runs, _ in models:
        res[name] = pair_cos(runs[0])
        allseeds[name.replace("\n", " ")] = {}
        for r in runs:
            pc = res[name] if r == runs[0] else pair_cos(r)
            allseeds[name.replace("\n", " ")][r.name] = {d: {"median_true": float(np.median(pc[d][0])), "median_hneg": float(np.median(pc[d][1])),
                                          "share_true_gt_hneg": float((pc[d][0] > pc[d][1]).mean()), "n": len(pc[d][0])}
                                      for d in pc}
    fig, axs = plt.subplots(1, 2, figsize=(TW, 2.55), sharey=True)
    rng = np.random.default_rng(0)
    key = {}
    for ax, d, title in zip(axs, ("s2p", "p2s"), ("binary → its traffic (s→p)", "traffic → its binary (p→s)")):
        yt = []
        for j, (name, runs, mcol) in enumerate(models):
            t, hn = res[name][d]
            for k, (vals, col, lab) in enumerate(((t, STATIC if d == "s2p" else NETWORK, "true pair"),
                                                  (hn, BENIGN, "hardest negative"))):
                y0 = (len(models) - 1 - j) * 1.0 + (0.45 if k == 0 else 0.0)
                half_violin(ax, vals, y0 + 0.07, col)
                q1, med, q3 = np.percentile(vals, [25, 50, 75])
                ax.plot([q1, q3], [y0 + 0.03, y0 + 0.03], color=C["ink"], lw=1.6, solid_capstyle="butt")
                ax.plot([med], [y0 + 0.03], marker="|", color="white", ms=4, mew=1.2)
                sub = vals if len(vals) <= 600 else rng.choice(vals, 600, replace=False)
                ax.scatter(sub, y0 - 0.06 + rng.uniform(-0.05, 0.05, len(sub)), s=0.6, color=col, alpha=0.5,
                           lw=0, rasterized=True)
            share = float((t > hn).mean())
            yt.append(((len(models) - 1 - j) + 0.25, name))
            ax.text(0.405, (len(models) - 1 - j) + 0.8, f"P = {share:.2f}", fontsize=6.5, ha="left", va="center",
                    color=C["ink"], fontweight="bold")
            key.setdefault(d, {})[name.replace("\n", " ")] = {"median_true": float(np.median(t)), "median_hneg": float(np.median(hn)),
                                           "share_true_gt_hneg": share, "n": len(t)}
        ax.set_yticks([p for p, _ in yt], [n for _, n in yt])
        ax.set_xlim(0.4, 1.0)
        ax.set_ylim(-0.2, len(models) - 0.05)
        ax.set_xlabel("cosine similarity")
        ax.grid(axis="y", visible=False)
        panel(ax, "ab"[d == "p2s"], title)
    from matplotlib.patches import Patch
    h = [Patch(color=STATIC, alpha=0.6, label="true pair, s→p query"), Patch(color=NETWORK, alpha=0.6, label="true pair, p→s query"),
         Patch(color=BENIGN, alpha=0.6, label="hardest same-ISA negative")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.55, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "g02_raincloud", {
        "shows": "cosine of true (binary, own pcap) pairs vs the hardest same-ISA negative, random-split test",
        "sources": [f"{runs[0].name}/emb_static.npy, emb_net.npy, ids_*.json, units.jsonl" for _, runs, _ in models],
        "drawn_runs": {n.replace("\n", " "): runs[0].name for n, runs, _ in models}, "values_drawn": key, "all_seeds": allseeds,
        "def": "s2p: true = max cos to own pcaps; hardest negative = max cos to pcaps of other same-ISA test binaries. "
               "p2s: true = cos to own binary; hardest negative = max cos to other same-ISA test binaries with pcaps. "
               "Active test pcaps only. Box = IQR, white tick = median, dots = up to 600 queries."})


if __name__ == "__main__":
    main()
