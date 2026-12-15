"""G06 how the task metrics move together over all random-split runs that share the test set: main seeds,
ablations X0-X8, X7hm, group drops, leaky, M1, N-h, N-p, and the CCA baselines (they have a shared space). One
fixed downstream model per task for every run (lr; D-ps: proto-q100; R: same-ISA MRR), so that the runs are
comparable.
(a) lower triangle of the Spearman correlation, order: average-linkage clustering on 1 - rho;
(b) retrieval R (mean of s→p and p→s MRR) vs cross-view family F-ps, one point per run, colour = run kind;
(c) retrieval R vs in-view static family F-ss (the near-independent pair)."""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, SRAND, X0, get, group, metrics, rp  # noqa: E402
from full.paper.t03_main import bl_metrics  # noqa: E402
from full.paper.tops import TW, nm, panel, save, stem_name, style  # noqa: E402

MET = [("D-ss F1", ("D-ss", "lr", "F1")), ("D-ss AUROC", ("D-ss", "lr", "AUROC")),
       ("D-ps F1", ("D-ps", "proto-q100", "F1")), ("F-ss", ("F-ss@fam3", "lr", "macroF1")),
       ("F-pp", ("F-pp@fam3", "lr", "macroF1")), ("F-sp", ("F-sp@fam3", "lr", "macroF1")),
       ("F-ps", ("F-ps@fam3", "lr", "macroF1")), ("R s→p", ("R", "s2p|same_isa", "MRR")),
       ("R p→s", ("R", "p2s|same_isa", "MRR"))]
STEMS = ["x1", "x2", "x3", "x4a", "x4b", "x5", "x8", "x7hm", "leaky", "m1", "nh", "np", "drop-s1", "drop-s3", "drop-s4",
         "drop-sb", "drop-n2", "drop-n3"]
# run kind -> colour, marker
KIND = {"TwinView seeds": (C["ink"], "o"), "ablations": (C["violet"], "D"), "masks, inputs": (C["yellow"], "s"),
        "group drops": (C["green"], "^"), "baselines": (C["gray"], "v")}
# configs named in (b, c): stem -> label position (data units) and alignment; leader line to the config mean
NOTE_B = {"main": (0.40, 0.75, "left"), "leaky": (0.58, 0.36, "center"), "np": (0.09, 0.385, "left"),
          "x0": (0.09, 0.29, "left"), "cca-frozen": (0.40, 0.50, "left"), "cca-hc": (0.33, 0.615, "left")}
NOTE_C = {"main": (0.36, 0.975, "left"), "leaky": (0.55, 0.875, "center"), "x0": (0.02, 0.806, "left"),
          "cca-frozen": (0.40, 0.825, "left"), "cca-hc": (0.26, 0.775, "left")}
SHORT = {"main": "TwinView", "leaky": "no masks\n(leaky)", "np": "protocol-only\nnetwork text",
         "cca-frozen": "frozen + CCA", "cca-hc": "hand-made + CCA", "x1": "pair loss only", "x3": "no family term"}


def kind(g):
    if g == "main":
        return "TwinView seeds"
    if g.startswith("cca"):
        return "baselines"
    if g.startswith("drop"):
        return "group drops"
    if g in ("leaky", "m1", "nh", "np"):
        return "masks, inputs"
    return "ablations"


def runs_all():
    out = [("main", rp(r)) for r in SRAND] + [("x0", rp(X0))]
    for s in STEMS:
        out += [(s, r) for r in group(f"xv-f-srand-{s}", range(3))]
    for b in ("cca-frozen", "cca-hc"):
        out += [(b, r) for r in group(f"bl-f-srand-{b}")]
    return out


def label(g):
    return SHORT.get(g) or (nm(g) if g.startswith("cca") else stem_name(g))


def scatter(ax, x, y, groups, xl, yl, note):
    from scipy.stats import spearmanr
    for k, (col, mk) in KIND.items():
        m = np.array([kind(g) == k for g in groups])
        if m.any():
            ax.scatter(x[m], y[m], s=11 if k == "TwinView seeds" else 9, marker=mk, color=col, lw=0.4,
                       edgecolor="white", alpha=0.9, zorder=3 if k == "TwinView seeds" else 2, label=k)
    pos = defaultdict(list)
    for g, xi, yi in zip(groups, x, y):
        pos[g].append((xi, yi))
    for g, (tx, ty, ha) in note.items():
        if g not in pos:
            continue
        px, py = np.mean(pos[g], axis=0)
        ax.annotate(label(g), (px, py), xytext=(tx, ty), textcoords="data", fontsize=6.5,
                    color=C["ink"], ha=ha, va="center", linespacing=0.9,
                    arrowprops={"arrowstyle": "-", "color": C["ink2"], "lw": 0.4, "shrinkA": 0, "shrinkB": 1.5})
    rho = float(spearmanr(x, y).correlation)
    ax.set_xlabel(xl, labelpad=1)
    ax.set_ylabel(yl, labelpad=1)
    ax.tick_params(labelsize=6.5, pad=1)
    return rho


def main():
    plt = style()
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    from scipy.stats import spearmanr
    rows, names = [], []
    for g, r in runs_all():
        M = bl_metrics(r) if g.startswith("cca") else metrics(str(r))
        v = [get(M, *k) for _, k in MET]
        if sum(x is None for x in v) > 0:
            continue
        rows.append(v)
        names.append((g, r.name))
    X = np.array(rows, float)
    rho = spearmanr(X).correlation
    D = np.clip(1 - rho, 0, 2)
    np.fill_diagonal(D, 0)
    order = leaves_list(linkage(squareform(D, checks=False), "average"))
    labs = [MET[i][0] for i in order]
    R = rho[np.ix_(order, order)]
    n = len(labs)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [C["orange"], "#f7f7f7", C["blue"]])
    fig = plt.figure(figsize=(TW, 2.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1, 1], left=0.085, right=0.99, top=0.91, bottom=0.27, wspace=0.36)
    # (a) lower triangle without the diagonal
    ax = fig.add_subplot(gs[0])
    T = np.full((n - 1, n - 1), np.nan)
    for i in range(1, n):
        for j in range(i):
            T[i - 1, j] = R[i, j]
    im = ax.imshow(np.ma.masked_invalid(T), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(n - 1):
        for j in range(i + 1):
            v = T[i, j]
            ax.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) >= 0.7 else C["ink"])
    ax.set_xticks(range(n - 1), labs[:-1], rotation=90, fontsize=6.5)
    ax.set_yticks(range(n - 1), labs[1:], fontsize=6.5)
    ax.tick_params(length=0, pad=1.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cax = ax.inset_axes([0.62, 0.9, 0.36, 0.05])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
    cb.ax.tick_params(labelsize=6.5, length=1.5, pad=1)
    cb.outline.set_visible(False)
    cax.set_title("Spearman ρ", fontsize=6.5, pad=1.5)
    panel(ax, "a", "rank correlation", fontsize=7)
    ax.title.set_position((-0.33, 1.0))
    # (b, c)
    col = {lab: k for k, (lab, _) in enumerate(MET)}
    groups = [g for g, _ in names]
    Rm = (X[:, col["R s→p"]] + X[:, col["R p→s"]]) / 2
    ax = fig.add_subplot(gs[1])
    ax.set_xlim(0, 0.72)
    ax.set_ylim(0.25, 0.97)
    rb = scatter(ax, Rm, X[:, col["F-ps"]], groups, "R (mean MRR, s→p and p→s)", "F-ps macro-F1", NOTE_B)
    panel(ax, "b", f"R vs F-ps (ρ = {rb:.2f})", fontsize=7)
    ax = fig.add_subplot(gs[2])
    ax.set_xlim(0, 0.72)
    ax.set_ylim(0.76, 0.99)
    rc = scatter(ax, Rm, X[:, col["F-ss"]], groups, "R (mean MRR, s→p and p→s)", "F-ss macro-F1", NOTE_C)
    panel(ax, "c", f"R vs F-ss (ρ = {rc:.2f})", fontsize=7)
    h, l_ = ax.get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.69, -0.01), handletextpad=0.05,
               columnspacing=0.7, markerscale=1.3)
    vals = {g: [] for g in dict.fromkeys(groups)}
    for ax in fig.axes[1:3]:
        ax.set_xticks([0, 0.2, 0.4, 0.6], ["0", ".2", ".4", ".6"])
    for (g, rn), v, rm in zip(names, X, Rm):
        vals[g].append({"run": rn, "R_mean": float(rm), "F-ps": float(v[col["F-ps"]]), "F-ss": float(v[col["F-ss"]])})
    save(fig, "g06_corr", {
        "shows": "(a) Spearman correlation of task metrics across runs (lower triangle, clustered order); "
                 "(b) R mean MRR vs F-ps per run; (c) R mean MRR vs F-ss per run; colour = run kind",
        "sources": "xeval test metrics.json of each run (baselines: run metrics.json)",
        "models": {k: v for k, v in MET}, "n_runs": len(rows), "runs_per_group": dict(Counter(groups)),
        "kinds": {g: kind(g) for g in vals}, "names": {g: label(g) for g in vals},
        "runs": [n_ for _, n_ in names], "order": labs,
        "rho": {labs[i]: {labs[j]: float(R[i, j]) for j in range(n)} for i in range(n)},
        "rho_R_mean_vs_F-ps": rb, "rho_R_mean_vs_F-ss": rc, "points": vals,
        "note": "fixed models (lr, proto-q100, same-ISA MRR) so all runs use the same head; runs missing a metric "
                "dropped; labels in (b, c) at the mean of the config's runs"})


if __name__ == "__main__":
    main()
