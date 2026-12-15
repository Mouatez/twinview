"""G01 forest plot: Δ vs the full model (S-rand v2 test) with a 95 % CI, for the ablations (T6 runs) and the
baselines (T3 runs) on the main tasks. One panel per task, shared rows.

95 % CI of Δ over seeds: configs with >= 2 seeds: Welch interval t(df) * sqrt(sd²/n + sd0²/n0), df = min(n, n0) - 1;
1-run configs: Δ ± t(n0 - 1) * sd0 * sqrt(1 + 1/n0) (the seed spread of the full model, a prediction interval).
Baselines use the fixed model of T3."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, T975, get, group, msci  # noqa: E402
from full.paper.t03_main import bl_metrics  # noqa: E402
from full.paper.t06_ablation import build  # noqa: E402
from full.paper.t06_ablation import CFG  # noqa: E402
from full.paper.tops import TW, nm, save, stem_name, style  # noqa: E402

TASKS = [("R s→p", "R s→p"), ("R p→s", "R p→s"), ("F-ss", "F-ss"), ("F-pp", "F-pp"), ("F-sp", "F-sp"),
         ("F-ps", "F-ps"), ("D-ss F1", "D-ss F1")]
# baseline: label, run stem, model per task (None = not applicable)
BL = [(nm("cca-frozen"), "bl-f-srand-cca-frozen", "lr"), (nm("cca-hc"), "bl-f-srand-cca-hc", "lr"),
      (nm("trees-notool"), "bl-f-srand-trees-notool", "lgbm"), (nm("malconv"), "bl-f-srand-malconv", "malconv"),
      (nm("pktcnn"), "bl-f-srand-pktcnn", "pktcnn")]
PLAIN = {label: stem_name(cid) for label, cid, _ in CFG if cid}  # t06 row label -> plain figure name
TASK_KEY = {"R s→p": ("R", "s2p|same_isa", "MRR"), "R p→s": ("R", "p2s|same_isa", "MRR"),
            "F-ss": ("F-ss@fam3", None, "macroF1"), "F-pp": ("F-pp@fam3", None, "macroF1"),
            "F-sp": ("F-sp@fam3", None, "macroF1"), "F-ps": ("F-ps@fam3", None, "macroF1"), "D-ss F1": ("D-ss", None, "F1")}
GROUPS = {"component": C["violet"], "mask / input": C["yellow"], "feature group drop": C["green"], "baseline": C["gray"]}


def kind(label):
    cid = {lab: c for lab, c, _ in CFG}.get(label, "")
    if cid.startswith("drop"):
        return "feature group drop"
    if cid in ("leaky", "m1", "nh", "np"):
        return "mask / input"
    return "component"


def dci(m, s, n, m0, s0, n0):
    """Δ and its 95 % CI over seeds."""
    dm = m - m0
    s, s0 = s or 0.0, s0 or 0.0
    if n >= 2:
        h = T975.get(min(n, n0) - 1, 1.96) * np.sqrt(s ** 2 / n + s0 ** 2 / n0)
    else:
        h = T975.get(n0 - 1, 1.96) * s0 * np.sqrt(1 + 1 / n0)
    return dm, dm - h, dm + h


def nice(x):
    e = 10 ** np.floor(np.log10(x))
    for f in (1, 2, 2.5, 5, 10):
        if f * e >= x:
            return f * e
    return 10 * e


def main():
    plt = style()
    data = build()
    ref = data.pop("full jina v3")
    rows = []  # (label, group, n, {task: (delta, lo, hi)})
    src = {"full": ref["runs"]}
    for label, d in data.items():
        cells = {}
        for t, _ in TASKS:
            m, s, ci, n, _model = d["cols"][t]
            m0, s0, ci0, n0, _ = ref["cols"][t]
            if m is None:
                continue
            cells[t] = dci(m, s, n, m0, s0, n0)
        rows.append((PLAIN.get(label, label), kind(label), d["n"], cells))
        src[PLAIN.get(label, label)] = d["runs"]
    for label, stem, model in BL:
        runs = group(stem)
        if not runs:
            continue
        cells = {}
        for t, _ in TASKS:
            task, sub, met = TASK_KEY[t]
            if task == "R":
                vals = [get(bl_metrics(r), "R", sub, met) for r in runs]
            else:
                vals = [get(bl_metrics(r), task, model, met) for r in runs]
            m, s, c, n = msci(vals)
            if m is None:
                continue
            m0, s0, ci0, n0, _ = ref["cols"][t]
            cells[t] = dci(m, s, n, m0, s0, n0)
        rows.append((label, "baseline", len(runs), cells))
        src[label] = [r.name for r in runs]
    n = len(rows)
    y = np.arange(n)[::-1]
    H = 0.125 * n + 0.62
    fig, axs = plt.subplots(1, len(TASKS), figsize=(TW, H), sharey=True)
    key, clipped = {}, {}
    for ax, (t, title) in zip(axs, TASKS):
        ds = [r[3][t][0] for r in rows if t in r[3]]
        lo_all = [r[3][t][1] for r in rows if t in r[3] and r[3][t][1] is not None]
        hi_all = [r[3][t][2] for r in rows if t in r[3] and r[3][t][2] is not None]
        q1, q3 = np.percentile(ds, [10, 90])
        span = max(q3 - q1, 0.02)
        xmin = max(min(lo_all + ds), q1 - 1.6 * span)
        xmax = min(max(hi_all + ds), q3 + 1.6 * span)
        xmin, xmax = min(xmin, -0.01), max(xmax, 0.01)
        pad = 0.06 * (xmax - xmin)
        xmin, xmax = xmin - pad, xmax + pad
        for yi, (label, g, nn, cells) in zip(y, rows):
            if t not in cells:
                ax.text(0, yi, "n/a", fontsize=6.5, color=C["ink2"], ha="center", va="center")
                continue
            dm, lo, hi = cells[t]
            col = GROUPS[g]
            if lo is not None:
                ax.plot([max(lo, xmin), min(hi, xmax)], [yi, yi], color=col, lw=1.0, solid_capstyle="butt")
            if dm > xmax or dm < xmin:
                xe = xmax if dm > xmax else xmin
                ax.plot([xe], [yi], marker=">" if dm > xmax else "<", color=col, ms=4, clip_on=False)
                clipped.setdefault(t, {})[label] = round(float(dm), 3)
            else:
                ax.plot([dm], [yi], marker="o", ms=3.2, color=col, mfc=col if nn >= 3 else "white", mew=0.9)
        ax.axvline(0, color=C["ink"], lw=0.6)
        ax.set_xlim(xmin, xmax)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=6.5, pad=1)
        side = xmin if -xmin >= xmax else xmax  # one tick on the wider side of 0, so neighbours do not touch
        step = nice(abs(side) * 0.6)
        ticks = sorted([0.0, step if side > 0 else -step])
        ax.set_xticks(ticks, [("0" if abs(v) < 1e-12 else f"{v:+.2f}".replace("0.", ".")) for v in ticks])
        m0 = ref["cols"][t][0]
        ax.set_title(f"{title}\n{m0:.3f}", loc="center", fontsize=6.5, linespacing=1.1)
        ax.set_xlabel("Δ", fontsize=6.5, labelpad=1)
        key[t] = {"full": m0, "rows": {r[0]: r[3].get(t) for r in rows}}
    axs[0].set_yticks(y, [f"{r[0]} ({r[2]})" for r in rows], fontsize=6.5)
    axs[0].set_ylim(-0.7, n - 0.3)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker="o", lw=1, ms=3.2, label=g) for g, c in GROUPS.items()]
    h.append(Line2D([], [], color=C["ink2"], marker="o", mfc="white", lw=0, ms=3.2, label="1 run"))
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.6, 0.0), handletextpad=0.3,
               columnspacing=1.0)
    fig.subplots_adjust(left=0.245, right=0.99, top=1 - 0.3 / H, bottom=0.5 / H, wspace=0.2)
    save(fig, "g01_forest", {
        "shows": "Δ vs TwinView (5 seeds) per config and task, random-split test, 95 % CI of the difference",
        "sources": ["t06_ablation.build() (xeval test metrics; per-seed values from xagg agg.json when it exists)",
                    "baseline runs bl-f-srand-* metrics.json (fixed model as in T3)"],
        "ci": "over seeds: n >= 2: Welch t(min(n, n0) - 1) * sqrt(sd²/n + sd0²/n0); 1 run: t(n0 - 1) * sd0 * "
              "sqrt(1 + 1/n0) (prediction interval from the full model's seed spread)", "runs": src, "values": key,
        "clipped": clipped,
        "note": "in parentheses: number of seeds; open marker = 1 run; arrows = Δ outside the panel range (values in clipped)"})


if __name__ == "__main__":
    main()
