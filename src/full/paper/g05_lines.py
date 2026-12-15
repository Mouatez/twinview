"""G05 lines with 95 % CI bands. (a-d) E30 time drift per test window for T0-T3 (D-ss recall at 1 % FPR, F-ss,
F-pp, R; mean over 3 seeds, t interval). (e) E18 training size (12.5-100 % of the paired train part, 1 seed each;
band = xagg cluster-bootstrap CI over test groups; the 100 % point is the 5-seed main model). (f) E30 AUT vs GPU
hours per strategy (AUT 95 % group-bootstrap CI)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import AGG_DOC, C, CLF, SRAND, T975, agg_json, group, rp, val_pick  # noqa: E402
from full.paper.tops import TW, nm, panel, save, style  # noqa: E402

STRAT = [(t, c, nm(t)) for t, c in (("T0", C["gray"]), ("T1", C["yellow"]), ("T2", C["violet"]), ("T3", C["ink"]))]
E30M = [("D-ss recall@FPR1", "D-ss recall, 1 % FPR"), ("F-ss", "F-ss macro-F1"), ("F-pp", "F-pp macro-F1"),
        ("R", "R, mean MRR")]


def main():
    plt = style()
    E = json.load(open(AGG_DOC / "e30.json"))
    tw = E["test_windows"]
    lab = [E["window_dates"][w][0][2:7].replace("-", "/") for w in tw]
    fig = plt.figure(figsize=(TW, 3.9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.62, wspace=0.42)
    x = np.arange(len(tw))
    key = {"e30": {}, "e18": {}, "aut": {}}
    for i, (mk, title) in enumerate(E30M):
        ax = fig.add_subplot(gs[0, i])
        pw = E["per_window"][mk]
        for st, col, sl in STRAT:
            d = pw.get(st, {})
            m = np.array([d[w][0] if w in d else np.nan for w in tw])
            s = np.array([d[w][1] if w in d else np.nan for w in tw])
            n = np.array([d[w][2] if w in d else 1 for w in tw])
            h = np.array([T975.get(int(k) - 1, 1.96) * sd / math.sqrt(k) if k > 1 else 0 for sd, k in zip(s, n)])
            ax.plot(x, m, color=col, marker="o", ms=2.2, lw=1.0, label=sl)
            ax.fill_between(x, np.clip(m - h, 0, 1), np.clip(m + h, 0, 1), color=col, alpha=0.12, lw=0)
            key["e30"].setdefault(mk, {})[st] = dict(zip(tw, np.round(m, 4).tolist()))
        ax.set_xticks(x, lab, rotation=90, fontsize=6.5)
        ax.set_ylim(0, 1.02) if mk != "R" else ax.set_ylim(0, 0.3)
        panel(ax, "abcd"[i], title, fontsize=7)
        if i == 0:
            ax.set_ylabel("test value")
    ax.text(0.5, -0.45, "test window start (yy/mm)", transform=fig.axes[0].transAxes, ha="center", fontsize=6.5)
    h, l = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, 1.0), title="update strategy", title_fontsize=6.5)
    # (e) E18 training size
    ax = fig.add_subplot(gs[1, :2])
    fr = [(0.125, "f3-frac0.125", "xv-f-srand-frac0.125-jv3"), (0.25, "f3-frac0.25", "xv-f-srand-frac0.25-jv3"),
          (0.5, "f3-frac0.5", "xv-f-srand-frac0.5-jv3"), (1.0, "f-srand-jv3", None)]
    main_runs = [rp(r) for r in SRAND]
    series = [("F-ss@fam3", "macroF1", "F-ss", C["blue"]), ("F-ps@fam3", "macroF1", "F-ps", C["aqua"]),
              ("F-pp@fam3", "macroF1", "F-pp", C["orange"]), ("R|p2s", "MRR", "R p→s MRR", C["ink"])]
    xs = [f for f, *_ in fr]
    for task, met, sl, col in series:
        ms, lo, hi = [], [], []
        for f, aname, stem in fr:
            runs = main_runs if stem is None else group(stem, range(1))
            A = agg_json(aname) or {}
            if task.startswith("R|"):
                a = A.get(f"{task}|same_isa|MRR")
            else:
                model = val_pick(runs, task, met, CLF)
                a = A.get(f"{task}|{model}|{met}")
            ms.append(a["mean"] if a else np.nan)
            lo.append(a["ci95"][0] if a else np.nan)
            hi.append(a["ci95"][1] if a else np.nan)
        ax.plot(xs, ms, marker="^" if task.startswith("R") else "o", ms=2.6, color=col, label=sl,
                ls="--" if task.startswith("R") else "-")
        ax.fill_between(xs, lo, hi, color=col, alpha=0.18, lw=0)
        key["e18"][sl] = {"frac": xs, "mean": ms, "ci_lo": lo, "ci_hi": hi}
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, ["12.5 %", "25 %", "50 %", "100 %*"])
    ax.set_xlabel("share of the paired train binaries")
    ax.set_ylim(0, 1)
    ax.set_ylabel("test value")
    ax.legend(fontsize=6.5, loc="center", bbox_to_anchor=(0.5, 0.47), ncol=2, handlelength=1.2, columnspacing=1.0)
    panel(ax, "e", "training size (1 seed; *5 seeds)", fontsize=7)
    # (f) AUT vs GPU hours
    ax = fig.add_subplot(gs[1, 2:])
    gh = E["gpu_h"]
    mk_style = [("F-ss", "o", "F-ss"), ("F-pp", "s", "F-pp"), ("R", "^", "R")]
    for st, col, sl in STRAT:
        for mk, mark, ml in mk_style:
            a = E["aut"][mk][st]["mean"]
            c = E["aut_ci"][mk][st]
            gx = gh[st]
            ax.errorbar([gx], [a], yerr=[[a - c[0]], [c[1] - a]], fmt=mark, ms=3.4, color=col, capsize=1.5, lw=0.8,
                        mfc=col if mk == "F-ss" else "white", mew=0.9)
            key["aut"].setdefault(mk, {})[st] = {"aut": a, "ci": c, "gpu_h": gx}
    ax.set_xlabel("GPU hours, train + embed")
    ax.set_ylabel("AUT (6 windows)")
    ax.set_ylim(0, 0.5)
    from matplotlib.lines import Line2D
    hh = [Line2D([], [], color=C["ink2"], marker=m, lw=0, mfc=C["ink2"] if k == "F-ss" else "white", ms=3.4, label=l)
          for k, m, l in mk_style]
    ax.legend(handles=hh, fontsize=6.5, loc="upper left", ncol=3, handletextpad=0.2, columnspacing=0.8)
    panel(ax, "f", "cost vs gain (colour = update strategy)", fontsize=7)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.1)
    save(fig, "g05_lines", {
        "shows": "E30 drift per test window (T0-T3) with t 95 % bands; E18 training size with xagg bootstrap bands; "
                 "E30 AUT vs GPU hours", "sources": [str(AGG_DOC / "e30.json"),
                                                     "runs/*-xv-agg-f3-frac{0.125,0.25,0.5}/agg.json",
                                                     "runs/*-xv-agg-f-srand-jv3/agg.json"],
        "seeds": {"e30": E["seeds"], "e18": "1 seed per fraction; 100 % = 5 seeds"}, "gpu_h": gh, "values": key})


if __name__ == "__main__":
    main()
