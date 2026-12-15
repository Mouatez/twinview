"""F16 time drift (E30): a metric per test window for each retrain strategy (T0 no retrain, T1 head-only, T2
incremental, T3 full retrain). Reads docs/full/full/e30.json (drift/agg.py). Mean +- SD over 3 seeds."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FULL, AGG_DOC, missing, save, style  # noqa: E402

PANELS = [("D-ss recall@FPR1", "D-ss recall @1% FPR"), ("F-ss", "F-ss fam3 macro-F1"), ("R", "R mean MRR")]
STRAT = [("T0", C["gray"], "T0 no retrain"), ("T1", C["aqua"], "T1 head"),
         ("T2", C["orange"], "T2 incremental"), ("T3", C["blue"], "T3 full retrain")]


def main():
    f = AGG_DOC / "e30.json"
    if not f.exists():
        return missing("f16_drift", "docs/full/full/e30.json not built (drift/agg.py)")
    E = json.load(open(f))
    tw = E["test_windows"]
    labels = [E["window_dates"][w][0][:7] for w in tw]
    plt = style()
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2))
    x = np.arange(len(tw))
    for ax, (mkey, title) in zip(axes, PANELS):
        pw = E["per_window"].get(mkey, {})
        for st, col, lab in STRAT:
            d = pw.get(st, {})
            m = [d[w][0] if w in d else np.nan for w in tw]
            s = [d[w][1] if w in d else 0 for w in tw]
            ax.errorbar(x, m, yerr=s, marker="o", ms=3, capsize=1.5, color=col, label=lab)
        ax.set_title(title, loc="left")
        ax.set_xticks(x, labels, rotation=60, fontsize=6)
        ax.set_ylim(0, 1.02)
    axes[0].legend(loc="lower left", fontsize=6, ncol=1)
    axes[0].set_ylabel("test value (3 seeds)")
    fig.suptitle("E30 time drift: train on all data before the cut, test on each later window", y=1.04, fontsize=8)
    fig.tight_layout()
    save(fig, "f16_drift")


if __name__ == "__main__":
    main()
