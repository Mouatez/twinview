"""F8 detection (E9-E11, E14): (a) ROC on a log FPR axis against the full iotfw exec pool (E11, lr, 5 seeds);
(b) precision vs prevalence at the cal threshold; (c) TPR per VirusTotal engine-count bin (E14).
Sources: xeval pool pass preds (E11-pool / E11-pos), runs/<F5AGG>/f5_f-*-jv3.json."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FULL, SRAND, f5m, jsonl, rp, save, style  # noqa: E402


def pool_scores(run, model="lr"):
    d = None
    for x in sorted(Path(run).glob("xeval*"), key=lambda p: (len(p.name), p.name)):
        if (x / "preds.jsonl.gz").exists() and (x / "config.json").exists():
            import json
            a = json.load(open(x / "config.json"))["args"]
            if a.get("pool") and not a.get("vendor_holdout"):  # the E11 pass, not the E10 vendor pass
                d = x
    if d is None:
        return None, None
    neg, pos = [], []
    for r in jsonl(d / "preds.jsonl.gz"):
        if r["model"] == model:
            (neg if r["task"] == "E11-pool" else pos if r["task"] == "E11-pos" else []).append(r["score"])
    return np.array(neg), np.array(pos)


def main():
    plt = style()
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.3))
    ax = axs[0]
    fgrid = np.logspace(-5, 0, 200)
    tprs = []
    for r in SRAND:
        neg, pos = pool_scores(rp(r))
        if neg is None:
            continue
        thr = np.quantile(neg, 1 - fgrid)
        tprs.append([(pos >= t).mean() for t in thr])
        n_neg = len(neg)
    tprs = np.array(tprs)
    if len(tprs):
        ax.plot(fgrid, tprs.mean(0), color=C["blue"], label=f"D-ss lr ({len(tprs)} seeds)")
        ax.fill_between(fgrid, tprs.min(0), tprs.max(0), color=C["blue"], alpha=0.2, linewidth=0)
        ax.set_title(f"(a) ROC vs iotfw pool ({n_neg:,} ELF)", loc="left")
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 1e-1)
    ax.set_ylim(0.8, 1.002)
    ax.set_xlabel("FPR on the iotfw exec pool")
    ax.set_ylabel("TPR (test malware)")
    ax.legend(loc="lower right")
    # (b) precision vs prevalence at the cal threshold and at the pool FPR 1e-4 threshold
    M = f5m("srand")
    ax = axs[1]
    prev = np.logspace(-4, -1, 50)
    for key, lab, col in (("cal", "cal threshold (val)", C["blue"]), ("fpr0.0001", "pool FPR 1e-4 threshold*", C["orange"])):
        tpr, fpr = M[f"E11/lr/{key}/TPR"]["mean"], M[f"E11/lr/{key}/FPR"]["mean"]
        ax.plot(prev, tpr * prev / (tpr * prev + fpr * (1 - prev)), color=col, label=lab)
    for p in (0.01, 0.001):
        m, s = M[f"E11/lr/cal/prec@{p}"]["mean"], M[f"E11/lr/cal/prec@{p}"]["sd"]
        ax.errorbar([p], [m], yerr=[s], fmt="o", color=C["blue"], ms=3, capsize=2)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("malware prevalence")
    ax.set_ylabel("precision")
    ax.set_title("(b) precision at realistic prevalence", loc="left")
    ax.legend(loc="lower right", fontsize=6)
    # (c) E14
    ax = axs[2]
    bins = ["0-4", "5-9", "10-19", "20-29", "30-39", "40-49", "vt_unknown"]
    x = np.arange(len(bins))
    for i, (sp, k, lab, col) in enumerate((("srand", "lr", "S-rand D-ss", C["blue"]),
                                           ("srand", "D-ps:proto-q100", "S-rand D-ps", C["aqua"]),
                                           ("scamp", "lr", "S-camp D-ss", C["orange"]),
                                           ("scamp", "D-ps:proto-q100", "S-camp D-ps", C["violet"]))):
        F = f5m(sp)
        m = [F.get(f"E14/{k}/{b}/TPR", {}).get("mean", np.nan) for b in bins]
        s = [F.get(f"E14/{k}/{b}/TPR", {}).get("sd", 0) for b in bins]
        ax.errorbar(x + (i - 1.5) * 0.12, m, yerr=s, fmt="o", ms=3, capsize=1.5, color=col, label=lab)
    ax.set_xticks(x, ["0-4", "5-9", "10-19", "20-29", "30-39", "40-49", "VT unk."], fontsize=6, rotation=40)
    ax.set_xlabel("VirusTotal malicious verdicts")
    ax.set_ylabel("TPR")
    ax.set_ylim(0.78, 1.005)
    ax.set_title("(c) TPR vs VT engine count", loc="left")
    ax.legend(loc="lower left", fontsize=5.5, ncol=2, handletextpad=0.2, columnspacing=0.6)
    fig.tight_layout()
    save(fig, "f8_detection")


if __name__ == "__main__":
    main()
