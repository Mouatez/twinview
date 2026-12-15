"""G18 detection at deployment scale (E9-E11, E14), paper version of F8.
(a) ROC of D-ss (lr head) on a log FPR axis: the 100 206 benign ELF executables of the firmware pool vs the test
    malware (E11 pass, xeval pool preds; seeds with stored pool predictions); mean and min-max band; markers = the
    val-calibrated threshold and the pool-FPR 1e-4 threshold (F5 aggregate, 5 seeds).
(b) precision vs malware prevalence at those two thresholds (from their pool FPR and TPR); dots = the stored
    precision at prevalence 1 % and 0.1 % (mean ± SD over 5 seeds).
(c) TPR per VirusTotal engine-count bin (E14) for D-ss and D-ps, random and campaign split (mean ± SD, 5 seeds).
Sources: xeval-5 preds.jsonl.gz (tasks E11-pool, E11-pos), runs/<F5AGG>/f5_f-{srand,scamp}-jv3.json."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, F5AGG, RUNS, SRAND, f5m, jsonl, rp, xeval_dir  # noqa: E402
from full.paper.tops import NETWORK, STATIC, TW, nm, panel, save, style  # noqa: E402

BINS = ["0-4", "5-9", "10-19", "20-29", "30-39", "40-49", "vt_unknown"]


def pool_scores(run, model="lr"):
    d = xeval_dir(str(run), "test", "pool")
    if d is None or not (d / "preds.jsonl.gz").exists():
        return None, None, None
    neg, pos = [], []
    for r in jsonl(d / "preds.jsonl.gz"):
        if r["model"] == model:
            if r["task"] == "E11-pool":
                neg.append(r["score"])
            elif r["task"] == "E11-pos":
                pos.append(r["score"])
    return np.array(neg), np.array(pos), str(d / "preds.jsonl.gz")


def main():
    plt = style()
    M = f5m("srand")
    fig, axs = plt.subplots(1, 3, figsize=(TW, 2.2), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    key = {"a": {}, "b": {}, "c": {}}
    srcs = []
    # (a) ROC
    ax = axs[0]
    fgrid = np.logspace(-5, 0, 200)
    tprs, seeds, n_neg, n_pos = [], [], None, None
    for k, r in enumerate(SRAND):
        neg, pos, src = pool_scores(rp(r))
        if neg is None or not len(neg):
            continue
        thr = np.quantile(neg, 1 - fgrid)
        tprs.append([(pos >= t).mean() for t in thr])
        seeds.append(k)
        srcs.append(src)
        n_neg, n_pos = len(neg), len(pos)
    tprs = np.array(tprs)
    ax.plot(fgrid, tprs.mean(0), color=STATIC, lw=1.2, label="D-ss")
    ax.fill_between(fgrid, tprs.min(0), tprs.max(0), color=STATIC, alpha=0.2, lw=0)
    pts = (("cal", "o", "val-calibrated"), ("fpr0.0001", "s", "pool FPR 10⁻⁴"))
    for kk, mk, lab in pts:
        ax.plot([M[f"E11/lr/{kk}/FPR"]["mean"]], [M[f"E11/lr/{kk}/TPR"]["mean"]], marker=mk, ms=3.6, color=C["ink"],
                mfc="white", mew=0.9, lw=0, label=lab, zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 1e-1)
    ax.set_ylim(0.8, 1.005)
    ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    ax.minorticks_off()
    ax.set_xlabel("FPR on the firmware pool", labelpad=1)
    ax.set_ylabel("TPR (test malware)", labelpad=1)
    ax.legend(loc="lower right", fontsize=6.5, handlelength=1.0, handletextpad=0.3, labelspacing=0.15,
              borderaxespad=0.1, title="threshold", title_fontsize=6.5)
    panel(ax, "a", "ROC, firmware pool", fontsize=7)
    key["a"] = {"seeds": seeds, "n_pool_benign": n_neg, "n_malware": n_pos,
                "tpr_at_fpr": {f: float(np.interp(np.log10(f), np.log10(fgrid), tprs.mean(0)))
                               for f in (1e-5, 1e-4, 1e-3, 1e-2)},
                "cal": {"FPR": M["E11/lr/cal/FPR"]["mean"], "TPR": M["E11/lr/cal/TPR"]["mean"]},
                "fpr1e-4": {"FPR": M["E11/lr/fpr0.0001/FPR"]["mean"], "TPR": M["E11/lr/fpr0.0001/TPR"]["mean"]},
                "AUROC_5_seeds": M["E11/lr/AUROC"]["mean"]}
    # (b) precision vs prevalence
    ax = axs[1]
    prev = np.logspace(-4, -1, 60)
    for (kk, mk, lab), ls in zip(pts, ("-", "--")):
        tpr, fpr = M[f"E11/lr/{kk}/TPR"]["mean"], M[f"E11/lr/{kk}/FPR"]["mean"]
        ax.plot(prev, tpr * prev / (tpr * prev + fpr * (1 - prev)), color=STATIC, ls=ls, lw=1.1, label=lab)
        for p in (0.01, 0.001):
            m, s = M[f"E11/lr/{kk}/prec@{p}"]["mean"], M[f"E11/lr/{kk}/prec@{p}"]["sd"]
            ax.errorbar([p], [m], yerr=[s], fmt=mk, ms=3.4, color=C["ink"], mfc="white", mew=0.9, capsize=1.5,
                        lw=0.8, zorder=4)
            key["b"].setdefault(lab, {})[f"prec@{p}"] = {"mean": m, "sd": s}
    ax.set_xscale("log")
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax.minorticks_off()
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("malware prevalence", labelpad=1)
    ax.set_ylabel("precision", labelpad=1)
    ax.legend(loc="lower right", fontsize=6.5, handlelength=1.6, handletextpad=0.3, labelspacing=0.15,
              borderaxespad=0.1, title="threshold", title_fontsize=6.5)
    panel(ax, "b", "precision vs prevalence", fontsize=7)
    # (c) TPR vs VT engine count
    ax = axs[2]
    x = np.arange(len(BINS))
    ser = [("srand", "lr", "D-ss", STATIC, "o"), ("srand", "D-ps:proto-q100", "D-ps", NETWORK, "s"),
           ("scamp", "lr", "D-ss", STATIC, "o"), ("scamp", "D-ps:proto-q100", "D-ps", NETWORK, "s")]
    for i, (sp, k, lab, col, mk) in enumerate(ser):
        F = f5m(sp)
        m = [F.get(f"E14/{k}/{b}/TPR", {}).get("mean", np.nan) for b in BINS]
        s = [F.get(f"E14/{k}/{b}/TPR", {}).get("sd", 0) for b in BINS]
        camp = sp == "scamp"
        name = f"{lab}, {nm('S-' + sp[1:])}"
        ax.errorbar(x + (i - 1.5) * 0.14, m, yerr=s, fmt=mk, ms=3.2, capsize=1.2, lw=0.8, color=col,
                    mfc="white" if camp else col, mew=0.9)
        key["c"][name] = {"TPR": dict(zip(BINS, m)), "sd": dict(zip(BINS, s)),
                          "n": {b: F.get(f"E14/{k}/{b}/n", {}).get("mean") for b in BINS}}
    ax.set_xticks(x, ["0-4", "5-9", "10-19", "20-29", "30-39", "40-49", "unknown"], fontsize=6.5, rotation=45,
                  ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", pad=1.5)
    ax.set_xlabel("VirusTotal engine count", labelpad=1)
    ax.set_ylabel("TPR", labelpad=1)
    ax.set_ylim(0.84, 1.006)
    ax.grid(axis="x", visible=False)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=STATIC, marker="o", lw=0, ms=3.2, label="D-ss"),
                       Line2D([], [], color=NETWORK, marker="s", lw=0, ms=3.2, label="D-ps"),
                       Line2D([], [], color=C["ink2"], marker="o", lw=0, ms=3.2, label=nm("S-rand")),
                       Line2D([], [], color=C["ink2"], marker="o", mfc="white", lw=0, ms=3.2, label=nm("S-camp"))],
              loc="center", bbox_to_anchor=(0.47, 0.22), ncol=1, fontsize=6.5, handletextpad=0.1, labelspacing=0.15,
              columnspacing=0.6, borderaxespad=0.1)
    panel(ax, "c", "TPR vs engine count", fontsize=7)
    fig.tight_layout(w_pad=0.6)
    save(fig, "g18_detection", {
        "shows": "(a) D-ss ROC vs the firmware pool (log FPR); (b) precision vs prevalence at the calibrated and the "
                 "pool-FPR 1e-4 threshold; (c) TPR per VirusTotal engine-count bin, D-ss and D-ps, random and "
                 "campaign split",
        "sources": srcs + [str(RUNS / F5AGG / "f5_f-srand-jv3.json"), str(RUNS / F5AGG / "f5_f-scamp-jv3.json")],
        "seeds": {"a": seeds, "b": [0, 1, 2, 3, 4], "c": [0, 1, 2, 3, 4]}, "values": key,
        "note": "D-ss = lr head; D-ps = prototype head (q100); band in (a) = min-max over the seeds with stored pool "
                "predictions"})


if __name__ == "__main__":
    main()
