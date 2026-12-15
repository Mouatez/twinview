"""F13 VirusTotal-unknown and in-the-wild (E19, E29): (a) nearest-known distance, VT-known vs VT-unknown test
binaries (S-unk); (b) attribution precision-coverage (kNN-10 vote; VT-known test) and VT-unknown coverage;
(c) E29 iotmal unseen pool: cosine to the nearest known-campaign centroid (f-srand-jv3-s0 cluster dir)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FULL, SRAND, jload, rp, save, style  # noqa: E402
from full.paper.e19_block import all_runs  # noqa: E402
from full.paper.f04_umap import cdir  # noqa: E402


def main():
    plt = style()
    R = all_runs()
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.2))
    ax = axs[0]
    e = np.array(R[0]["U1"]["hist_bins"])
    for key, lab, col in (("hist_known", "VT known", C["blue"]), ("hist_unknown", "VT unknown", C["orange"])):
        h = np.array([r["U1"][key] for r in R], float)
        h = h / h.sum(1, keepdims=True)
        ax.step(e[:-1], h.mean(0), where="post", color=col, label=lab)
    ax.set_xlabel("1 − max cosine to train malware")
    ax.set_ylabel("share of test binaries")
    ax.set_title("(a) novelty, VT-unknown split", loc="left")
    ax.legend()
    ax = axs[1]
    thr = [c["thr"] for c in R[0]["U2"]["curve"]]
    cov = np.array([[c["coverage"] for c in r["U2"]["curve"]] for r in R])
    pre = np.array([[c["precision"] if c["precision"] is not None else np.nan for c in r["U2"]["curve"]] for r in R])
    cu = np.array([[c["coverage_unknown"] for c in r["U2"]["curve"]] for r in R])
    ax.plot(cov.mean(0), pre.mean(0), marker="o", ms=3, color=C["blue"], label="VT-known test (labelled)")
    for t, x, y in zip(thr, cov.mean(0), pre.mean(0)):
        if t in (0.5, 0.7, 0.9, 1.0):
            ax.annotate(f"{t:.1f}", (x, y), fontsize=5.5, xytext=(2, -7), textcoords="offset points")
    ax.plot(cu.mean(0), np.full(len(thr), np.nan))
    ax.set_xlabel("coverage (vote share ≥ threshold)")
    ax.set_ylabel("precision")
    ax.set_ylim(0.8, 1.0)
    ax.set_title("(b) attribution precision-coverage", loc="left")
    ax.text(0.03, 0.05, "VT-unknown coverage at the same thresholds:\n" +
            ", ".join(f"{t:.1f}: {c:.2f}" for t, c in zip(thr, cu.mean(0)) if t in (0.5, 0.7, 0.9, 1.0)),
            transform=ax.transAxes, fontsize=5.5, color=C["ink2"])
    ax = axs[2]
    H = jload(cdir(rp(SRAND[0])) / "e29_hist.json")
    e = np.array(H["edges"])
    for key, lab, col in (("unseen", "unseen in-the-wild pool", C["orange"]), ("calib_correct", "paired, right campaign", C["blue"]),
                          ("calib_wrong", "paired, wrong campaign", C["gray"])):
        h = np.array(H[key], float)
        if h.sum():
            ax.step(e[:-1], h / h.sum(), where="post", color=col, label=lab)
    M = jload(cdir(rp(SRAND[0])) / "metrics.json")["E29"]
    ax.axvline(M["threshold_prec90"], color=C["red"], lw=0.8, ls="--")
    ax.set_xlim(0.7, 1.0)
    ax.set_xlabel("cosine to the nearest campaign centroid")
    ax.set_ylabel("share")
    ax.set_title(f"(c) campaign link: {M['n_linked']} of {M['n_unseen']:,} linked", loc="left")
    ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    save(fig, "f13_vtunk")


if __name__ == "__main__":
    main()
