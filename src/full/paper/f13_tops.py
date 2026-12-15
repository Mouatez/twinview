"""Paper version of F13 (VirusTotal-unknown and in-the-wild, E19 and E29), written as figs/f13_vtunk so that the
paper keeps its \\includegraphics name; the earlier F13 stays in f13_vtunk.py.
(a) novelty: 1 - max cosine to the train malware, VT-known vs VT-unknown test binaries (VT-unknown split runs);
(b) family attribution by 10-NN vote vs the vote-share threshold: precision and coverage on the VT-known test
    binaries, coverage on the VT-unknown test binaries (mean over runs);
(c) unseen in-the-wild pool (iotmal): cosine to the nearest known-campaign centroid, with the paired test binaries
    linked to the right or the wrong campaign; dashed = link threshold at 90 % precision (seed-0 random-split run).
Sources: e19_block.all_runs() (E19 cache), cluster dir e29_hist.json and metrics.json (E29)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, SRAND, jload, rp  # noqa: E402
from full.paper.e19_block import all_runs  # noqa: E402
from full.paper.f04_umap import cdir  # noqa: E402
from full.paper.tops import NETWORK, STATIC, TW, panel, save, style  # noqa: E402


def main():
    plt = style()
    R = all_runs()
    fig, axs = plt.subplots(1, 3, figsize=(TW, 2.0))
    key = {}
    # (a)
    ax = axs[0]
    e = np.array(R[0]["U1"]["hist_bins"])
    for k, lab, col in (("hist_known", "VT-known", STATIC), ("hist_unknown", "VT-unknown", NETWORK)):
        h = np.array([r["U1"][k] for r in R], float)
        h = h / h.sum(1, keepdims=True)
        ax.step(e[:-1], h.mean(0), where="post", color=col, label=lab, lw=1.1)
        key.setdefault("a", {})[lab] = {"bins": e.tolist(), "share": h.mean(0).round(4).tolist()}
    ax.set_xlim(0, 0.2)
    ax.set_xlabel("1 − max cosine to train malware", labelpad=1)
    ax.set_ylabel("share of test binaries", labelpad=1)
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.2, borderaxespad=0.1)
    panel(ax, "a", "novelty", fontsize=7)
    # (b)
    ax = axs[1]
    thr = np.array([c["thr"] for c in R[0]["U2"]["curve"]])
    cov = np.array([[c["coverage"] for c in r["U2"]["curve"]] for r in R]).mean(0)
    pre = np.nanmean(np.array([[c["precision"] if c["precision"] is not None else np.nan for c in r["U2"]["curve"]]
                               for r in R]), 0)
    cu = np.array([[c["coverage_unknown"] for c in r["U2"]["curve"]] for r in R]).mean(0)
    ax.plot(thr, pre, color=C["ink"], marker="o", ms=2.6, lw=1.1, label="precision, VT-known")
    ax.plot(thr, cov, color=STATIC, marker="s", ms=2.6, lw=1.1, label="coverage, VT-known")
    ax.plot(thr, cu, color=NETWORK, marker="^", ms=2.6, lw=1.1, label="coverage, VT-unknown")
    ax.set_ylim(0.6, 1.01)
    ax.set_xlabel("vote-share threshold", labelpad=1)
    ax.legend(loc="lower left", fontsize=6.5, handlelength=1.2, borderaxespad=0.1, labelspacing=0.15)
    panel(ax, "b", "family attribution", fontsize=7)
    key["b"] = {"threshold": thr.tolist(), "precision_known": pre.round(4).tolist(),
                "coverage_known": cov.round(4).tolist(), "coverage_unknown": cu.round(4).tolist(), "n_runs": len(R)}
    # (c)
    ax = axs[2]
    run = rp(SRAND[0])
    H = jload(cdir(run) / "e29_hist.json")
    e = np.array(H["edges"])
    for k, lab, col in (("unseen", "unseen pool", C["violet"]), ("calib_correct", "paired, right", STATIC),
                        ("calib_wrong", "paired, wrong", C["gray"])):
        h = np.array(H[k], float)
        if h.sum():
            ax.step(e[:-1], h / h.sum(), where="post", color=col, label=lab, lw=1.1)
            key.setdefault("c", {})[lab] = {"edges": e.tolist(), "share": (h / h.sum()).round(4).tolist()}
    M = jload(cdir(run) / "metrics.json")["E29"]
    ax.axvline(M["threshold_prec90"], color=C["ink"], lw=0.7, ls=(0, (3, 2)))
    ax.set_xlim(0.7, 1.0)
    ax.set_xlabel("cosine to nearest campaign", labelpad=1)
    ax.set_ylabel("share", labelpad=1)
    ax.legend(loc="center left", fontsize=6.5, handlelength=1.2, borderaxespad=0.1, labelspacing=0.15)
    panel(ax, "c", "link to known campaigns", fontsize=7)
    key["c"]["threshold_prec90"] = M["threshold_prec90"]
    key["c"]["n_linked"], key["c"]["n_unseen"] = M["n_linked"], M["n_unseen"]
    for a in axs:
        a.tick_params(labelsize=6.5, pad=1)
    fig.tight_layout(w_pad=0.8)
    save(fig, "f13_vtunk", {
        "shows": "(a) novelty of VT-known vs VT-unknown test binaries; (b) 10-NN family attribution precision and "
                 "coverage vs vote-share threshold; (c) cosine of the unseen in-the-wild pool to the nearest campaign",
        "sources": ["e19_block.all_runs() (E19 cache, VT-unknown split runs)",
                    str(cdir(run) / "e29_hist.json"), str(cdir(run) / "metrics.json")],
        "seeds": {"a, b": f"{len(R)} runs", "c": 0}, "values": key})


if __name__ == "__main__":
    main()
