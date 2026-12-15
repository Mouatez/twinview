"""G19 open set and new data (E12, E16), random split, 5 seeds (mean ± SD), from the F5 aggregate.
(a) E12 open-set AUROC per held-out family: novelty score of the test units of a family that no head saw in
    training (hajime, three malware-source families, 'other') against the known-family test units; static and
    network view, two scorers (10-NN distance, prototype distance).
(b) E16 family recall on new binaries first seen in 2021-22 (iotmal, not in any split) and (c) on the malware-source
    corpus, per family and family head: 10-NN over all train binaries, 10-NN over the paired train binaries, 10-NN
    over the train pcaps (cross-view), prototypes of the train pcaps, LR on the paired train binaries.
Source: runs/<F5AGG>/f5_f-srand-jv3.json keys E12/*, E16-2122/*, E16-msrc/*."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, F5AGG, RUNS, f5m  # noqa: E402
from full.paper.tops import NETWORK, STATIC, TW, panel, save, style  # noqa: E402

OPEN = [("hajime", "hajime"), ("msrc:redmenshen", "redmenshen"), ("msrc:pnscan", "pnscan"),
        ("msrc:lightaidra", "lightaidra"), ("other", "other families")]
SCORER = [("k10", "o", "10-NN distance"), ("proto", "s", "prototype distance")]
HEADS = [("knn10-all", C["blue"], "o", "10-NN, all binaries"), ("knn10-paired", C["aqua"], "D", "10-NN, paired binaries"),
         ("lr-paired", C["violet"], "P", "LR, paired binaries"), ("knn10-pcap", C["orange"], "s", "10-NN, pcaps"),
         ("cproto-pcap", C["ink"], "^", "prototypes, pcaps")]
NEW = [("E16-2122/iotmal_seen_2122|new", "b", "new binaries 2021-22", ["gafgyt", "mirai", "tsunami"]),
       ("E16-msrc/msrc_evalparts_srand|new", "c", "malware-source corpus", ["gafgyt", "mirai"])]


def g(M, k):
    v = M.get(k)
    return (v["mean"], v["sd"]) if v else (np.nan, np.nan)


def main():
    plt = style()
    M = f5m("srand")
    fig, axs = plt.subplots(1, 3, figsize=(TW, 2.4), gridspec_kw={"width_ratios": [1.1, 1, 0.9]})
    key = {"a": {}, "b": {}, "c": {}}
    # (a) open-set AUROC
    ax = axs[0]
    rows = []
    for view, col in (("static", STATIC), ("network", NETWORK)):
        for fam, lab in OPEN:
            n = M.get(f"E12/{view}/k10/{fam}/n")
            if n:
                rows.append((view, fam, lab, col, int(n["mean"])))
    y = np.arange(len(rows))[::-1].astype(float)
    nst = sum(r[0] == "static" for r in rows)
    y[nst:] -= 0.6
    for yi, (view, fam, lab, col, n) in zip(y, rows):
        for j, (sc, mk, sl) in enumerate(SCORER):
            m, s = g(M, f"E12/{view}/{sc}/{fam}/AUROC")
            off = (j - 0.5) * 0.28
            ax.errorbar([m], [yi + off], xerr=[s], fmt=mk, ms=3.2, color=col, mfc=col if sc == "k10" else "white",
                        mew=0.9, capsize=1.2, lw=0.8)
            key["a"].setdefault(f"{view}/{lab}", {"n": n})[sl] = {"mean": m, "sd": s}
    ax.set_yticks(y, [f"{lab} ({n})" for _, _, lab, _, n in rows], fontsize=6.5)
    ax.axvline(0.5, color=C["ink2"], lw=0.6, ls=(0, (3, 2)))
    ax.set_xlim(0.3, 1.03)
    ax.set_xlabel("open-set AUROC", labelpad=1)
    ax.grid(axis="y", visible=False)
    sep, lo, hi = (y[nst - 1] + y[nst]) / 2, y[-1] - 1.1, y[0] + 0.6
    ax.axhline(sep, color=C["ink2"], lw=0.5)  # separator between the views
    for (y0, y1), lab, col in (((sep, hi), "static", STATIC), ((lo, sep), "network", NETWORK)):
        ax.text(1.06, (y0 + y1) / 2, lab, transform=ax.get_yaxis_transform(), rotation=270, ha="left",
                va="center", fontsize=6.5, color=col)
    ax.set_ylim(lo, hi)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=C["ink2"], marker=mk, mfc=C["ink2"] if sc == "k10" else "white", lw=0, ms=3.2,
                 label=sl) for sc, mk, sl in SCORER]
    panel(ax, "a", "unseen families", fontsize=7)
    # (b, c) family recall on new data
    for ax, (pre, tag, title, fams) in zip(axs[1:], NEW):
        yy = np.arange(len(fams))[::-1].astype(float)
        for j, (h, col, mk, hl) in enumerate(HEADS):
            off = (j - (len(HEADS) - 1) / 2) * 0.14
            for yi, f in zip(yy, fams):
                m, s = g(M, f"{pre}/family/{h}/recall/{f}")
                ax.errorbar([m], [yi + off], xerr=[s], fmt=mk, ms=3.0, color=col, capsize=1.0, lw=0.7,
                            label=hl if f == fams[0] else None)
                key[tag].setdefault(f, {})[hl] = {"mean": m, "sd": s}
        nn = {f: int(g(M, f"{pre}/family/knn10-all/n_class/{f}")[0]) for f in fams}
        ax.set_yticks(yy, [f"{f} ({nn[f]:,})" for f in fams], fontsize=6.5)
        ax.set_ylim(yy[-1] - 0.5, yy[0] + 0.5)
        ax.set_xlim(0.3, 1.03)
        ax.set_xlabel("family recall", labelpad=1)
        ax.grid(axis="y", visible=False)
        det = g(M, f"{pre}/recall_cal")[0]
        key[tag]["_n_class"] = nn
        key[tag]["_detection_recall_cal"] = det
        key[tag]["_macroF1"] = {hl: g(M, f"{pre}/family/{h}/macroF1")[0] for h, _, _, hl in HEADS}
        panel(ax, tag, title, fontsize=7)
    h, l_ = axs[1].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.66, -0.01), handletextpad=0.1,
               columnspacing=0.7, title="family head (b, c)", title_fontsize=6.5)
    fig.legend(handles=hs, loc="lower center", ncol=1, fontsize=6.5, bbox_to_anchor=(0.16, -0.01), handletextpad=0.1,
               title="novelty score (a)", title_fontsize=6.5)
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.8)
    save(fig, "g19_openset", {
        "shows": "(a) open-set AUROC per unseen family, static and network view, 10-NN and prototype scorers; "
                 "(b, c) family recall per family and head on new 2021-22 binaries and on the malware-source corpus",
        "sources": [str(RUNS / F5AGG / "f5_f-srand-jv3.json")], "seeds": [0, 1, 2, 3, 4], "values": key,
        "note": "mean ± SD over 5 seeds; (a) n = held-out test units per family; (b, c) n = binaries per family; "
                "'new' = binaries not in any split"})


if __name__ == "__main__":
    main()
