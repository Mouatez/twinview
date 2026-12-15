"""G17 family confusion and calibration (E7), random-split test, 5 seeds pooled (paper version of F5).
(a-d) row-normalised confusion matrices of the family tasks F-ss, F-pp, F-sp, F-ps (gafgyt, mirai, tsunami; the
val-chosen downstream model per task, as in T4); (e) reliability of the same predictions: accuracy of the top
label vs its probability in 10 equal-width bins (bins with >= 20 predictions), with the expected calibration error
(ECE, weighted mean |accuracy - confidence| over all bins). Source: xeval-2 (test pass) preds.jsonl.gz."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, CLF, SRAND, jsonl, rp, val_pick, xeval_dir  # noqa: E402
from full.paper.tops import NETWORK, STATIC, TW, panel, save, style  # noqa: E402

CL = ["gafgyt", "mirai", "tsunami"]
TASKS = [("F-ss", STATIC), ("F-pp", NETWORK), ("F-sp", C["aqua"]), ("F-ps", C["ink"])]
NB, MIN_BIN = 10, 20


def main():
    plt = style()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9cc3ef", C["blue"], "#0b3d78"])
    runs = [rp(r) for r in SRAND]
    want = {f"{t}@fam3" for t, _ in TASKS}
    model = {t: val_pick(runs, f"{t}@fam3", "macroF1", CLF) for t, _ in TASKS}
    cm = {t: np.zeros((3, 3)) for t, _ in TASKS}
    conf = {t: [] for t, _ in TASKS}
    hit = {t: [] for t, _ in TASKS}
    srcs = []
    for r in runs:
        f = xeval_dir(str(r), "test") / "preds.jsonl.gz"
        srcs.append(str(f))
        for p in jsonl(f):
            if p["task"] not in want or p["part"] != "test":
                continue
            t = p["task"].split("@")[0]
            if p["model"] != model[t] or p["y"] not in CL or p["pred"] not in CL:
                continue
            cm[t][CL.index(p["y"]), CL.index(p["pred"])] += 1
            conf[t].append(max(p["proba"]))
            hit[t].append(p["pred"] == p["y"])
    fig = plt.figure(figsize=(TW, 2.25))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.25], left=0.105, right=0.985, top=0.86, bottom=0.25,
                          wspace=0.16)
    key = {}
    for k, (t, col) in enumerate(TASKS):
        ax = fig.add_subplot(gs[k])
        n = cm[t].sum(1, keepdims=True)
        cn = cm[t] / np.maximum(1, n)
        ax.imshow(cn, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cn[i, j]:.2f}".replace("0.", ".").replace("1.00", "1"), ha="center", va="center",
                        fontsize=6.5, color="white" if cn[i, j] > 0.55 else C["ink"])
        ax.set_xticks(range(3), CL, rotation=45, ha="right", rotation_mode="anchor", fontsize=6.5)
        ax.set_yticks(range(3), CL if k == 0 else [], fontsize=6.5)
        ax.tick_params(length=0, pad=1.5)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        npr = int(round(cm[t].sum() / len(runs)))
        panel(ax, "abcd"[k], f"{t} ({npr:,})", fontsize=7)
        if k == 0:
            ax.set_ylabel("true family", labelpad=1)
        ax.set_xlabel("predicted", labelpad=1)
        key[t] = {"model": model[t], "row_normalised": {CL[i]: dict(zip(CL, cn[i].round(4).tolist())) for i in range(3)},
                  "counts_pooled": {CL[i]: dict(zip(CL, cm[t][i].astype(int).tolist())) for i in range(3)},
                  "n_per_seed": npr}
    # (e) reliability
    ax = fig.add_subplot(gs[4])
    ax.plot([0, 1], [0, 1], color=C["ink2"], lw=0.6, ls=(0, (3, 2)))
    edges = np.linspace(0, 1, NB + 1)
    for t, col in TASKS:
        c, h = np.asarray(conf[t]), np.asarray(hit[t], float)
        b = np.clip(np.digitize(c, edges[1:-1]), 0, NB - 1)
        xs, ys, ece = [], [], 0.0
        for i in range(NB):
            m = b == i
            if m.sum() == 0:
                continue
            ece += m.sum() / len(c) * abs(h[m].mean() - c[m].mean())
            if m.sum() >= MIN_BIN:
                xs.append(c[m].mean())
                ys.append(h[m].mean())
        ax.plot(xs, ys, color=col, marker="o", ms=2.6, lw=1.0, label=f"{t}  {ece:.3f}")
        key[t].update({"ece": float(ece), "reliability": {"conf": xs, "acc": ys}, "n_pooled": int(len(c)),
                       "share_conf_ge_0.9": float((c >= 0.9).mean())})
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("top-label probability", labelpad=1)
    ax.set_ylabel("accuracy", labelpad=1)
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.tick_params(labelsize=6.5, pad=1)
    ax.legend(loc="lower right", fontsize=6.5, handlelength=1.0, handletextpad=0.3, labelspacing=0.15,
              borderaxespad=0.1, title="ECE", title_fontsize=6.5)
    panel(ax, "e", "reliability", fontsize=7)
    save(fig, "g17_confusion", {
        "shows": "row-normalised family confusion (gafgyt, mirai, tsunami) of F-ss, F-pp, F-sp, F-ps and the "
                 "reliability of their top-label probability, random-split test, 5 seeds pooled",
        "sources": srcs, "seeds": [0, 1, 2, 3, 4], "pooled": "5 seeds pooled",
        "def": f"val-chosen model per task (mean val macro-F1 over seeds); reliability: {NB} equal-width bins, "
               f"bins with >= {MIN_BIN} predictions drawn; ECE over all bins", "values": key,
        "note": "panel titles: test units per seed"})


if __name__ == "__main__":
    main()
