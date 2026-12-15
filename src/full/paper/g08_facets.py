"""G08 small multiples of the E23 robustness edits (S-rand v2, 5 seeds, mean ± SD). Network edits (padding,
fragmentation, timing jitter, sandbox noise, dummy flows): F-pp, F-sp, R p→s MRR (R s→p in the sidecar), and the cosine of the
edited to the clean pcap embedding. Static edits (strip, UPX packing, mollvm and iotobf OLLVM passes): malware recall
at the cal threshold, family accuracy/agreement and the cosine to the clean copy. Dashed line = the unedited value
of the same metric. Source: runs/<F5AGG>/robust_*.json."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, F5AGG, RUNS, robust  # noqa: E402
from full.paper.tops import NETWORK, STATIC, TW, save, style  # noqa: E402

NET = [("padding (B)", ["pad64", "pad256", "pad1024"], ["64", "256", "1k"]),
       ("fragmentation", ["frag2", "frag4"], ["×2", "×4"]),
       ("timing jitter (s)", ["jitter0.5", "jitter2", "jitter10"], ["0.5", "2", "10"]),
       ("sandbox noise (×)", ["noise0.1", "noise0.5", "noise1"], [".1", ".5", "1"]),
       ("dummy flows", ["dummy1", "dummy5", "dummy20"], ["1", "5", "20"])]
NMET = [("F-pp", "F-pp", NETWORK, "o"), ("F-sp", "F-sp", C["aqua"], "D"), ("p2s_isa_MRR", "R p→s MRR", C["violet"], "^"),
        ("cos", "cos to clean", C["ink"], "s")]
SMET = {"recall": ("malware recall", STATIC, "o"), "fam": ("family acc./agree", C["magenta"], "P"),
        "cos": ("cos to clean", C["ink"], "s")}


def line(ax, xs, ms, sd, base, col, mark, label=None):
    ms = np.asarray(ms, float)
    sd = np.asarray(sd, float)
    ax.plot(xs, ms, marker=mark, ms=2.6, color=col, lw=1.0, label=label)
    ax.fill_between(xs, ms - sd, ms + sd, color=col, alpha=0.15, lw=0)
    if base is not None:
        ax.axhline(base, color=col, ls=(0, (3, 2)), lw=0.7, alpha=0.9)


def g(d, k, f="mean"):
    v = (d.get(k) or {}).get(f)
    return np.nan if v is None else v


def main():
    plt = style()
    R = robust("net-srand")
    fig = plt.figure(figsize=(TW, 3.5))
    gt = fig.add_gridspec(1, 5, left=0.085, right=0.99, top=0.95, bottom=0.68, wspace=0.22)
    gb = fig.add_gridspec(1, 4, width_ratios=[0.8, 0.8, 1.0, 2.9], left=0.085, right=0.99, top=0.57, bottom=0.27,
                          wspace=0.22)
    top = [fig.add_subplot(gt[0])]
    top += [fig.add_subplot(gt[i], sharey=top[0]) for i in range(1, 5)]
    bot = [fig.add_subplot(gb[i], sharey=top[0]) for i in range(4)]
    axs = np.empty((2, 5), dtype=object)
    axs[0, :] = top
    axs[1, :4] = bot
    key = {}
    for ax, (title, ks, xl) in zip(top, NET):
        xs = np.arange(len(ks) + 1)
        for mk in ("s2p_isa_MRR",):  # sidecar only (the plot keeps 4 CVD-safe series)
            key.setdefault(title, {})["R s→p MRR"] = dict(zip(["none"] + ks, [g(R["base"], mk)] + [g(R[k], mk) for k in ks]))
        for mk, ml, col, mark in NMET:
            ms = [g(R["base"], mk)] + [g(R[k], mk) for k in ks]
            sd = [g(R["base"], mk, "sd")] + [g(R[k], mk, "sd") for k in ks]
            line(ax, xs, ms, sd, g(R["base"], mk), col, mark, ml)
            key.setdefault(title, {})[ml] = dict(zip(["none"] + ks, np.round(ms, 4).tolist()))
        ax.set_xticks(xs, ["none"] + xl, fontsize=6.5)
        ax.set_title(title, fontsize=7)
    # static facets
    S, P = robust("static-srand"), robust("pairs-srand")
    MO, IO = robust("mollvm-srand"), robust("iotobf-srand")
    ax = axs[1, 0]
    xs = [0, 1, 2]
    rec = [g(S["strip|matched"], "recall_base"), g(S["strip|matched"], "recall"), g(S["strip_rc|matched"], "recall")]
    sd = [g(S["strip|matched"], "recall_base", "sd"), g(S["strip|matched"], "recall", "sd"), g(S["strip_rc|matched"], "recall", "sd")]
    line(ax, xs, rec, sd, rec[0], *SMET["recall"][1:])
    fpr = [g(S["strip|matched"], "FPR_base"), g(S["strip|matched"], "FPR"), g(S["strip_rc|matched"], "FPR")]
    key["strip"] = {"recall": rec, "FPR_iotfw": fpr}
    ax.set_xticks(xs, ["none", "strip", "+rm\nnotes"], fontsize=6.5)
    ax.set_title("strip", fontsize=7)
    ax = axs[1, 1]
    xs = [0, 1]
    a = P["all"]
    line(ax, xs, [g(a, "recall_unpacked"), g(a, "recall_packed")], [g(a, "recall_unpacked", "sd"), g(a, "recall_packed", "sd")],
         g(a, "recall_unpacked"), *SMET["recall"][1:])
    ax.plot([1], [g(a, "family_agree")], marker="P", ms=3, color=C["magenta"], lw=0)
    ax.plot([1], [g(a, "cos_mean")], marker="s", ms=2.8, color=C["ink"], lw=0)
    key["upx"] = {"recall_unpacked": g(a, "recall_unpacked"), "recall_packed": g(a, "recall_packed"),
                  "family_agree": g(a, "family_agree"), "cos_mean": g(a, "cos_mean"), "n": g(a, "n")}
    ax.set_xticks(xs, ["unpacked", "UPX"], fontsize=6.5)
    ax.set_xlim(-0.4, 1.4)
    ax.set_title("UPX packing", fontsize=7)
    ax = axs[1, 2]
    ks = [k for k in ("none", "bcf", "fla", "split", "sub") if f"mollvm|{k}" in MO]
    xs = np.arange(len(ks))
    for mk, nm in (("recall", "recall"), ("family_acc", "fam"), ("cos_to_none_mean", "cos")):
        ms = [g(MO[f"mollvm|{k}"], mk) for k in ks]
        sd = [g(MO[f"mollvm|{k}"], mk, "sd") for k in ks]
        line(ax, xs, ms, sd, ms[0], *SMET[nm][1:])
        key.setdefault("mollvm", {})[mk] = dict(zip(ks, ms))
    ax.set_xticks(xs, ks, fontsize=6.5, rotation=90)
    ax.set_title("OLLVM-style passes", fontsize=7)
    ax = axs[1, 3]
    ks = ["none"] + sorted(x.split("|")[1] for x in IO if x.startswith("iotobf|") and x not in ("iotobf|all", "iotobf|none"))
    xs = np.arange(len(ks))
    for mk, nm in (("recall", "recall"), ("family_acc", "fam")):
        ms = [g(IO[f"iotobf|{k}"], mk) for k in ks]
        sd = [g(IO[f"iotobf|{k}"], mk, "sd") for k in ks]
        line(ax, xs, ms, sd, ms[0], *SMET[nm][1:])
        key.setdefault("iotobf", {})[mk] = dict(zip(ks, ms))
    ax.set_xticks(xs, ks, fontsize=6.5, rotation=90)
    ax.tick_params(axis="x", pad=1)
    ax.set_title("IoT obfuscator passes", fontsize=7)
    for a_ in top + bot:
        a_.set_ylim(0, 1.04)
        a_.grid(axis="x", visible=False)
        if a_ not in (top[0], bot[0]):
            plt.setp(a_.get_yticklabels(), visible=False)
    axs[0, 0].set_ylabel("pcap edits")
    axs[1, 0].set_ylabel("static edits")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=m, ms=2.6, lw=1, label=l) for _, l, c, m in NMET]
    h += [Line2D([], [], color=c, marker=m, ms=2.6, lw=1, label=l) for l, c, m in list(SMET.values())[:2]]
    h = [x for x in h if x.get_label() != "cos to clean"] + [Line2D([], [], color=C["ink"], marker="s", ms=2.6, lw=1,
                                                                      label="cos to clean copy")]
    h += [Line2D([], [], color=C["ink2"], ls=(0, (3, 2)), lw=0.7, label="unedited value")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, -0.01), columnspacing=1.0)
    save(fig, "g08_facets", {
        "shows": "robustness edits as small multiples, random split; band = ±1 SD over 5 seeds; dashed = unedited value",
        "sources": [str(RUNS / F5AGG / f"robust_{n}.json") for n in ("net-srand", "static-srand", "pairs-srand",
                                                                     "mollvm-srand", "iotobf-srand")],
        "seeds": [0, 1, 2, 3, 4], "values": key,
        "note": "strip panel: matched units; '+rm notes' = strip and remove .comment/.note; UPX: iotmalx pairs; family agreement and cosine are between the packed and the unpacked copy; iotobf has no clean "
                "reference copy, so no cosine; iotobf 'none' = the iotobf build without an obfuscation pass"})


if __name__ == "__main__":
    main()
