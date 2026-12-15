"""F15 attribution (E27): top integrated-gradient words of two case studies (static and network view, target =
the partner view embedding), words that match a known Mirai/Gafgyt signature marked; signature share of the top-20
tokens vs the base rate and the IG share per feature group over 200 test samples (3 seeds).
Sources: f-srand-jv3-s0/explain-cases-2/tokens.jsonl.gz, runs/<F5AGG>/f5_f-srand-jv3.json (E27)."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FULL, SRAND, f5m, jload, jsonl, rp, save, style  # noqa: E402


def top_words(rec, k=10):
    ig, words, sig, grp = rec["ig"], rec["word"], rec["sig"], rec["group"]
    agg, hit = defaultdict(float), defaultdict(bool)
    for i, w in enumerate(words):
        if not w or grp[i] == "prefix" or not w.strip('{}":,[] '):
            continue
        agg[w] += ig[i]
        hit[w] |= bool(sig[i])
    top = sorted(agg.items(), key=lambda x: -x[1])[:k]
    return [(w[:28], v, hit[w]) for w, v in top]


def main():
    plt = style()
    run = rp(SRAND[0])
    d = run / "explain-cases-2"
    S = {str(s["sample"]): s for s in jload(d / "samples.json")}
    toks = defaultdict(dict)
    for r in jsonl(d / "tokens.jsonl.gz"):
        toks[str(r["sample"])][r["view"]] = r
    cases = [s for s in ("0", "1") if s in toks][:2]
    fig, axs = plt.subplots(2, 3, figsize=(FULL, 4.0), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for row, sid in enumerate(cases):
        for col, view in enumerate(("static", "network")):
            ax = axs[row, col]
            rec = toks[sid].get(view)
            if rec is None:
                ax.axis("off")
                continue
            tw = top_words(rec)
            y = np.arange(len(tw))[::-1]
            ax.barh(y, [v for _, v, _ in tw], color=[C["orange"] if h else C["blue"] for _, _, h in tw], height=0.7)
            ax.set_yticks(y, [w for w, _, _ in tw], fontsize=5.5)
            role = S.get(sid, {}).get("role", "").replace("_", " ")
            ax.set_title(f"({'ab'[row]}{col + 1}) {role}, {rec['family']}: {view}", loc="left", fontsize=6.5)
            ax.set_xlabel("integrated gradients (sum per word)", fontsize=6)
            ax.grid(axis="y", visible=False)
    M = f5m("srand")
    ax = axs[0, 2]
    cats = ["scanner", "source_fn", "credential", "attack_cmd", "any"]
    x = np.arange(len(cats))
    for i, (view, col) in enumerate((("static", C["blue"]), ("network", C["aqua"]))):
        top = [M.get(f"E27/signature/{view}/{c}/top_ig", {}).get("mean", 0) for c in cats]
        sd = [M.get(f"E27/signature/{view}/{c}/top_ig", {}).get("sd", 0) for c in cats]
        base = [M.get(f"E27/signature/{view}/{c}/base_rate", {}).get("mean", 0) for c in cats]
        ax.bar(x + (i - 0.5) * 0.38, top, 0.36, yerr=sd, color=col, label=f"{view}: top-20 IG", capsize=1.5)
        ax.scatter(x + (i - 0.5) * 0.38, base, marker="_", s=60, color=C["ink"], zorder=3,
                   label="base rate" if i == 0 else None)
    ax.set_xticks(x, ["scanner", "source fn", "credential", "attack cmd", "any"], fontsize=5.5, rotation=35, ha="right")
    ax.set_ylabel("share of tokens")
    ax.set_title("(c) signature match, 200 samples × 3 seeds", loc="left", fontsize=6.5)
    ax.legend(fontsize=5.5)
    ax = axs[1, 2]
    groups = [(k.split("/")[-1], v["mean"], v["sd"]) for k, v in M.items()
              if k.startswith("E27/group_ig_share/") and k.split("/")[-1]]
    groups.sort(key=lambda g: (g[0] not in ("endpoints", "protocols"), -g[1]))
    y = np.arange(len(groups))[::-1]
    net = {"endpoints", "protocols"}
    ax.barh(y, [g[1] for g in groups], xerr=[g[2] for g in groups],
            color=[C["aqua"] if g[0] in net else C["blue"] for g in groups], height=0.7, error_kw={"capsize": 1})
    ax.set_yticks(y, [g[0].replace("_", " ") for g in groups], fontsize=6)
    ax.set_xlabel("share of |IG| per view")
    ax.set_title("(d) IG share per feature group", loc="left", fontsize=6.5)
    ax.grid(axis="y", visible=False)
    fig.text(0.01, 0.005, "orange bars: word matches a known Mirai/Gafgyt marker (scanner, credential, attack command, "
             "source function)", fontsize=6, color=C["ink2"])
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save(fig, "f15_attrib")


if __name__ == "__main__":
    main()
