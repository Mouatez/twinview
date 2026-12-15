"""G10 alluvial of F-ps (fam3): the family head is fit on the pcap embeddings (fit view p) and predicts the family of
the static test units (query view s). Left: true AVClass family of the test binary; right: family predicted from the
pcap-fit head. (a) all static fam3 test units, (b) the paired test binaries only. Val-chosen model (mean over seeds),
stored test predictions of the 5 S-rand v2 seeds; band width = mean count per seed."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import CLF, FAM_COL, SRAND, jsonl, rp, units, val_pick, xeval_dir  # noqa: E402
from full.paper.g09_sankey import sankey  # noqa: E402
from full.paper.tops import FAM_T, TW, panel, save, style  # noqa: E402

FAMS = ["gafgyt", "mirai", "tsunami"]


def main():
    plt = style()
    runs = [rp(r) for r in SRAND]
    model = val_pick(runs, "F-ps@fam3", "macroF1", CLF)
    cnt = {"all": Counter(), "paired": Counter()}
    srcs = []
    for run in runs:
        U = units(run)
        d = xeval_dir(str(run), "test")
        srcs.append(str(d / "preds.jsonl.gz"))
        for rec in jsonl(d / "preds.jsonl.gz"):
            if rec["task"] == "F-ps@fam3" and rec["model"] == model and rec["part"] == "test":
                cnt["all"][(rec["y"], rec["pred"])] += 1
                if U.get(rec["unit"], {}).get("corpus") == "paired":
                    cnt["paired"][(rec["y"], rec["pred"])] += 1
    fig, axs = plt.subplots(1, 2, figsize=(TW, 2.5))
    key = {}
    for ax, (k, title) in zip(axs, (("all", "all static test binaries (3 families)"), ("paired", "paired test binaries"))):
        c = {kk: v / len(runs) for kk, v in cnt[k].items()}
        L = {f: round(sum(v for (t, p), v in c.items() if t == f)) for f in FAMS}
        Rr = {f: round(sum(v for (t, p), v in c.items() if p == f)) for f in FAMS}
        flows = [(f"{t} ", f"{p}", round(c.get((t, p), 0)), t) for t in FAMS for p in FAMS if round(c.get((t, p), 0)) > 0]
        tot = sum(L.values())
        sankey(ax, [[(f"{f} ", L[f]) for f in FAMS], [(f, Rr[f]) for f in FAMS]], flows,
               {f: FAM_T[f] for f in FAMS}, scale=0.85 / tot, gap=0.04, xs=[0.24, 0.76], label_side={0: "left", 1: "right"})
        ax.set_ylim(-0.1, 1.0)
        ax.text(0.24, -0.04, "true family", ha="center", va="top", fontsize=6, color="#666666")
        ax.text(0.76, -0.04, "predicted by the\npcap-fit head", ha="center", va="top", fontsize=6, color="#666666")
        panel(ax, "ab"[k == "paired"], title)
        recall = {f: (c.get((f, f), 0) / max(1e-9, sum(v for (t, p), v in c.items() if t == f))) for f in FAMS}
        key[k] = {"mean_count_per_seed": {f"{t}->{p}": round(v, 1) for (t, p), v in sorted(c.items())},
                  "recall_per_family": recall,
                  "mirai_as_gafgyt_share": c.get(("mirai", "gafgyt"), 0) / max(1e-9, sum(v for (t, p), v in c.items() if t == "mirai"))}
    fig.tight_layout(w_pad=1.5)
    save(fig, "g10_alluvial", {
        "shows": "F-ps fam3 flow: true family of the static test unit -> family predicted by the pcap-fit head",
        "model": model, "sources": srcs, "seeds": [0, 1, 2, 3, 4], "values": key,
        "note": "band width = mean count per seed (rounded); val-chosen model"})


if __name__ == "__main__":
    main()
