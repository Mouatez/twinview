"""F12 scaling (E18): (a) test metrics vs training size (12.5/25/50/100 % of the paired train part, 1 seed each;
100 % = f-srand-jv3-s0); (b) p->s MRR vs gallery size: the own binary among N random distractor binaries
(any ISA; paired + iotmal static units of all parts), from the embeddings of the 5 main S-rand runs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import (C, CLF, FULL, SRAND, cell, get, jload, metrics, rp, save, style,  # noqa: E402
                               group, units)


def main():
    plt = style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.3))
    fr = [(0.125, group("xv-f-srand-frac0.125-jv3", range(1))), (0.25, group("xv-f-srand-frac0.25-jv3", range(1))),
          (0.5, group("xv-f-srand-frac0.5-jv3", range(1))), (1.0, [rp(SRAND[0])])]
    fr = [(f, r) for f, r in fr if r]
    xs = [f for f, _ in fr]
    for task, met, lab, col, fixed in (("F-ps@fam3", "macroF1", "F-ps fam3", C["aqua"], None),
                                       ("F-ss@fam3", "macroF1", "F-ss fam3", C["orange"], None),
                                       ("D-ps", "F1", "D-ps F1 (q100)", C["blue"], "proto-q100")):
        ys = [cell(r, task, met, CLF, None, fixed=fixed)[2] for _, r in fr]
        a.plot(xs, ys, marker="o", ms=3, color=col, label=lab)
    ys = [get(metrics(str(r[0])), "R", "p2s|same_isa", "MRR") for _, r in fr]
    a.plot(xs, ys, marker="o", ms=3, color=C["violet"], label="R p→s MRR")
    a.set_xscale("log", base=2)
    a.set_xticks(xs, [f"{int(f * 100) if f >= 0.25 else f * 100:g} %" for f in xs])
    a.set_xlabel("share of the paired train binaries (1 seed)")
    a.set_ylim(0, 1)
    a.set_title("(a) training size", loc="left")
    a.legend(fontsize=6, loc="center right")
    # (b) gallery scaling
    sizes = [10, 30, 100, 300, 1000, 3000, 10000, 30000]
    curves = []
    for r in [rp(x) for x in SRAND]:
        U = units(r)
        ids_s, ids_n = jload(r / "ids_static.json"), jload(r / "ids_net.json")
        Xs, Xn = np.load(r / "emb_static.npy"), np.load(r / "emb_net.npy")
        Xs /= np.linalg.norm(Xs, axis=1, keepdims=True)
        Xn /= np.linalg.norm(Xn, axis=1, keepdims=True)
        si = {u: i for i, u in enumerate(ids_s)}
        q = [(i, si[U[u]["bin"]]) for i, u in enumerate(ids_n)
             if U.get(u, {}).get("part") == "test" and U[u].get("active") == 1 and U[u].get("bin") in si]
        pool = np.array([si[u] for u in ids_s if U.get(u, {}).get("label") == 1 and U[u].get("corpus") in ("paired", "iotmal")])
        rng = np.random.default_rng(0)
        own = np.array([Xn[i] @ Xs[j] for i, j in q])
        Sall = Xn[[i for i, _ in q]] @ Xs[pool].T
        own_pos = {j: np.where(pool == j)[0] for _, j in q}
        c = []
        for n in sizes:
            rr = []
            for k, (i, j) in enumerate(q):
                pick = rng.choice(len(pool), min(n, len(pool) - 1), replace=False)
                pick = pick[~np.isin(pick, own_pos[j])]
                s = Sall[k, pick]
                rr.append(1 / (1 + (s > own[k]).sum() + 0.5 * (s == own[k]).sum()))
            c.append(np.mean(rr))
        curves.append(c)
    curves = np.array(curves)
    b.errorbar(sizes, curves.mean(0), yerr=curves.std(0, ddof=1), marker="o", ms=3, capsize=2, color=C["blue"],
               label=f"ours, p→s ({len(curves)} seeds)")
    b.set_xscale("log")
    b.set_xlabel("distractor binaries in the gallery (any ISA)")
    b.set_ylabel("MRR")
    b.set_ylim(0, 1)
    b.set_title("(b) gallery size", loc="left")
    b.legend(fontsize=6)
    fig.tight_layout()
    save(fig, "f12_scaling")


if __name__ == "__main__":
    main()
