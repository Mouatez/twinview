"""G21 retrieval vs gallery size (E18, paper version of F12 (b)): R p→s MRR when the own binary of an active test pcap
is ranked among N random distractor binaries (any ISA; paired + iotmal malware static units of all parts), for
TwinView (5 random-split seeds) and the frozen encoder (1 run). Mean ± SD over the runs; ties count half; the
distractor draw uses rng 0 per run (as in F12). Sources: emb_static.npy, emb_net.npy, ids_*.json, units.jsonl."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, SRAND, X0, jload, rp, units  # noqa: E402
from full.paper.tops import HW, STATIC, nm, save, style  # noqa: E402

SIZES = [10, 30, 100, 300, 1000, 3000, 10000, 30000]


def curve(r):
    U = units(r)
    ids_s, ids_n = jload(r / "ids_static.json"), jload(r / "ids_net.json")
    Xs = np.load(r / "emb_static.npy").astype(np.float32)
    Xn = np.load(r / "emb_net.npy").astype(np.float32)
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
    for n in SIZES:
        rr = []
        for k, (i, j) in enumerate(q):
            pick = rng.choice(len(pool), min(n, len(pool) - 1), replace=False)
            pick = pick[~np.isin(pick, own_pos[j])]
            s = Sall[k, pick]
            rr.append(1 / (1 + (s > own[k]).sum() + 0.5 * (s == own[k]).sum()))
        c.append(float(np.mean(rr)))
    return c, len(q), len(pool)


def main():
    plt = style()
    fig, ax = plt.subplots(figsize=(HW, 2.0))
    key, srcs = {}, []
    for name, runs, col, mk in ((nm("ours"), [rp(x) for x in SRAND], STATIC, "o"), (nm("X0"), [rp(X0)], C["gray"], "s")):
        cs, nq, npool = [], None, None
        for r in runs:
            c, nq, npool = curve(r)
            cs.append(c)
            srcs.append(r.name)
        cs = np.array(cs)
        m = cs.mean(0)
        sd = cs.std(0, ddof=1) if len(cs) > 1 else np.zeros_like(m)
        ax.plot(SIZES, m, marker=mk, ms=3, color=col, lw=1.1, label=f"{name} ({len(cs)} run{'s' if len(cs) > 1 else ''})")
        ax.fill_between(SIZES, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=col, alpha=0.18, lw=0)
        key[name] = {"sizes": SIZES, "mean": m.round(4).tolist(), "sd": sd.round(4).tolist(),
                     "per_run": cs.round(4).tolist(), "n_queries": nq, "n_pool": npool}
    ax.set_xscale("log")
    ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1k", "10k"])
    ax.minorticks_off()
    ax.set_xlabel("distractor binaries in the gallery (any ISA)", labelpad=1)
    ax.set_ylabel("R p→s MRR", labelpad=1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.4, borderaxespad=0.1)
    fig.tight_layout()
    save(fig, "g21_scaling", {
        "shows": "R p→s MRR vs number of random distractor binaries, TwinView vs frozen encoder, random-split test",
        "sources": [f"{r}/emb_static.npy, emb_net.npy, ids_*.json, units.jsonl" for r in srcs],
        "seeds": {"TwinView": [0, 1, 2, 3, 4], "frozen encoder": [0]}, "values": key,
        "def": "query = active test pcap; gallery = own binary + N random malware binaries (paired + iotmal, any part, "
               "any ISA); rank with ties counted half; rng 0 per run"})


if __name__ == "__main__":
    main()
