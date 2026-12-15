"""F10 case study: one C2 campaign whose binaries span several ISAs, with their traffic, in the shared space
(f-srand-jv3-s0). (a) PCA of the shared space (campaign binaries, their runs, a background sample);
(b) cosine of each campaign binary to each campaign run. Campaign = the cross-ISA case of explain-cases-2."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FULL, SRAND, jload, rp, save, style, units  # noqa: E402

MK = {"arm": "o", "mips": "s", "mipsel": "D", "x86": "^", "x86_64": "v", "ppc": "P"}


def main():
    plt = style()
    from sklearn.decomposition import PCA
    run = rp(SRAND[0])
    S = jload(run / "explain-cases-2" / "samples.json")
    case = next(s for s in S if s.get("role") == "cross_isa_campaign")
    mem = [m for m in case["members"] if m.get("runs")]
    ids_s, ids_n = jload(run / "ids_static.json"), jload(run / "ids_net.json")
    Xs, Xn = np.load(run / "emb_static.npy"), np.load(run / "emb_net.npy")
    Xs /= np.linalg.norm(Xs, axis=1, keepdims=True)
    Xn /= np.linalg.norm(Xn, axis=1, keepdims=True)
    si, ni = {u: i for i, u in enumerate(ids_s)}, {u: i for i, u in enumerate(ids_n)}
    U = units(run)
    rng = np.random.default_rng(0)
    bg_s = [u for u in ids_s if U.get(u, {}).get("part") == "test" and U[u].get("corpus") == "paired"]
    bg_n = [u for u in ids_n if U.get(u, {}).get("part") == "test" and U[u].get("active") == 1]
    bg_s = list(rng.choice(bg_s, min(600, len(bg_s)), replace=False))
    bg_n = list(rng.choice(bg_n, min(400, len(bg_n)), replace=False))
    ms = [m["static"] for m in mem]
    mr = [m["runs"][0] for m in mem]
    A = np.vstack([Xs[[si[u] for u in bg_s]], Xn[[ni[u] for u in bg_n]], Xs[[si[u] for u in ms]], Xn[[ni[u] for u in mr]]])
    P = PCA(2, random_state=0).fit_transform(A)
    nb_s, nb_n, k = len(bg_s), len(bg_n), len(ms)
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.8), gridspec_kw={"width_ratios": [1.25, 1]})
    a.scatter(P[:nb_s, 0], P[:nb_s, 1], s=3, c=C["light"], label="other test binaries", rasterized=True)
    a.scatter(P[nb_s:nb_s + nb_n, 0], P[nb_s:nb_s + nb_n, 1], s=3, c="#f6c9b2", label="other test runs", rasterized=True)
    ps, pr = P[nb_s + nb_n:nb_s + nb_n + k], P[nb_s + nb_n + k:]
    for i, m in enumerate(mem):
        a.plot([ps[i, 0], pr[i, 0]], [ps[i, 1], pr[i, 1]], color=C["ink2"], lw=0.5)
        a.scatter(*ps[i], marker=MK.get(m["isa"], "o"), s=30, c=C["blue"], edgecolors="white", linewidths=0.6, zorder=3)
        a.scatter(*pr[i], marker=MK.get(m["isa"], "o"), s=30, c=C["orange"], edgecolors="white", linewidths=0.6, zorder=3)
    for isa in sorted({m["isa"] for m in mem}):
        a.scatter([], [], marker=MK.get(isa, "o"), c=C["ink2"], s=20, label=isa)
    a.scatter([], [], c=C["blue"], s=20, label=f"campaign {case['campaign']} binary")
    a.scatter([], [], c=C["orange"], s=20, label="its sandbox run")
    a.legend(fontsize=5.5, loc="best", ncol=2, markerscale=0.9)
    a.set_xticks([])
    a.set_yticks([])
    a.set_title(f"(a) campaign {case['campaign']} ({mem[0]['family']}) in the shared space (PCA)", loc="left")
    Cm = Xs[[si[u] for u in ms]] @ Xn[[ni[u] for u in mr]].T
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9cc3ef", "#257de0", "#0b3d78"])
    im = b.imshow(Cm, cmap=cmap, vmin=0.7, vmax=1)
    for i in range(k):
        for j in range(k):
            b.text(j, i, f"{Cm[i, j]:.2f}", ha="center", va="center", fontsize=5,
                   color="white" if Cm[i, j] > 0.88 else "#191919", fontweight="bold" if i == j else "normal")
    lab = [f"{m['isa']}" for m in mem]
    b.set_xticks(range(k), lab, rotation=45, fontsize=6)
    b.set_yticks(range(k), lab, fontsize=6)
    bgc = float(np.median(Xs[[si[u] for u in bg_s]] @ Xn[[ni[u] for u in bg_n]].T))
    b.set_xlabel(f"campaign runs (pcap); median cosine of random test pairs {bgc:.2f}")
    b.set_ylabel("campaign binaries (static)")
    b.grid(False)
    b.set_title("(b) cosine binary ↔ run (diagonal = own run)", loc="left")
    fig.colorbar(im, ax=b, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save(fig, "f10_campaign")


if __name__ == "__main__":
    main()
