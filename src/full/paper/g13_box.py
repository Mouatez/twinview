"""G13 boxplots of the per-seed attack success rate (G1: evade the detector) at the token budgets 16 / 64 / 256, per
attack (A0, A1, A2, A3, Ar) and defence (none, mitigation retrain, D1, D1g, D2). The attacker knows the defence.
Source: metrics.json of each seed's attack dir (3 seeds; the same files as e31.json). A0 exists only without a
defence; the mitigation runs have no Ar run. D1g = the D1g-specific candidate filter (Ar: the d1g run)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, SRAND, group, rp  # noqa: E402
from full.paper.tops import DEFENCE, TW, nm, save, style  # noqa: E402

ATK = ["A0", "A1", "A2", "A3", "Ar"]
BUD = [16, 64, 256]
DEF = [("none", C["ink"], ["adv-v2-{a}", "adv-{a}"], "main"), ("mitigation", C["yellow"], ["adv-v2-{a}", "adv-{a}"], "mit"),
       ("D1", C["gray"], ["adv-e32-d1-{a}"], "main"), ("D1g", DEFENCE, ["adv-e32-d1gx-{a}", "adv-e32-d1g-{a}"], "main"),
       ("D2", C["violet"], ["adv-e32-d2-{a}"], "main")]


def load(runs, pats, a):
    out = []
    for r in runs:
        for p in pats:
            f = r / p.format(a=a) / "metrics.json"
            if f.exists():
                out.append((str(f), json.load(open(f))))
                break
    return out


def main():
    plt = style()
    groups = {"main": [rp(r) for r in SRAND[:3]], "mit": group("xv-f-srand-mit-jv3", range(3))}
    fig, axs = plt.subplots(1, 3, figsize=(TW, 2.5), sharey=True)
    key, srcs = {}, []
    nd = len(DEF)
    w = 0.8 / nd
    rng = np.random.default_rng(0)
    for ax, b in zip(axs, BUD):
        for i, a in enumerate(ATK):
            for j, (dn, col, pats, g) in enumerate(DEF):
                ms = load(groups[g], pats, a)
                v = [m["asr_g1"].get(str(b)) for _, m in ms if m.get("asr_g1", {}).get(str(b)) is not None]
                if not v:
                    continue
                srcs += [f for f, _ in ms]
                x = i + (j - (nd - 1) / 2) * w
                bp = ax.boxplot([v], positions=[x], widths=w * 0.85, patch_artist=True, showfliers=False,
                                whis=(0, 100), medianprops={"color": "white", "lw": 1.2},
                                whiskerprops={"color": col, "lw": 0.8}, capprops={"color": col, "lw": 0.8},
                                boxprops={"lw": 0})
                for p in bp["boxes"]:
                    p.set_facecolor(col)
                    p.set_alpha(0.6)
                ax.scatter(x + rng.uniform(-w * 0.2, w * 0.2, len(v)), v, s=4, color=col, lw=0.3,
                           edgecolor="white", zorder=3)
                key.setdefault(str(b), {}).setdefault(a, {})[dn] = {"per_seed": v, "mean": float(np.mean(v)), "n": len(v)}
        ax.set_xticks(range(len(ATK)), [nm(a).replace(" (infeasible)", "") for a in ATK], fontsize=6.5, rotation=40,
                      ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.55, len(ATK) - 0.45)
        for k in range(1, len(ATK)):
            ax.axvline(k - 0.5, color="#eeeeee", lw=0.6, zorder=0)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"budget {b} tokens", fontsize=7)
        ax.set_ylim(-0.03, 1.0)
    axs[0].set_ylabel("evasion rate, per seed")
    from matplotlib.patches import Patch
    h = [Patch(facecolor=c, alpha=0.6, label=nm(dn)) for dn, c, _, _ in DEF]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.4)
    save(fig, "g13_box", {
        "shows": "per-seed G1 attack success rate at budgets 16/64/256 per attack and defence",
        "sources": sorted(set(srcs)), "seeds": [0, 1, 2], "values": key,
        "note": "box = min-max and median of the 3 seeds; A0 only without a defence; mitigation has no Ar run"})


if __name__ == "__main__":
    main()
