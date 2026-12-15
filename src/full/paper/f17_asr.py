"""F17 adaptive attacker (E31): attack success rate against the edit budget, per attack and goal. Reads
docs/full/full/e31.json (adv/agg.py). Mean +- SD over 3 seed runs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, COL, FULL, AGG_DOC, missing, save, style  # noqa: E402

ATK = [("A0", C["ink"], "A0 token HotFlip (ref.)"), ("A1", C["blue"], "A1 add benign items"),
       ("A2", C["aqua"], "A2 + padding"), ("A3", C["orange"], "A3 + header/strip"),
       ("A4", C["violet"], "A4 network flows"), ("Ar", C["gray"], "Ar random")]


def main():
    f = AGG_DOC / "e31.json"
    if not f.exists():
        return missing("f17_asr", "docs/full/full/e31.json not built (adv/agg.py)")
    E = json.load(open(f))
    at = E["attacks"]
    plt = style()
    D = E.get("defences")
    fig, axs = plt.subplots(1, 3 if D else 2, figsize=(FULL, 2.3))
    a, b = axs[0], axs[1]
    for ax, goal, title in ((a, "asr_g1", "G1 detection evasion (D-ss)"), (b, "asr_g2", "G2 family flip")):
        for aid, col, lab in ATK:
            if aid not in at or goal not in at[aid]:
                continue
            d = at[aid][goal]
            bs = sorted((int(k) for k in d), key=int)
            xs = [k for k in bs]
            ys = [d[str(k)]["mean"] if d.get(str(k)) else np.nan for k in bs]
            es = [d[str(k)]["sd"] if d.get(str(k)) else 0 for k in bs]
            ax.errorbar(xs, ys, yerr=es, marker="o", ms=3, capsize=1.5, color=col, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("budget: tokens added (A4: flows)")
        ax.set_ylim(0, 1.02)
        ax.set_title(title, loc="left")
    if D:  # E32: G1 of A1 (solid) and A3 (dashed) against each defence (the attacker knows the defence)
        ax = axs[2]
        series = [("none", at, C["ink"]), ("D1", D["attacks"].get("D1", {}), C["blue"]),
                  ("D2", D["attacks"].get("D2", {}), C["orange"]), ("D1+D2", D["attacks"].get("D1+D2", {}), C["aqua"]),
                  ("D-ss v D1", D["attacks"].get("D-ss v D1", {}), C["violet"])]
        for lab, A, col in series:
            for atk, ls in (("A1", "-"), ("A3", "--")):
                d = (A.get(atk) or {}).get("asr_g1")
                if not d:
                    continue
                bs = sorted((int(k) for k in d), key=int)
                ys = [d[str(k)]["mean"] if d.get(str(k)) else np.nan for k in bs]
                ax.plot(bs, ys, ls, marker="o", ms=2.5, color=col, label=f"{lab} {atk}")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("tokens added")
        ax.set_ylim(0, 1.02)
        ax.set_title("E32 defences (G1)", loc="left")
        ax.legend(loc="upper left", fontsize=5, ncol=2)
    a.set_ylabel("attack success rate (3 seeds)")
    a.legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    save(fig, "f17_asr")


if __name__ == "__main__":
    main()
