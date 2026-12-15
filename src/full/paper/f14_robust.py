"""F14 robustness (E23): (a) F-pp fam3 and (b) R p->s MRR vs pcap edit strength (S-rand, 5 seeds);
(c) static edits: strip, UPX packing (iotmalx pairs), OLLVM passes (mollvm, iotobf): malware recall at the cal
threshold. Source: runs/<F5AGG>/robust_*.json."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FULL, robust, save, style  # noqa: E402

EDITS = [("drop", ["drop0.1", "drop0.3", "drop0.5"], "packet drop 10/30/50 %", C["blue"]),
         ("noise", ["noise0.1", "noise0.5", "noise1"], "sandbox noise ×0.1/0.5/1", C["orange"]),
         ("pad", ["pad64", "pad256", "pad1024"], "padding 64/256/1024 B", C["aqua"]),
         ("jitter", ["jitter0.5", "jitter2", "jitter10"], "timing jitter 0.5/2/10 s", C["yellow"]),
         ("dummy", ["dummy1", "dummy5", "dummy20"], "dummy flows 1/5/20", C["magenta"]),
         ("frag", ["frag2", "frag4"], "fragmentation ×2/×4", C["green"])]


def main():
    plt = style()
    R = robust("net-srand")
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 3.1), gridspec_kw={"width_ratios": [1, 1, 1.3]})
    for ax, met, lab in ((axs[0], "F-pp", "(a) F-pp fam3 under pcap edits"), (axs[1], "p2s_isa_MRR", "(b) R p→s MRR under pcap edits")):
        base = R["base"][met]["mean"]
        for _, keys, name, col in EDITS:
            xs = np.arange(len(keys) + 1)
            m = [base] + [R[k][met]["mean"] for k in keys]
            s = [R["base"][met]["sd"]] + [R[k][met]["sd"] for k in keys]
            ax.errorbar(xs, m, yerr=s, marker="o", ms=3, capsize=1.5, color=col, label=name)
        ax.set_xticks([0, 1, 2, 3], ["none", "low", "mid", "high"])
        ax.set_xlabel("edit strength")
        ax.set_title(lab, loc="left")
        ax.set_ylim(0, 1 if met != "p2s_isa_MRR" else 0.4)
    axs[0].legend(fontsize=5.5, loc="lower left")
    ax = axs[2]
    S, P = robust("static-srand"), robust("pairs-srand")
    MO, IO = robust("mollvm-srand"), robust("iotobf-srand")
    bars = [("original (paired+iotmal+msrc test)", S["base|all"]["recall"]),
            ("strip (files strip can read)", S["strip|matched"]["recall"]),
            ("strip + .comment/.note removed", S["strip_rc|matched"]["recall"]),
            ("UPX-packed copy (iotmalx)", P["all"]["recall_packed"]),
            ("unpacked copy (iotmalx)", P["all"]["recall_unpacked"])]
    for k in ("none", "bcf", "fla", "split", "sub"):
        if f"mollvm|{k}" in MO:
            bars.append((f"mollvm {k}", MO[f"mollvm|{k}"]["recall"]))
    for k in sorted(x.split("|")[1] for x in IO if x.startswith("iotobf|") and x != "iotobf|all"):
        bars.append((f"iotobf {k}", IO[f"iotobf|{k}"]["recall"]))
    y = np.arange(len(bars))[::-1]
    m = [b[1]["mean"] for b in bars]
    s = [b[1]["sd"] for b in bars]
    cols = [C["blue"] if i < 5 else C["violet"] if b[0].startswith("mollvm") else C["orange"] for i, b in enumerate(bars)]
    ax.barh(y, m, xerr=s, color=cols, height=0.7, error_kw={"lw": 0.7, "capsize": 1})
    ax.set_yticks(y, [b[0] for b in bars], fontsize=5)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("malware recall at the cal threshold")
    ax.set_title("(c) static edits and obfuscation", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "f14_robust")


if __name__ == "__main__":
    main()
