"""G07 Cleveland dot plots. (a) fam3 family F1 per task (F-ss, F-pp, F-sp, F-ps): macro-F1 and per-family F1,
S-rand v2 vs S-camp (5 seeds each, val-chosen downstream model per split, mean and t 95 % CI over seeds).
(b) E17 LOAO: fam3 macro-F1 per task on the test malware of the left-out ISA (1 seed per ISA, lr as in T5);
ticks = the S-rand v2 main model (lr, 5 seeds) on all ISAs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, CLF, SCAMP, SRAND, get, group, metrics, msci, rp, val_pick  # noqa: E402
from full.paper.t05_general import LOAO  # noqa: E402
from full.paper.tops import NETWORK, STATIC, TW, nm, panel, save, style  # noqa: E402

TASKS = ["F-ss", "F-pp", "F-sp", "F-ps"]
FAMS = ["macro", "gafgyt", "mirai", "tsunami"]
SPL = [(nm("S-rand"), SRAND, C["ink"]), (nm("S-camp"), SCAMP, C["violet"])]
TCOL = {"F-ss": STATIC, "F-pp": NETWORK, "F-sp": C["aqua"], "F-ps": C["ink"]}
TMARK = {"F-ss": "o", "F-pp": "s", "F-sp": "D", "F-ps": "^"}


def fam_vals(runs, task, model, fam):
    out = []
    for r in runs:
        M = metrics(str(r))
        if fam == "macro":
            out.append(get(M, f"{task}@fam3", model, "macroF1"))
        else:
            out.append(get(M, f"{task}@fam3", model, "per_class_F1", fam))
    return out


def main():
    plt = style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(TW, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
    rows = [(t, f) for t in TASKS for f in FAMS]
    y = np.arange(len(rows))[::-1].astype(float)
    for k in range(1, len(TASKS)):
        y[k * len(FAMS):] -= 0.6
    key = {"a": {}, "b": {}}
    for sname, runs, col in SPL:
        runs = [rp(r) for r in runs]
        models = {t: val_pick(runs, f"{t}@fam3", "macroF1", CLF) for t in TASKS}
        pts = []
        for yi, (t, f) in zip(y, rows):
            m, s, ci, n = msci(fam_vals(runs, t, models[t], f))
            pts.append(m)
            if m is None:
                continue
            if ci[0] is not None:
                a.plot([ci[0], ci[1]], [yi, yi], color=col, lw=1.0, alpha=0.8)
            a.plot([m], [yi], marker="o", ms=3.4 if f == "macro" else 2.8, color=col,
                   mfc=col if f == "macro" else "white", mew=0.9, label=sname if (t, f) == rows[0] else None)
            key["a"].setdefault(sname, {})[f"{t}/{f}"] = {"mean": m, "ci": ci, "n": n, "model": models[t]}
        key["a"].setdefault(sname, {})["_models"] = models
    for yi, (t, f) in zip(y, rows):
        ms = [key["a"][s].get(f"{t}/{f}", {}).get("mean") for s, *_ in SPL]
        if None not in ms:
            a.plot(ms, [yi, yi], color=C["light"], lw=2.2, zorder=0, solid_capstyle="round")
    a.set_yticks(y, [f"{t}  {f}" if f == "macro" else f for t, f in rows], fontsize=6.5)
    for lbl, (t, f) in zip(a.get_yticklabels(), rows):
        if f == "macro":
            lbl.set_fontweight("bold")
    a.set_xlim(0.45, 1.0)
    a.set_xlabel("F1 (test, mean and 95 % CI over 5 seeds)")
    a.grid(axis="y", visible=False)
    a.legend(loc="upper left", fontsize=6.5, handletextpad=0.2, borderaxespad=0.1)
    panel(a, "a", "family F1 per task and split", fontsize=7)
    # (b) LOAO
    main_runs = [rp(r) for r in SRAND]
    yb = np.arange(len(LOAO))[::-1]
    off = {t: (k - 1.5) * 0.17 for k, t in enumerate(TASKS)}
    for t in TASKS:
        ref = msci([get(metrics(str(r)), f"{t}@fam3", "lr", "macroF1") for r in main_runs])[0]
        key["b"].setdefault("_srand_lr", {})[t] = ref
        for yi, isa in zip(yb, LOAO):
            runs = group(f"xv-f-loao-{isa}-jv3", range(1))
            if not runs:
                continue
            L = (metrics(str(runs[0]), "test", "loao") or {}).get("loao") or {}
            v = get(L, f"{t}@fam3", "lr", "macroF1")
            key["b"].setdefault(isa, {})[t] = v
            if v is None:
                continue
            b.plot([v], [yi + off[t]], marker=TMARK[t], ms=3.2, color=TCOL[t], lw=0,
                   label=t if isa == "mips" else None)
            b.plot([ref, ref], [yi + off[t] - 0.07, yi + off[t] + 0.07], color=TCOL[t], lw=1.0)
            b.plot([min(v, ref), max(v, ref)], [yi + off[t]] * 2, color=TCOL[t], lw=0.6, alpha=0.6)
    b.set_yticks(yb, [i.replace("-", "+") for i in LOAO], fontsize=6.5)
    b.set_xlim(0.45, 1.0)
    b.set_xlabel("family macro-F1 on the left-out ISA (1 seed)")
    b.grid(axis="y", visible=False)
    h, l = b.get_legend_handles_labels()
    b.legend(h, l, loc="lower left", fontsize=6.5, ncol=2, handletextpad=0.2, columnspacing=0.6)
    panel(b, "b", "left-out ISA (tick: trained on all ISAs)", fontsize=7)
    fig.tight_layout(w_pad=1.0)
    save(fig, "g07_dots", {
        "shows": "(a) fam3 F1 per task and family, S-rand v2 vs S-camp; (b) E17 LOAO macro-F1 per task and left-out ISA",
        "sources": ["xeval test metrics.json of the main runs (per_class_F1, macroF1)",
                    "xeval loao pass metrics.json of runs *-xv-f-loao-<isa>-jv3-s0"],
        "seeds": {"a": "5 per split", "b": "1 per ISA"}, "values": key,
        "note": "m68k+sh4 have no pcaps: F-pp and F-sp do not apply (F-ps uses the pcap head of the other ISAs). Open dots in (a) = per-family F1, filled = macro-F1."})


if __name__ == "__main__":
    main()
