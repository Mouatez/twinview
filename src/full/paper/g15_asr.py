"""G15 adaptive attacker (E31/E32), paper replacement of F17 and G13. Attack and defence names: tops.NAMES.
(a) evasion (G1) rate vs the token budget for A0, A1, A2, A3, Ar on the plain D-ss; mean ± SD band over 3 seeds.
(b) evasion of A1 (solid) and A3 (dashed) vs the budget against each defence (the attacker knows the defence).
(c) family flip (G2): A4 greedy vs random dummy flows (1-50 flows) against F-ps; the G2 rate of A1, A3 and Ar at
    256 tokens as reference lines (named in the legend).
(d) per-seed evasion rate at 256 tokens per attack and defence (the G13 box plot in compact form): dot = seed,
    bar = mean. Source: metrics.json of each seed's attack dir (the same files as e31.json).
(e) tokens to evade per malware family: share of the targets that are evaded after t added tokens (A1 solid, A3
    dashed, plain D-ss), from the per-target attack paths adv-v2-A1/A3/log.jsonl.gz (field g1_tok, family).
Sources: docs/full/full/e31.json (adv/agg.py over the attack dirs of the random-split runs s0-s2)."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import AGG_DOC, C, SRAND, group, jsonl, rp  # noqa: E402
from full.paper.tops import DEFENCE, FAM_T, TW, _relpath, nm, panel, save, style  # noqa: E402
# sources are sorted after _relpath ($WORK/..., repo:...), so their order does not depend on the path layout

ATK = [("A0", C["ink"], "o"), ("A1", C["blue"], "s"), ("A2", C["yellow"], "D"), ("A3", C["red"], "^"),
       ("Ar", C["gray"], "v")]
A4COL = C["violet"]
DEF = [("none", C["ink"], "o"), ("mitigation", C["yellow"], "s"), ("D1", C["gray"], "D"), ("D1g", DEFENCE, "^"),
       ("D2", C["aqua"], "v"), ("D1+D2", C["magenta"], "P"), ("D-ss v D1", C["blue"], "X")]
# per-seed attack dirs for (d): defence -> (dir patterns, run group)
DIRS = {"none": (["adv-v2-{a}", "adv-{a}"], "main"), "mitigation": (["adv-v2-{a}", "adv-{a}"], "mit"),
        "D1": (["adv-e32-d1-{a}"], "main"), "D1g": (["adv-e32-d1gx-{a}", "adv-e32-d1g-{a}"], "main"),
        "D2": (["adv-e32-d2-{a}"], "main")}
FAMS = ["gafgyt", "mirai", "tsunami"]


def ser(d):
    if not d:
        return None
    bs = sorted(int(k) for k in d if d[k])
    return np.array(bs), np.array([d[str(b)]["mean"] for b in bs]), np.array([d[str(b)]["sd"] for b in bs])


def per_seed(runs, pats, a, b=256):
    out, srcs = [], []
    for r in runs:
        for p in pats:
            f = r / p.format(a=a) / "metrics.json"
            if f.exists():
                v = json.load(open(f)).get("asr_g1", {}).get(str(b))
                if v is not None:
                    out.append(v)
                    srcs.append(str(f))
                break
    return out, srcs


def tok_curves(runs, atk):
    """family -> sorted tokens-to-evade (None = not evaded within the budget), pooled over the runs."""
    fam, srcs = defaultdict(list), []
    for r in runs:
        f = r / f"adv-v2-{atk}" / "log.jsonl.gz"
        if not f.exists():
            continue
        srcs.append(str(f))
        for rec in jsonl(f):
            fam[rec.get("family") or "none"].append(rec["g1_tok"])
    return fam, srcs


def main():
    plt = style()
    E = json.load(open(AGG_DOC / "e31.json"))
    A, D, MIT = E["attacks"], E["defences"]["attacks"], E["mitigation"]["attacks"]
    fig = plt.figure(figsize=(TW, 4.35))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], left=0.085, right=0.99, top=0.875, bottom=0.08,
                          hspace=0.95, wspace=0.34)
    key = {"a": {}, "b": {}, "c": {}, "d": {}, "e": {}}
    srcs = [str(AGG_DOC / "e31.json")]
    from matplotlib.lines import Line2D
    # (a)
    ax = fig.add_subplot(gs[0, 0])
    for a, col, mk in ATK:
        s = ser(A.get(a, {}).get("asr_g1"))
        if s is None:
            continue
        x, m, sd = s
        ax.plot(x, m, color=col, marker=mk, ms=2.8, lw=1.1)
        ax.fill_between(x, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=col, alpha=0.15, lw=0)
        key["a"][nm(a)] = dict(zip(x.tolist(), m.round(4).tolist()))
    panel(ax, "a", "plain detector", fontsize=7)
    ax.set_ylabel("attack success rate")
    # (b)
    axb = fig.add_subplot(gs[0, 1])
    for dn, col, mk in DEF:
        src = A if dn == "none" else MIT if dn == "mitigation" else D.get(dn, {})
        for a, ls in (("A1", "-"), ("A3", "--")):
            s = ser((src.get(a) or {}).get("asr_g1"))
            if s is None:
                continue
            x, m, _ = s
            axb.plot(x, m, ls=ls, color=col, marker=mk, ms=2.6, lw=1.0, mfc=col if a == "A1" else "white", mew=0.7)
            key["b"].setdefault(nm(dn), {})[nm(a)] = dict(zip(x.tolist(), m.round(4).tolist()))
    panel(axb, "b", "per defence", fontsize=7)
    for a_ in (ax, axb):
        a_.set_xscale("log", base=2)
        a_.set_xticks([16, 32, 64, 128, 256], ["16", "32", "64", "128", "256"])
        a_.minorticks_off()
        a_.set_xlabel("tokens added (budget)", labelpad=1)
        a_.set_ylim(0, 1)
    # (c) family flip
    ax = fig.add_subplot(gs[0, 2])
    a4 = A["A4"]
    for k, ls, lab in (("asr_g2", "-", "greedy"), ("random_asr_g2", "--", "random")):
        x, m, sd = ser(a4[k])
        ax.plot(x, m, ls=ls, color=A4COL, marker="o", ms=2.6, lw=1.1, mfc=A4COL if ls == "-" else "white",
                label=f"{lab} {nm('A4')}")
        ax.fill_between(x, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=A4COL, alpha=0.12, lw=0)
        key["c"][f"{lab} {nm('A4')}"] = dict(zip(x.tolist(), m.round(4).tolist()))
    for a, col, ls in (("A3", C["red"], ":"), ("Ar", C["gray"], (0, (1, 1.5))), ("A1", C["blue"], (0, (3, 1.5)))):
        v = A[a]["asr_g2"]["256"]["mean"]
        ax.axhline(v, color=col, ls=ls, lw=1.0, label=f"{nm(a)} (256)")
        key["c"][f"{nm(a)} at 256 tokens"] = v
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 20, 50], ["1", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel("dummy flows added", labelpad=1)
    ax.set_ylim(0, 0.8)
    panel(ax, "c", "family flip", fontsize=7)
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.8, borderaxespad=0.1, labelspacing=0.15, ncol=1)
    # (d) per-seed rate at 256 tokens
    groups = {"main": [rp(r) for r in SRAND[:3]], "mit": group("xv-f-srand-mit-jv3", range(3))}
    ax = fig.add_subplot(gs[1, :2])
    dd = [d for d in DEF if d[0] in DIRS]
    w = 0.8 / len(dd)
    for i, (a, _, _) in enumerate(ATK):
        for j, (dn, col, mk) in enumerate(dd):
            pats, g = DIRS[dn]
            v, sr = per_seed(groups[g], pats, a)
            if not v:
                continue
            srcs += sr
            xx = i + (j - (len(dd) - 1) / 2) * w
            ax.plot([xx - w * 0.38, xx + w * 0.38], [np.mean(v)] * 2, color=col, lw=1.6, solid_capstyle="butt")
            ax.plot([xx, xx], [min(v), max(v)], color=col, lw=0.7)
            ax.scatter([xx] * len(v), v, s=6, color=col, marker=mk, lw=0.3, edgecolor="white", zorder=3)
            key["d"].setdefault(nm(a), {})[nm(dn)] = {"per_seed": v, "mean": float(np.mean(v)), "n": len(v)}
        if i:
            ax.axvline(i - 0.5, color="#eeeeee", lw=0.6, zorder=0)
    wrap = {"A0": "gradient\ntokens\n(infeasible)", "A3": "add + header\n+ strip", "Ar": "random\nbenign"}
    ax.set_xticks(range(len(ATK)), [wrap.get(a, nm(a)) for a, _, _ in ATK], fontsize=6.5)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.5, len(ATK) - 0.5)
    ax.set_ylim(-0.03, 1)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("success rate, 256 tokens")
    panel(ax, "d", "per seed, 256 tokens", fontsize=7)
    # (e) tokens to evade per family
    ax = fig.add_subplot(gs[1, 2])
    grid = np.arange(0, 257)
    for atk, ls in (("A1", "-"), ("A3", "--")):
        fam, sr = tok_curves(groups["main"], atk)
        srcs += sr
        for f in FAMS:
            t = fam.get(f, [])
            if not t:
                continue
            ev = np.array([x if x is not None else np.inf for x in t], float)
            cur = [(ev <= g).mean() for g in grid]
            ax.plot(grid, cur, ls=ls, color=FAM_T[f], lw=1.1, drawstyle="steps-post")
            fin = ev[np.isfinite(ev)]
            key["e"].setdefault(nm(atk), {})[f] = {
                "n_targets": int(len(ev)), "evaded_256": float(np.isfinite(ev).mean()),
                "median_tokens_evaded": float(np.median(fin)) if len(fin) else None,
                "evaded_at": {b: float((ev <= b).mean()) for b in (16, 32, 64, 128, 256)}}
    ax.set_xscale("symlog", base=2, linthresh=4)
    ax.set_xticks([0, 4, 16, 64, 256], ["0", "4", "16", "64", "256"])
    ax.minorticks_off()
    ax.set_xlim(0, 256)
    ax.set_ylim(0, 1)
    ax.set_xlabel("tokens added", labelpad=1)
    ax.set_ylabel("share evaded")
    panel(ax, "e", "per family", fontsize=7)
    nfam = {f: key["e"].get(nm("A1"), {}).get(f, {}).get("n_targets", 0) for f in FAMS}
    ax.legend(handles=[Line2D([], [], color=FAM_T[f], lw=1.4, label=f"{f} ({nfam[f]})") for f in FAMS],
              loc="upper left", fontsize=6.5, handlelength=1.2, borderaxespad=0.1, labelspacing=0.15)
    # shared legends: attacks (top), defences (between the rows)
    ha = [Line2D([], [], color=c, marker=m, ms=2.8, lw=1.1, label=nm(a)) for a, c, m in ATK]
    ha.append(Line2D([], [], color=A4COL, marker="o", ms=2.8, lw=1.1, label=nm("A4")))
    fig.legend(handles=ha, loc="upper center", ncol=6, fontsize=6.5, bbox_to_anchor=(0.53, 1.0), handlelength=1.5,
               columnspacing=0.9, handletextpad=0.3, title="attack", title_fontsize=6.5)
    hd = [Line2D([], [], color=c, marker=m, ms=2.8, lw=1.0, label=nm(d)) for d, c, m in DEF]
    hd += [Line2D([], [], lw=0, label=" "), Line2D([], [], color=C["ink2"], ls="-", lw=1.0, label=f"solid: {nm('A1')}"),
           Line2D([], [], color=C["ink2"], ls="--", lw=1.0, label=f"dashed: {nm('A3')}")]
    fig.legend(handles=hd, loc="center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.53, 0.468), handlelength=1.5,
               columnspacing=0.9, handletextpad=0.3, title="defence (b, d); line style (b, e)", title_fontsize=6.5)
    save(fig, "g15_asr", {
        "shows": "adaptive attacks: (a) evasion rate per attack on the plain detector vs budget; (b) evasion of "
                 "add benign / add + header + strip per defence; (c) family flip; (d) per-seed evasion at 256 tokens "
                 "per attack and defence; (e) share of targets evaded vs tokens added per family",
        "names": {k: nm(k) for k in [a for a, _, _ in ATK] + ["A4"] + [d for d, _, _ in DEF]},
        "sources": sorted({_relpath(x) for x in srcs}), "seeds": E["seeds"], "values": key,
        "note": "group-max = the group-max filter with its own candidate filter (d1gx); injection training = retrain "
                "with benign-item injection; plain or monotone = OR of the plain detector and the monotone detector "
                "at 1 % FPR; band = ±1 SD over 3 seeds; (d) gradient tokens exist only without a defence, "
                "injection training has no random-benign run; (e) 3 seeds pooled, plain detector"})


if __name__ == "__main__":
    main()
