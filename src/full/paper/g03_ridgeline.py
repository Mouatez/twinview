"""G03 ridgelines of the D-ss malware score (lr head, log-odds) (a) per iotfw vendor of the E11 exec pool (100 206
ELF, benign) and (b) per malware family of the E11 positives (S-rand v2 test malware). Scores of all 5 S-rand
drawn: seed 0 run; dashed line = its val-calibrated threshold (adv metrics `dss_cal_threshold`). The sidecar has
the FPR/TPR at the threshold of seeds 0-2 (the seeds with a stored threshold)."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FAM_COL, SRAND, fam3, jsonl, manifest, rp, units, xeval_dir  # noqa: E402
from full.paper.tops import FAM_T, BENIGN, TW, panel, save, style  # noqa: E402

CLIP = 14.0
EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.clip(np.log(p / (1 - p)), -CLIP, CLIP)


def ridge(ax, groups, colors, thr, xs):
    """Histogram ridgelines (bin 0.5 log-odds); height = log10(1 + count) so that the tails stay visible."""
    names = list(groups)
    edges = np.arange(-CLIP - 0.25, CLIP + 0.5, 0.5)
    hs = {g: np.histogram(logit(groups[g]), bins=edges)[0] for g in names}
    top = max(np.log10(1 + h.max()) for h in hs.values())
    cx = (edges[:-1] + edges[1:]) / 2
    for j, g in enumerate(names):
        y0 = (len(names) - 1 - j) * 0.7
        k = np.log10(1 + hs[g]) / top * 1.1
        z = len(names) - j
        ax.fill_between(cx, y0, y0 + k, step="mid", color=colors[g], alpha=0.8, lw=0, zorder=z)
        ax.step(cx, y0 + k, where="mid", color=C["ink2"], lw=0.35, zorder=z + 0.5)
        ax.plot([cx[0], cx[-1]], [y0, y0], color=C["ink2"], lw=0.35, zorder=z + 0.5)
        above = float((np.asarray(groups[g]) >= thr).mean())
        ax.text(CLIP + 0.8, y0 + 0.1, f"{above:.4f}", fontsize=6.5, va="bottom", ha="left", color=C["ink"])
    ax.set_yticks([(len(names) - 1 - j) * 0.7 + 0.1 for j in range(len(names))],
                  [f"{g} ({len(groups[g]):,})" for g in names], fontsize=6.5)
    ax.axvline(logit(thr), color=C["ink"], ls="--", lw=0.7, zorder=100)
    ax.set_xlim(-CLIP - 0.5, CLIP + 0.5)
    ytop = (len(names) - 1) * 0.7 + 1.3
    ax.set_ylim(-0.1, ytop)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("D-ss score, log-odds (clipped at ±14)")
    return ytop


def main():
    plt = style()
    M = manifest()
    per_seed = {}
    for si, r in enumerate(SRAND[:3]):
        vend, fam, n_pool = collect(rp(r), M)
        t = json.load(open(rp(r) / "adv-v2-A1" / "metrics.json"))["dss_cal_threshold"]
        per_seed[r] = {"threshold": t, "pool_FPR": float((np.concatenate([np.asarray(v) for v in vend.values()]) >= t).mean()),
                       "vendor_FPR": {v: float((np.asarray(x) >= t).mean()) for v, x in vend.items()},
                       "family_TPR": {f: float((np.asarray(x) >= t).mean()) for f, x in fam.items()}}
        if si == 0:
            V, F, NP, thr = vend, fam, n_pool, t
    vend, fam, n_pool = V, F, NP
    thr_f = rp(SRAND[0]) / "adv-v2-A1" / "metrics.json"
    top = sorted(vend, key=lambda v: -len(vend[v]))
    keep = top[:10]
    groups_v = {v: vend[v] for v in keep}
    rest = [s for v in top[10:] for s in vend[v]]
    if rest:
        groups_v[f"{len(top) - 10} other vendors"] = rest
    return draw(plt, vend, fam, n_pool, thr, thr_f, groups_v, per_seed)


def collect(run, M):
    vend, fam = defaultdict(list), defaultdict(list)
    n_pool = 0
    if True:
        U = units(run)
        d = xeval_dir(str(run), "test", "pool")
        for rec in jsonl(d / "preds.jsonl.gz"):
            if rec["model"] != "lr":
                continue
            if rec["task"] == "E11-pool":
                v = M.get(rec["unit"], {}).get("fw_vendor") or "unknown"
                vend[v].append(rec["score"])
                n_pool += 1
            elif rec["task"] == "E11-pos":
                u = U.get(rec["unit"], M.get(rec["unit"], {}))
                fam[fam3(u.get("family", ""))].append(rec["score"])
    return vend, fam, n_pool


def draw(plt, vend, fam, n_pool, thr, thr_f, groups_v, per_seed):
    fam_order = [f for f in ("gafgyt", "mirai", "tsunami", "other", "none") if f in fam]
    groups_f = {("no family" if f == "none" else "other family" if f == "other" else f): fam[f] for f in fam_order}
    cf = {("no family" if f == "none" else "other family" if f == "other" else f): FAM_T[f] for f in fam_order}
    fig, axs = plt.subplots(1, 2, figsize=(TW, 2.9), gridspec_kw={"width_ratios": [1, 1]})
    xs = np.linspace(-CLIP - 0.5, CLIP + 0.5, 600)
    yt0 = ridge(axs[0], groups_v, {g: BENIGN for g in groups_v}, thr, xs)
    panel(axs[0], "a", "firmware pool per vendor (benign)")
    yt1 = ridge(axs[1], groups_f, cf, thr, xs)
    panel(axs[1], "b", "test malware per family")
    for ax, lab, yt in zip(axs, ("FPR", "TPR"), (yt0, yt1)):
        ax.text(CLIP + 0.8, yt - 0.05, lab, fontsize=6.5, ha="left", va="top", color=C["ink2"])
    fig.tight_layout(w_pad=2.5)
    key = {"threshold_prob": thr,
           "vendor_FPR_at_thr": {g: float((np.asarray(v) >= thr).mean()) for g, v in groups_v.items()},
           "family_TPR_at_thr": {g: float((np.asarray(v) >= thr).mean()) for g, v in groups_f.items()},
           "n": {**{g: len(v) for g, v in groups_v.items()}, **{g: len(v) for g, v in groups_f.items()}},
           "n_pool": n_pool, "per_seed_0_2": per_seed}
    save(fig, "g03_ridgeline", {
        "shows": "D-ss lr score (log-odds) per iotfw vendor (E11 pool, benign) and per malware family (E11 positives)",
        "sources": [f"{r}/xeval-5 (pool pass) preds.jsonl.gz tasks E11-pool, E11-pos, model lr" for r in SRAND[:3]]
                   + ["data/build/manifest.csv (fw_vendor)", f"{thr_f} (dss_cal_threshold)"],
        "seeds": {"drawn": 0, "sidecar": [0, 1, 2]}, "values": key,
        "note": "E11 pool = all iotfw exec ELF (the E10/E11 pool); vendor = manifest fw_vendor; 10 largest vendors + rest"})


if __name__ == "__main__":
    main()
