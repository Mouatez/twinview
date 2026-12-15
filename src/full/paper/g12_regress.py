"""G12 added tokens vs effect per target (E31/E32), undefended D-ss vs D1g, attacks A1 and A3, seeds 0-2.
From the stored per-target attack paths (adv-*/log.jsonl.gz: tokens added and the detector logit after each edit),
each target gives one point per token budget b in {16, 32, 64, 128, 256} (state after the last edit within b):
(a, c) normalised score drop = (logit_0 - logit_b) / (logit_0 - logit_thr); >= 1 means the target is evaded;
linear fit on log2(b) with a 95 % band (bootstrap over targets);
(b, d) evaded by b (0/1, jittered), logistic fit on log2(b) with a 95 % band (bootstrap over targets).
D1g paths use the D1g-specific candidate filter (adv-e32-d1gx-*), as in E32."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, SRAND, jsonl, rp  # noqa: E402
from full.paper.tops import ATTACK, DEFENCE, TW, nm, panel, save, style  # noqa: E402

B = [16, 32, 64, 128, 256]
DEF = [(nm("none"), "adv-v2-{a}", ATTACK), (nm("D1g"), "adv-e32-d1gx-{a}", DEFENCE)]


def lg(p):
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def paths(run, sub):
    d = run / sub
    thr = lg(json.load(open(d / "metrics.json"))["dss_cal_threshold"])
    out = []
    for rec in jsonl(d / "log.jsonl.gz"):
        tr = rec["traj"]
        l0 = tr[0]["logit"]
        den = l0 - thr
        if den <= 0:
            continue
        for b in B:
            st = [t for t in tr if t["tok"] <= b][-1]
            ev = rec["g1_tok"] is not None and rec["g1_tok"] <= b
            out.append((rec["unit"] + run.name, b, (l0 - st["logit"]) / den, int(ev)))
    return out


def fit_lin(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    return np.linalg.lstsq(A, y, rcond=None)[0]


def fit_log(x, y):
    from sklearn.linear_model import LogisticRegression
    if len(set(y)) < 2:
        return None
    m = LogisticRegression(C=1e4, max_iter=1000).fit(x[:, None], y)
    return m.coef_[0][0], m.intercept_[0]


def boot(ids, x, y, fn, grid, kind, nb=300, seed=0):
    rng = np.random.default_rng(seed)
    u = np.unique(ids)
    idx = {k: np.where(ids == k)[0] for k in u}
    curves = []
    for _ in range(nb):
        pick = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
        p = fn(x[pick], y[pick])
        if p is None:
            continue
        curves.append(pred(p, grid, kind))
    return np.percentile(curves, [2.5, 97.5], axis=0) if curves else None


def pred(p, g, kind):
    if kind == "lin":
        return p[0] * g + p[1]
    return 1 / (1 + np.exp(-(p[0] * g + p[1])))


def main():
    plt = style()
    fig, axs = plt.subplots(2, 2, figsize=(TW, 3.7), sharex=True)
    rng = np.random.default_rng(1)
    grid = np.linspace(np.log2(12), np.log2(300), 60)
    key, srcs = {}, []
    for row, atk in enumerate(("A1", "A3")):
        for name, sub, col in DEF:
            pts = []
            for r in SRAND[:3]:
                run = rp(r)
                s = sub.format(a=atk)
                if (run / s / "log.jsonl.gz").exists():
                    pts += paths(run, s)
                    srcs.append(str(run / s / "log.jsonl.gz"))
            if not pts:
                continue
            ids = np.array([p[0] for p in pts])
            x = np.log2([p[1] for p in pts]).astype(float)
            dr = np.array([p[2] for p in pts], float)
            ev = np.array([p[3] for p in pts], float)
            xj = x + rng.uniform(-0.18, 0.18, len(x)) + (-0.2 if name == nm("none") else 0.2)
            ax = axs[row, 0]
            ax.scatter(xj, np.clip(dr, -0.5, 3.0), s=1.2, color=col, alpha=0.25, lw=0, rasterized=True)
            pl = fit_lin(x, dr)
            ax.plot(grid, pred(pl, grid, "lin"), color=col, lw=1.3, label=f"{name}: {pl[0]:+.2f} per doubling")
            ci = boot(ids, x, dr, fit_lin, grid, "lin")
            if ci is not None:
                ax.fill_between(grid, ci[0], ci[1], color=col, alpha=0.2, lw=0)
            ax = axs[row, 1]
            ax.scatter(xj, ev + rng.uniform(-0.04, 0.04, len(ev)),
                       s=1.2, color=col, alpha=0.2, lw=0, rasterized=True)
            pg = fit_log(x, ev)
            if pg is not None:
                ax.plot(grid, pred(pg, grid, "log"), color=col, lw=1.3, label=name)
                ci = boot(ids, x, ev, fit_log, grid, "log")
                if ci is not None:
                    ax.fill_between(grid, ci[0], ci[1], color=col, alpha=0.2, lw=0)
            key.setdefault(atk, {})[name] = {
                "n_targets": int(len(np.unique(ids))), "lin_slope_per_doubling": float(pl[0]), "lin_intercept": float(pl[1]),
                "logit_fit": None if pg is None else [float(pg[0]), float(pg[1])],
                "mean_drop_at": {b: float(dr[np.asarray([p[1] for p in pts]) == b].mean()) for b in B},
                "evaded_at": {b: float(ev[np.asarray([p[1] for p in pts]) == b].mean()) for b in B}}
        a0, a1 = axs[row]
        a0.axhline(1, color=C["ink"], ls="--", lw=0.6)
        a0.set_ylim(-0.5, 3.0)
        a0.set_ylabel("normalised score drop")
        a0.legend(fontsize=6.5, loc="upper left", handlelength=1.2)
        a1.set_ylim(-0.1, 1.1)
        a1.set_ylabel("evaded (0/1)")
        a1.legend(fontsize=6.5, loc="center left", handlelength=1.2)
        panel(a0, "ac"[row], f"{nm(atk)}: score drop", fontsize=7)
        panel(a1, "bd"[row], f"{nm(atk)}: evasion", fontsize=7)
    for ax in axs[1]:
        ax.set_xticks(np.log2(B), [str(b) for b in B])
        ax.set_xlabel("tokens added (budget)")
    fig.tight_layout()
    save(fig, "g12_regress", {
        "shows": "tokens added vs normalised score drop and evasion per target, plain detector vs group-max, add benign (a, b) and add + header + strip (c, d)",
        "sources": srcs, "seeds": [0, 1, 2], "values": key,
        "def": "drop = (logit_0 - logit_b)/(logit_0 - logit(thr)); thr = dss_cal_threshold of the attack run "
               "(D1g: its own cal threshold); bands = 2.5-97.5 % of 300 bootstrap fits over targets"})


if __name__ == "__main__":
    main()
