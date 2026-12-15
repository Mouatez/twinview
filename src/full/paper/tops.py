"""Paper figure style (ACM acmsmall, text width 5.48 in) for the g01..g14 generators (make_tops.py).

Same palette as common.py. Fixed roles: static view = blue, network view = orange, benign = gray/light,
attacker = red (never next to orange in one figure: the pair is too close for CVD readers).
Output: $PAPER_OUT/figs/<name>.{pdf,png,json}; the JSON sidecar names the data sources, n and seeds.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from full.paper import common
from full.paper.common import C, FAM_COL, SERIES  # noqa: F401  (re-export)

TW, HW = 5.48, 2.65  # inches: full text width, half width
STATIC, NETWORK, BENIGN, BENIGN_L, ATTACK = C["blue"], C["orange"], C["gray"], C["light"], C["red"]
FIGS = common.OUT / "figs"
# family colours for the paper figures: as FAM_COL, but 'other' / 'none' a lighter gray so that tsunami (aqua) and the
# unlabelled units stay apart under CVD (validated: dataviz validate_palette.js, all pairs)
FAM_T = dict(FAM_COL, other="#c8c8c8", none="#c8c8c8")
DEFENCE = C["green"]

# plain names for the figures (no run ids, experiment codes or internal tags); the paper defines the task notation
# D-ss, D-ps, F-ss, F-pp, F-sp, F-ps, R s→p and R p→s, so those stay
NAMES = {
    # splits
    "S-rand": "random split", "S-camp": "campaign split", "S-time": "time split", "S-unk": "VT-unknown",
    # models and baselines
    "ours": "TwinView", "X0": "frozen encoder", "L3": "C2 string match (leak)", "leaky": "no shortcut masks (leaky)",
    "cca-frozen": "frozen encoder + CCA", "cca-hc": "hand-made features + CCA", "trees-notool": "hand-made + LightGBM",
    "malconv": "MalConv", "pktcnn": "packet CNN", "handcrafted": "hand-made features",
    # ablations
    "X1": "contrastive pair loss only", "X2": "no firmware negatives", "X3": "no family term",
    "X4a": "no static pairs", "X4b": "no network pairs", "X5": "no false-negative mask", "X7": "hashed-token MLP",
    "X8": "no view prefix", "M1": "more toolchain masks", "N-h": "header-only network text",
    "N-p": "protocol-only network text",
    # feature groups
    "S1": "header", "S3": "strings", "S4": "imports", "SB": "cross-ISA atoms", "N2": "endpoints", "N3": "protocol mix",
    # drift strategies
    "T0": "no update", "T1": "head refit", "T2": "adapter fine-tune", "T3": "full retrain",
    # attacks and attack goals
    "A0": "gradient tokens (infeasible)", "A1": "add benign", "A2": "pad + add", "A3": "add + header + strip",
    "Ar": "random benign", "A4": "dummy flows", "G1": "evasion", "G2": "family flip",
    # defences
    "none": "plain", "mitigation": "injection training", "D1": "monotone", "D1g": "group-max", "D2": "capped rendering",
    "D1+D2": "monotone + capped", "D-ss v D1": "plain or monotone",
    # labels and corpora
    "fam3": "family", "fam3 macro-F1": "family macro-F1", "iotfw": "firmware",
}
# run-dir stem (xv-f-srand-<stem>) -> code of NAMES
STEM_CODE = {"x0": "X0", "x1": "X1", "x2": "X2", "x3": "X3", "x4a": "X4a", "x4b": "X4b", "x5": "X5", "x7hm": "X7",
             "x8": "X8", "m1": "M1", "nh": "N-h", "np": "N-p", "leaky": "leaky", "drop-s1": "S1", "drop-s3": "S3",
             "drop-s4": "S4", "drop-sb": "SB", "drop-n2": "N2", "drop-n3": "N3"}


def nm(code: str) -> str:
    """Plain figure name of a code (NAMES); unknown codes pass through."""
    return NAMES.get(code, code)


def stem_name(stem: str) -> str:
    """Plain name of a run stem: ablation, mask, input or feature-group drop ('drop strings')."""
    c = STEM_CODE.get(stem, stem)
    return f"drop {nm(c)}" if stem.startswith("drop-") else nm(c)


def style():
    plt = common.style()
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "lines.linewidth": 1.2, "lines.markersize": 3.5, "axes.titlepad": 3,
        "legend.handlelength": 1.4, "legend.borderaxespad": 0.3, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.constrained_layout.use": False})
    return plt


def _git() -> str | None:
    f = common.REPO / "GIT_COMMIT"
    if f.exists():
        return f.read_text().strip()
    try:
        return subprocess.run(["git", "-C", str(common.REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def _relpath(s: str) -> str:
    """Host-free path: $WORK/... for the work dir, repo:... for this repo (anonymous, portable sidecars)."""
    for root, tag in ((str(common.W), "$WORK"), (str(common.REPO), "repo:")):
        s = s.replace(root + "/", tag + "/" if tag == "$WORK" else tag)
        if s == root:
            s = tag
    return s


def _clean(o):
    if isinstance(o, str):
        return _relpath(o)
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, Path):
        return _relpath(str(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, float):
        return None if not np.isfinite(o) else round(o, 6)
    return o


def save(fig, name: str, meta: dict):
    """PDF (fonttype 42) + PNG (300 dpi) + JSON sidecar (meta: sources, n, seeds, key numbers)."""
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png", dpi=300)
    w, h = fig.get_size_inches()
    side = {"figure": name, "size_in": [round(float(w), 2), round(float(h), 2)], "git": _git(),
            "work": "$WORK", "generator": f"src/full/paper/{name.split('_')[0]}_*.py"}
    side.update(meta)
    (FIGS / f"{name}.json").write_text(json.dumps(_clean(side), indent=1) + "\n")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("fig", name)


def panel(ax, tag: str, title: str = "", **kw):
    ax.set_title(f"({tag}) {title}".rstrip(), loc="left", **kw)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def boot_ci(x, stat=np.mean, B=2000, seed=0, alpha=0.05):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(B)])
    return tuple(np.quantile(bs, [alpha / 2, 1 - alpha / 2]))


def tci(vals):
    """mean and t 95 % CI over seeds (common.msci)."""
    m, s, c, n = common.msci(vals)
    return m, c, n
