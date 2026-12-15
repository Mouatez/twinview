"""G09 Sankey of the data flow in S-rand v2 (units.jsonl of the seed-0 run; the split is by binary hash and the same
for all seeds). (a) static units: paired malware, static-only malware (iotmal + msrc), iotfw benign -> train / val /
test -> use (train: encoder and heads; val: model choice and calibration; test: the tasks each unit enters).
(b) pcap runs of the paired binaries -> part -> active (traffic kept) or empty -> test tasks.
Task membership follows xeval.py: D-ss = all static test units; F-* = fam3 malware (gafgyt, mirai, tsunami);
R = paired test binaries with >= 1 active test pcap; F-pp/F-sp = active fam3 test pcaps."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, SRAND, fam3, rp, units  # noqa: E402
from full.paper.tops import BENIGN, NETWORK, STATIC, TW, bare, panel, save, style  # noqa: E402


def band(ax, x0, y0a, y0b, x1, y1a, y1b, col, alpha=0.45):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MP
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [MP.MOVETO, MP.CURVE4, MP.CURVE4, MP.CURVE4, MP.LINETO, MP.CURVE4, MP.CURVE4, MP.CURVE4, MP.CLOSEPOLY]
    ax.add_patch(PathPatch(MP(verts, codes), facecolor=col, edgecolor="none", alpha=alpha, lw=0))


def sankey(ax, cols, flows, colors, scale, gap, w=0.035, xs=None, label_side=None, min_sep=0.06):
    """cols: list of lists of (node, value); flows: list of (src, dst, value, colour-key) in draw order."""
    from matplotlib.patches import Rectangle
    xs = xs or np.linspace(0, 1, len(cols))
    pos = {}
    for ci, nodes in enumerate(cols):
        tot = sum(v for _, v in nodes) * scale + gap * (len(nodes) - 1)
        y = 1 - (1 - tot) / 2
        for name, v in nodes:
            h = v * scale
            pos[name] = [xs[ci], y - h, y, y, y]  # x, bottom, top, out-cursor (top-down), in-cursor
            y -= h + gap
    for s, d, v, ck in flows:
        h = v * scale
        xs0, _, _, so, _ = pos[s]
        xd, _, _, _, di = pos[d]
        band(ax, xs0 + w / 2, so, so - h, xd - w / 2, di, di - h, colors[ck])
        pos[s][3] -= h
        pos[d][4] -= h
    for ci, nodes in enumerate(cols):
        ys = []
        for name, v in nodes:
            x, b, t, *_ = pos[name]
            ax.add_patch(Rectangle((x - w / 2, b), w, t - b, facecolor=C["ink"], edgecolor="none"))
            ys.append((b + t) / 2)
        for k in range(1, len(ys)):  # keep labels at least min_sep apart (top-down)
            if ys[k - 1] - ys[k] < min_sep:
                ys[k] = ys[k - 1] - min_sep
        side = (label_side or {}).get(ci, "right")
        mid = 0 < ci < len(cols) - 1
        for (name, v), yl in zip(nodes, ys):
            x, b, t, *_ = pos[name]
            ha = "left" if side == "right" else "right"
            sg = 1 if side == "right" else -1
            dx = sg * (w / 2 + 0.008)
            yc = (b + t) / 2
            if abs(yl - yc) > 0.004:  # label moved: leader line from the node
                ax.plot([x + sg * w / 2, x + sg * (w / 2 + 0.012), x + sg * (w / 2 + 0.024)], [yc, yc, yl],
                        color=C["ink2"], lw=0.5)
                dx = sg * (w / 2 + 0.028)
            ax.text(x + dx, yl, f"{name}  {v:,}", ha=ha, va="center", fontsize=6.5, color=C["ink"],
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 0.4} if mid else None)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1)
    bare(ax)
    return pos


def main():
    plt = style()
    run = rp(SRAND[0])
    U = units(run)
    st = [u for u in U.values() if u["view"] == "static"]
    nt = [u for u in U.values() if u["view"] == "network"]
    act_test_bins = {u["bin"] for u in nt if u["part"] == "test" and u.get("active") == 1}
    src_of = lambda u: ("paired malware" if u["corpus"] == "paired" else "firmware benign" if u["corpus"] == "iotfw"  # noqa: E731
                        else "static-only malware")
    part_name = {"train": "train", "val": "val", "test": "test"}

    def use(u):
        if u["part"] == "train":
            return "encoder + head fit"
        if u["part"] == "val":
            return "model choice + cal."
        if u["corpus"] == "iotfw":
            return "D-ss (benign side)"
        f = fam3(u.get("family", "")) in ("gafgyt", "mirai", "tsunami")
        r = u["corpus"] == "paired" and u["unit"] in act_test_bins
        return {(True, True): "D-ss + F + R", (True, False): "D-ss + F", (False, True): "D-ss + R",
                (False, False): "D-ss only"}[(f, r)]
    f1 = Counter((src_of(u), part_name[u["part"]]) for u in st)
    f2 = Counter((part_name[u["part"]], use(u)) for u in st)
    f2c = Counter((part_name[u["part"]], use(u), src_of(u)) for u in st)
    srcs = ["paired malware", "static-only malware", "firmware benign"]
    parts = ["train", "val", "test"]
    uses = ["encoder + head fit", "model choice + cal.", "D-ss + F + R", "D-ss + R", "D-ss + F", "D-ss only",
            "D-ss (benign side)"]
    cs = Counter(src_of(u) for u in st)
    cp = Counter(part_name[u["part"]] for u in st)
    cu = Counter(use(u) for u in st)
    colors = {"paired malware": STATIC, "static-only malware": C["aqua"], "firmware benign": BENIGN}
    fig, (a, b) = plt.subplots(2, 1, figsize=(TW, 3.6), gridspec_kw={"height_ratios": [2.3, 1]})
    flows = [(s, p, f1[(s, p)], s) for s in srcs for p in parts if f1[(s, p)]]
    flows += [(p, us, f2c[(p, us, s)], s) for p in parts for us in uses for s in srcs if f2c[(p, us, s)]]
    tot = len(st)
    sankey(a, [[(s, cs[s]) for s in srcs], [(p, cp[p]) for p in parts], [(x, cu[x]) for x in uses if cu[x]]],
           flows, colors, scale=0.8 / tot, gap=0.025, xs=[0.17, 0.5, 0.8], label_side={0: "left", 1: "right", 2: "right"},
           min_sep=0.055)
    panel(a, "a", f"binaries (static units, {tot:,})")
    # (b) pcap runs
    def nuse(u):
        if u.get("active") != 1:
            return "empty run (no kept traffic)"
        if u["part"] != "test":
            return "active, " + {"train": "training pairs", "val": "val"}[u["part"]]
        return "R + F-pp/F-sp" if fam3(u.get("family", "")) in ("gafgyt", "mirai", "tsunami") else "R only"
    g1 = Counter(part_name[u["part"]] for u in nt)
    g2 = Counter((part_name[u["part"]], nuse(u)) for u in nt)
    nus = ["active, training pairs", "active, val", "R + F-pp/F-sp", "R only", "empty run (no kept traffic)"]
    cnu = Counter(nuse(u) for u in nt)
    flows = [("pcap runs", p, g1[p], "pcap") for p in parts]
    flows += [(p, x, g2[(p, x)], "pcap") for p in parts for x in nus if g2[(p, x)]]
    sankey(b, [[("pcap runs", len(nt))], [(p, g1[p]) for p in parts], [(x, cnu[x]) for x in nus if cnu[x]]],
           flows, {"pcap": NETWORK}, scale=0.8 / len(nt), gap=0.05, xs=[0.17, 0.5, 0.8],
           label_side={0: "left", 1: "right", 2: "right"}, min_sep=0.12)
    panel(b, "b", f"pcap runs of the paired binaries ({len(nt):,})")
    fig.tight_layout(h_pad=0.3)
    save(fig, "g09_sankey", {
        "shows": "data flow of the random split: source -> part -> use, for binaries and pcap runs",
        "sources": [str(run / "units.jsonl")], "seeds": "split shared by all S-rand v2 seeds (seed-0 run read)",
        "counts": {"static_source": dict(cs), "static_part": dict(cp), "static_use": dict(cu),
                   "static_source_part": {f"{k[0]}|{k[1]}": v for k, v in f1.items()},
                   "pcap_part": dict(g1), "pcap_use": dict(cnu), "pcap_part_use": {f"{k[0]}|{k[1]}": v for k, v in g2.items()},
                   "static_by_corpus_part": {f"{k[0]}|{k[1]}": v for k, v in Counter((u['corpus'], u['part']) for u in st).items()}},
        "note": "static-only malware = iotmal + msrc (msrc only in train); F = fam3 tasks; R needs an active test pcap"})


if __name__ == "__main__":
    main()
