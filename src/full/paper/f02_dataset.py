"""F2 dataset: (a) first VT submission per quarter by AVClass family (paired binaries); (b) VT known / unknown by ISA
and activity. Source: data/build/manifest.csv (paired rows)."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FULL, FAM_COL, fam3, manifest, save, style  # noqa: E402


def main():
    plt = style()
    rows = [r for r in manifest().values() if r["corpus"] == "paired"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.3), gridspec_kw={"width_ratios": [1.35, 1]})
    # (a) quarters
    q = Counter()
    for r in rows:
        d = r["first_submission_date"]
        if d:
            y, m = int(d[:4]), int(d[5:7])
            q[(y + (m - 1) // 3 / 4, fam3(r["family"]))] += 1
    xs = sorted({k[0] for k in q})
    bottom = np.zeros(len(xs))
    for f in ("gafgyt", "mirai", "tsunami", "other", "none"):
        v = np.array([q.get((x, f), 0) for x in xs])
        a.bar(xs, v, width=0.22, bottom=bottom, color=FAM_COL[f] if f != "none" else C["light"],
              label=f if f != "none" else "no family", edgecolor="white", linewidth=0.4)
        bottom += v
    a.set_xlabel("first VirusTotal submission (quarter)")
    a.set_ylabel("binaries")
    a.set_title("(a) paired binaries by first submission and AVClass family", loc="left")
    a.legend(ncol=1, loc="upper left", handlelength=1)
    a.set_xlim(2016.4, 2019.3)
    a.grid(axis="x", visible=False)
    # (b) VT known / unknown by ISA, activity
    isas = ["arm", "mips", "mipsel", "x86", "ppc", "x86_64"]
    c = Counter((r["isa"], r["vt_known"] == "1", r["activity"] == "active") for r in rows)
    x = np.arange(len(isas))
    w = 0.38
    for j, (kn, col, lab) in enumerate(((True, C["blue"], "VT known"), (False, C["orange"], "VT unknown"))):
        act = np.array([c[(i, kn, True)] for i in isas])
        rest = np.array([sum(v for (ii, k, ac), v in c.items() if ii == i and k == kn and not ac) for i in isas])
        b.bar(x + (j - 0.5) * w, act, w, color=col, label=f"{lab}, active run")
        b.bar(x + (j - 0.5) * w, rest, w, bottom=act, color=col, alpha=0.35, label=f"{lab}, noise / low only")
    b.set_xticks(x, isas)
    b.set_ylabel("binaries")
    b.set_title("(b) VirusTotal status by ISA and activity", loc="left")
    b.legend(loc="upper right", handlelength=1)
    b.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "f2_dataset")


if __name__ == "__main__":
    main()
