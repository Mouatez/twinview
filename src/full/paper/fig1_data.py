"""Make the data of Fig. 1 (c) of the paper from the g14 sidecar CSVs; stdlib only, no model, no run dir.

    python3 -I src/full/paper/fig1_data.py [--figs paper/figs]

Input:  <figs>/g14_umap_thumb.csv (unit, view, family, x, y) and <figs>/g14_umap_thumb_links.csv (made by g14_umap_thumb.py).
Output: <figs>/umap/{static,network}_{gafgyt,mirai,tsunami,none,other}.csv (x, y), <figs>/umap/links.csv (xs, ys, xn, yn),
        <figs>/umap/window.tex (\\def\\UXMIN ... \\UYMAX: the pgfplots axis window, data range + 4 % pad),
        <figs>/umap/fig1_data.json (counts, window, input sha256).
--example (needs WORK, the run dirs): writes <figs>/fig1_example.json with the base texts (k = 0) of the panel (a)
unit, gafgyt binary 14945ada77eb969d70618ae53295c4f5 and its run 087277769, from the S-rand v2 views run
(VIEWS below; the views of the main runs). Panel (a) shows an excerpt of these two texts.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
FAMS = ("gafgyt", "mirai", "tsunami", "none", "other")
PAD = 0.04
VIEWS = "runs/2026-12-05-2116-xv-views-f-srand"
EX_MD5, EX_RUN = "14945ada77eb969d70618ae53295c4f5", "087277769"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def example(figs: Path):
    work = Path(os.environ.get("WORK", REPO / "work"))
    vdir = work / VIEWS
    want = {("network", f"{EX_MD5}_{EX_RUN}")}
    with (vdir / "units.jsonl").open() as fh:
        for ln in fh:
            if EX_MD5 in ln:
                u = json.loads(ln)
                if u["view"] == "static" and u.get("md5") == EX_MD5:
                    want.add(("static", u["unit"]))
                    meta = {k: u.get(k) for k in ("md5", "family", "isa", "part", "corpus")}
    texts = {}
    with gzip.open(vdir / "texts.jsonl.gz", "rt") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r["k"] == 0 and (r["view"], r["unit"]) in want:
                texts[r["view"]] = {"unit": r["unit"], "text": r["text"]}
    out = {"script": "src/full/paper/fig1_data.py --example", "views_run": "$WORK/" + VIEWS, "unit": meta,
           "texts": texts}
    (figs / "fig1_example.json").write_text(json.dumps(out, indent=1) + "\n")
    print("example", sorted(texts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figs", type=Path, default=REPO / "paper" / "figs")
    ap.add_argument("--example", action="store_true")
    a = ap.parse_args()
    if a.example:
        example(a.figs)
    src, lsrc = a.figs / "g14_umap_thumb.csv", a.figs / "g14_umap_thumb_links.csv"
    out = a.figs / "umap"
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(src.open()))
    counts = {}
    for view in ("static", "network"):
        for fam in FAMS:
            pts = [(r["x"], r["y"]) for r in rows if r["view"] == view and r["family"] == fam]
            with (out / f"{view}_{fam}.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["x", "y"])
                w.writerows(pts)
            counts[f"{view}_{fam}"] = len(pts)
    links = list(csv.DictReader(lsrc.open()))
    with (out / "links.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["xs", "ys", "xn", "yn"])
        w.writerows([(r["x_static"], r["y_static"], r["x_net"], r["y_net"]) for r in links])
    xs = [float(r["x"]) for r in rows]
    ys = [float(r["y"]) for r in rows]
    px, py = PAD * (max(xs) - min(xs)), PAD * (max(ys) - min(ys))
    win = {"UXMIN": min(xs) - px, "UXMAX": max(xs) + px, "UYMIN": min(ys) - py, "UYMAX": max(ys) + py}
    (out / "window.tex").write_text("% made by src/full/paper/fig1_data.py; do not edit\n"
                                    + "".join(f"\\def\\{k}{{{v:.2f}}}\n" for k, v in win.items()))
    meta = {"script": "src/full/paper/fig1_data.py", "inputs": {src.name: sha(src), lsrc.name: sha(lsrc)},
            "counts": counts, "n_links": len(links), "window": {k: round(v, 2) for k, v in win.items()}, "pad": PAD}
    (out / "fig1_data.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta["counts"]), "links", len(links))


if __name__ == "__main__":
    main()
