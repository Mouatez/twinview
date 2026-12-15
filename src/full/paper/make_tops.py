"""Make the paper figures g01–g22 and f13_vtunk (ACM acmsmall, text width 5.48 in) from run dirs and aggregates; no training.

    PAPER_OUT=$W/paper-out/<date>-tops nix-shell nix/paper.nix --run 'python -I src/full/paper/make_tops.py [--only g01_forest]'

Output: $PAPER_OUT/figs/<name>.{pdf,png,json} (+ CSV for g14), $PAPER_OUT/MISSING.md, $PAPER_OUT/make_tops.json.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper import common  # noqa: E402

ITEMS = ["g01_forest", "g02_raincloud", "g03_ridgeline", "g04_violin", "g05_lines", "g06_corr", "g07_dots",
         "g08_facets", "g09_sankey", "g10_alluvial", "g11_polar", "g12_regress", "g13_box", "g14_umap_thumb",
         "g15_asr", "g16_umap", "g17_confusion", "g18_detection", "g19_openset", "g21_scaling",
         "f13_tops", "g22_retrieval"]


def _run(it: str) -> bool:
    try:
        importlib.import_module(f"full.paper.{it}").main()
        return True
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        common.missing(it, f"generator failed: {type(e).__name__}: {e}")
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="")
    ap.add_argument("--trace", default="", help="figdata.py trace JSON: files read and paths probed per item")
    a = ap.parse_args()
    tr = None
    if a.trace:
        from full.paper.figdata import Tracer
        tr = Tracer(common.W)
    items = [i for i in ITEMS if not a.only or i in a.only.split(",")]
    common.OUT.mkdir(parents=True, exist_ok=True)
    part = common.OUT / "MISSING.part"
    if not a.only and part.exists():
        part.unlink()
    log = []
    for it in items:
        t0 = time.time()
        with tr.item(it) if tr else contextlib.nullcontext():
            ok = _run(it)
        log.append((it, "ok" if ok else "fail", round(time.time() - t0, 1)))
    rows = [json.loads(ln) for ln in part.read_text().splitlines()] if part.exists() else []
    md = ["# Paper figures that are missing or partial", "",
          "Written by `src/full/paper/make_tops.py`. Each line names the item and the reason.", ""]
    md += [f"- **{r['item']}**: {r['why']}" for r in rows] or ["- none"]
    (common.OUT / "MISSING.md").write_text("\n".join(md) + "\n")
    meta = {"work": str(common.W), "agg": common.F5AGG, "items": log,
            "git": (common.REPO / "GIT_COMMIT").read_text().strip() if (common.REPO / "GIT_COMMIT").exists() else None}
    (common.OUT / "make_tops.json").write_text(json.dumps(meta, indent=1) + "\n")
    if tr:
        tr.write(Path(a.trace), log)
    for it, st, s in log:
        print(f"{st:4s} {s:7.1f}s {it}")


if __name__ == "__main__":
    main()
