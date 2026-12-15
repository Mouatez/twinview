"""Make all paper items (F1-F15, T1-T9, reviewer extras) from run dirs and aggregates; no training.

    nix-shell nix/paper.nix --run 'python -I src/full/paper/make_all.py [--only f03_recall,t03_main]'

Output: $PAPER_OUT (default <repo>/paper): figs/, tables/, extra/, MISSING.md (items that could not be made and why).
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

ITEMS = ["f01_overview", "f02_dataset", "f03_recall", "f04_umap", "f05_confusion", "f06_c2", "f07_early_fewshot",
         "f08_detection", "f09_ablation", "f10_campaign", "f11_time", "f12_scaling", "f13_vtunk", "f14_robust",
         "f15_attrib", "t01_related", "t02_dataset", "t03_main", "t04_family", "t05_general", "t06_ablation",
         "t07_shortcut", "t08_vtunk", "t09_cost", "f16_drift", "f17_asr", "t10_aut", "t11_attack", "t12_defence", "extra_cases", "extra_listings"]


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
    md = ["# Paper items that are missing or partial", "",
          "Written by `src/full/paper/make_all.py`. Each line names the item and the reason.", ""]
    md += [f"- **{r['item']}**: {r['why']}" for r in rows] or ["- none"]
    (common.OUT / "MISSING.md").write_text("\n".join(md) + "\n")
    meta = {"work": str(common.W), "agg": common.F5AGG, "items": log,
            "git": (common.REPO / "GIT_COMMIT").read_text().strip() if (common.REPO / "GIT_COMMIT").exists() else None}
    (common.OUT / "make_all.json").write_text(json.dumps(meta, indent=1) + "\n")
    if tr:
        tr.write(Path(a.trace), log)
    for it, st, s in log:
        print(f"{st:4s} {s:7.1f}s {it}")


if __name__ == "__main__":
    main()
