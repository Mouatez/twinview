"""T4 family classification and label transfer (E7): fam3 / fam2 macro-F1 per task, val-chosen clf and kNN model."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import CLF, KNN, SCAMP, SRAND, agg_json, cell, fmt, msci, rp, table  # noqa: E402

TASKS = [("F-ss", "static → static (all malware)"), ("F-ss-paired", "static → static (paired only)"),
         ("F-pp", "pcap → pcap"), ("F-sp", "static → pcap (transfer)"), ("F-ps", "pcap → static (transfer)")]


def main():
    header = ["split", "task", "fam3 clf", "fam3 kNN", "fam2 clf", "fam3 clf, clean labels"]
    rows = []
    for split, runs, an in (("S-rand v2", SRAND, "f-srand-jv3"), ("S-camp", SCAMP, "f-scamp-jv3")):
        runs, agg = [rp(r) for r in runs], agg_json(an)
        for t, label in TASKS:
            c3, m3, *_ = cell(runs, f"{t}@fam3", "macroF1", CLF, agg)
            k3, mk, *_ = cell(runs, f"{t}@fam3", "macroF1", KNN, agg)
            c2, m2, *_ = cell(runs, f"{t}@fam2", "macroF1", CLF, agg)
            a = (agg or {}).get(f"{t}@fam3|{m3}|macroF1_clean")
            cl = fmt(*msci(a["seeds"])[:2], tuple(a["ci95"])) if a else "–"
            rows.append([split, f"{label}", f"{c3} ({m3})", f"{k3} ({mk})", f"{c2} ({m2})", cl])
        rows.append(["--"])
    table("t4_family", header, rows[:-1], wide=True,
          caption="Family attribution and cross-view label transfer (test, 5 seeds): macro-F1, mean ± SD [95 % CI].",
          notes=("fam3 = gafgyt, mirai, tsunami; fam2 = gafgyt, mirai. Query view → fit/gallery view; the encoder is "
                 "frozen after training. The model in brackets is chosen on val (mean over seeds). CI = cluster "
                 "bootstrap by near-duplicate group. Clean labels = paired units whose AVClass label no label-noise "
                 "source contradicts."))


if __name__ == "__main__":
    main()
