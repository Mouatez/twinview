"""F11 time drift (E15): S-time runs (train before 2017-12, 3 seeds); test metrics per month of the first VT
submission (paired test binaries): D-ss recall at the cal threshold, F-ss and F-ps fam3 macro-F1 (val-chosen
models). Computed from xeval preds.jsonl.gz and the manifest dates."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import (C, CLF, FULL, group, jsonl, manifest, metrics, save, style, units,  # noqa: E402
                               val_pick, xeval_dir)

MIN_N = 40


def macro_f1(y, p):
    from sklearn.metrics import f1_score
    labs = sorted(set(y))
    return f1_score(y, p, labels=labs, average="macro", zero_division=0)


def main():
    plt = style()
    runs = group("xv-f-stime-jv3", range(3))
    man = manifest()
    mF = {t: val_pick(runs, t, "macroF1", CLF) for t in ("F-ss@fam3", "F-ps@fam3")}
    per = defaultdict(lambda: defaultdict(list))  # metric -> month -> [seed values]
    nmon = defaultdict(int)
    for k, r in enumerate(runs):
        U = units(r)
        month = {}
        for u, row in U.items():
            if row.get("corpus") == "paired" and row["part"] == "test":
                d = man.get(row["md5"], {}).get("first_submission_date", "")
                if d:
                    month[u] = d[:7]
        thr = metrics(str(r))["D-ss"]["lr"]["threshold"]
        acc = defaultdict(lambda: defaultdict(list))
        for p in jsonl(xeval_dir(str(r), "test") / "preds.jsonl.gz"):
            u = p["unit"]
            if u not in month or p["part"] != "test":
                continue
            if p["task"] == "D-ss" and p["model"] == "lr" and p["y"] == 1:
                acc["D-ss recall"][month[u]].append(float(p["score"] >= thr))
            for t, m in mF.items():
                if p["task"] == t and p["model"] == m:
                    acc[t][month[u]].append((p["y"], p["pred"]))
        for mo, v in acc["D-ss recall"].items():
            if k == 0:
                nmon[mo] = len(v)
            if len(v) >= MIN_N:
                per["D-ss recall"][mo].append(np.mean(v))
        for t in mF:
            for mo, v in acc[t].items():
                if len(v) >= MIN_N:
                    per[t][mo].append(macro_f1([a for a, _ in v], [b for _, b in v]))
    months = sorted(m for m in nmon if nmon[m] >= MIN_N)
    fig, (a, b) = plt.subplots(2, 1, figsize=(FULL, 2.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    x = np.arange(len(months))
    for key, lab, col in (("D-ss recall", "D-ss recall (cal threshold)", C["blue"]),
                          ("F-ss@fam3", f"F-ss fam3 ({mF['F-ss@fam3']})", C["orange"]),
                          ("F-ps@fam3", f"F-ps fam3 ({mF['F-ps@fam3']})", C["aqua"])):
        m = [np.mean(per[key][mo]) if per[key].get(mo) else np.nan for mo in months]
        s = [np.std(per[key][mo], ddof=1) if len(per[key].get(mo, [])) > 1 else 0 for mo in months]
        a.errorbar(x, m, yerr=s, marker="o", ms=3, capsize=1.5, color=col, label=lab)
    a.set_ylim(0, 1.02)
    a.set_ylabel("test value (3 seeds)")
    a.legend(loc="lower left", fontsize=6, ncol=3)
    a.set_title("S-time: train on binaries first seen before 2017-12; test per month of first VT submission", loc="left")
    b.bar(x, [nmon[m] for m in months], color=C["gray"])
    b.set_ylabel("test binaries")
    b.set_xticks(x, months, rotation=60, fontsize=6)
    b.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "f11_time")


if __name__ == "__main__":
    main()
