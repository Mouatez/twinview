"""T3 main results: ours (val-chosen downstream model) vs baselines, S-rand v2 and S-camp test (E4, E7, E9, E24, E25)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import (CLF, DET_CLF, SCAMP, SRAND, X0, agg_json, cell, fmt, get, group, jload,  # noqa: E402
                               metrics, msci, rp, table)

COLS = [("R s→p MRR", "R", "s2p", ("same_isa", "MRR")), ("R p→s MRR", "R", "p2s", ("same_isa", "MRR")),
        ("D-ss AUROC", "D-ss", None, ("AUROC",)), ("D-ss F1", "D-ss", None, ("F1",)),
        ("D-ps F1", "D-ps", "proto-q100", ("F1",)),
        ("F-ss", "F-ss@fam3", None, ("macroF1",)), ("F-pp", "F-pp@fam3", None, ("macroF1",)),
        ("F-sp", "F-sp@fam3", None, ("macroF1",)), ("F-ps", "F-ps@fam3", None, ("macroF1",))]


def bl_metrics(run: Path) -> dict | None:
    if (run / "metrics.json").exists():
        return jload(run / "metrics.json")
    return metrics(str(run), "test")


def bl_row(label, runs, model_of):
    """Baselines: a fixed model (no val pass exists for the baselines); mean ± SD over seeds."""
    row = [label]
    for _, task, fixed, met in COLS:
        model = fixed if task in ("R", "D-ps") else model_of(task)
        if model is None:
            row.append("–")
            continue
        if task == "R":
            vals = [get(bl_metrics(r), "R", f"{fixed}|same_isa", "MRR") for r in runs]
        else:
            vals = [get(bl_metrics(r), task, model, *met) for r in runs]
        m, s, _, n = msci(vals)
        row.append(fmt(m, s, None, 3, n) if m is not None else "–")
    return row


def ours_row(label, runs, agg, ci=True):
    row, chosen = [label], []
    for name, task, fixed, met in COLS:
        if task == "R":
            vals = [get(metrics(str(r)), "R", f"{fixed}|{met[0]}", met[1]) for r in runs]
            a = (agg or {}).get(f"R|{fixed}|same_isa|MRR")
            vals = a["seeds"] if a and a.get("seeds") else vals
            m, s, c, n = msci(vals)
            c = tuple(a["ci95"]) if a else c
            row.append(fmt(m, s, c if ci else None, 3, n))
            continue
        models = DET_CLF if task.startswith("D-") else CLF
        txt, model, *_ = cell(runs, task, met[0], models, agg, fixed=fixed, ci=ci)
        row.append(txt)
        chosen.append(f"{name}: {model}")
    return row, chosen


def l3_row(runs):
    row = ["L3 C2 string match (leak bound)"]
    for _, task, fixed, met in COLS:
        if task != "R":
            row.append("–")
            continue
        vals = [get(metrics(str(r)), "R", "L3", f"{fixed}|same_isa", "MRR") for r in runs]
        m, s, _, n = msci(vals)
        row.append(fmt(m, None, None, 3))
    return row


def main():
    header = ["method"] + [c[0] for c in COLS]
    rows, notes_models = [], []
    for split, runs, aggname in (("S-rand v2", SRAND, "f-srand-jv3"), ("S-camp", SCAMP, "f-scamp-jv3")):
        runs = [rp(r) for r in runs]
        sp = "srand" if "rand" in split else "scamp"
        rows.append([f"{split} (test)"] + [""] * len(COLS))
        r, chosen = ours_row("Ours: jina + LoRA, one space (5 seeds)", runs, agg_json(aggname))
        rows.append(r)
        notes_models.append(f"{split}: " + ", ".join(chosen))
        if sp == "srand":
            rows.append(bl_row("Frozen jina, no training (X0, 1 run)", [rp(X0)], lambda t: "lr"))
        rows.append(bl_row("Frozen jina + CCA (5)", group(f"bl-f-{sp}-cca-frozen"), lambda t: "lr"))
        rows.append(bl_row("Handcrafted static × flow CCA (5)", group(f"bl-f-{sp}-cca-hc"), lambda t: "lr"))
        rows.append(bl_row("Handcrafted + LightGBM, no tool columns (5)", group(f"bl-f-{sp}-trees-notool"),
                           lambda t: "lgbm"))
        rows.append(bl_row("Handcrafted + LightGBM, all columns (5)", group(f"bl-f-{sp}-trees-all"), lambda t: "lgbm"))
        rows.append(bl_row("MalConv raw bytes (5)", group(f"bl-f-{sp}-malconv"), lambda t: "malconv"))
        rows.append(bl_row("Packet CNN (5)", group(f"bl-f-{sp}-pktcnn"), lambda t: "pktcnn"))
        rows.append(l3_row(runs))
        rows.append(["--"])
    rows = rows[:-1]
    table("t3_main", header, rows, wide=True,
          caption="Main results on the test parts: ours vs baselines. Mean ± SD over seeds [95 % CI].",
          notes=("R = MRR with a same-ISA gallery. D-ss = static malware vs iotfw; D-ps = pcap-only threshold "
                 "(proto-q100) on the static test units; F-xy = fam3 macro-F1, query view x, gallery/fit view y. "
                 "Ours: the downstream model of each task is chosen on val (mean over seeds), then one test pass; "
                 "CI = cluster bootstrap by near-duplicate group (xagg), CI of rows without bootstrap = t interval over seeds. "
                 "Baselines have no val pass: the model is fixed before the test (lr on CCA spaces, LightGBM on "
                 "handcrafted features). Trees and CNNs have no shared space, so R, D-ps, F-sp and F-ps do not apply. "
                 "L3 matches raw C2 IPs, domains and ports (no masks); it is a leak bound, not a fair baseline. "
                 "Val-chosen models: " + "; ".join(notes_models) + "."))


if __name__ == "__main__":
    main()
