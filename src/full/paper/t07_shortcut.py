"""T7 shortcut and leakage tests (E20-E22, H0 floors, S-camp) and extra/shortcut_summary (same rows, more detail)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import (CLF, DET_CLF, SCAMP, SRAND, W, agg_json, cell, fmt, get, group, jload,  # noqa: E402
                               metrics, msci, rp, table)


def rmrr(runs, d="s2p", agg=None):
    a = (agg or {}).get(f"R|{d}|same_isa|MRR")
    vals = a["seeds"] if a else [get(metrics(str(r)), "R", f"{d}|same_isa", "MRR") for r in runs]
    m, s, c, n = msci(vals)
    return fmt(m, s, None, 3, n), m


def main():
    srand, scamp = [rp(r) for r in SRAND], [rp(r) for r in SCAMP]
    A, AC = agg_json("f-srand-jv3"), agg_json("f-scamp-jv3")
    rows = []
    H = jload(W / "data/full/h0_sets.json")["sets"]
    for corp in ("paired", "iotmal"):
        p = H["set_srand"]["probes"][f"{corp}_vs_iotfw"]
        rows.append(["H0 floor: one metadata feature", f"{corp} vs iotfw (S-rand v2)", "AUROC",
                     f"link type {p['linkage']:.3f}; libc {p['libc']:.3f}; UPX {p['upx']:.3f}; stripped {p['stripped']:.3f}"])
    for pr, lab in (("link_type_only", "link type only"), ("size_only", "file size only"),
                    ("corpus_id_malware", "corpus id (paired vs iotmal)")):
        a = A.get(f"probe|{pr}|AUROC")
        rows.append(["Shortcut probe on test", lab, "AUROC", f"{a['mean']:.3f}" if a else "–"])
    t, m, *_ = cell(srand, "D-ss", "AUROC", DET_CLF, A)
    rows.append(["Ours, all test units", f"D-ss ({m})", "AUROC", t])
    vals = [get(metrics(str(r)), "D-ss", m, "matched", "AUROC") for r in srand]
    mm, s, c, n = msci(vals)
    rows.append(["Ours, matched test units", "same ISA × link type × stripped × size bin", "D-ss AUROC",
                 fmt(mm, s, c, 4, n)])
    t2, m2, *_ = cell(srand, "D-ss-paired", "AUROC", DET_CLF, A)
    rows.append(["Ours, paired malware only", f"D-ss-paired ({m2})", "AUROC", t2])
    rows.append(["--"])
    # E20 masks
    for cid, lab in (("m1", "M1 toolchain + loader masks (static)"), ("leaky", "L leaky: no c2/tool/alias masks")):
        runs, ag = group(f"xv-f-srand-{cid}", range(3)), agg_json(f"f2-{cid}")
        td, md, *_ = cell(runs, "D-ss", "F1", DET_CLF, ag, ci=False)
        tf, mf, *_ = cell(runs, "F-ps@fam3", "macroF1", CLF, ag, ci=False)
        rows.append(["E20 field masking", lab, "D-ss F1 / F-ps fam3 / R s→p / R p→s",
                     f"{td} / {tf} / {rmrr(runs, 's2p', ag)[0]} / {rmrr(runs, 'p2s', ag)[0]}"])
    td, _, *_ = cell(srand, "D-ss", "F1", DET_CLF, A, ci=False)
    tf, _, *_ = cell(srand, "F-ps@fam3", "macroF1", CLF, A, ci=False)
    rows.append(["E20 field masking", "spec v1 (masks on; ours)", "D-ss F1 / F-ps fam3 / R s→p / R p→s",
                 f"{td} / {tf} / {rmrr(srand, 's2p', A)[0]} / {rmrr(srand, 'p2s', A)[0]}"])
    l3 = [get(metrics(str(r)), "R", "L3", f"{d}|same_isa", "MRR") for r in srand[:1] for d in ("s2p", "p2s")]
    rows.append(["E20 field masking", "L3 raw C2 string match (no learning)", "R s→p / R p→s",
                 f"{l3[0]:.3f} / {l3[1]:.3f}"])
    rows.append(["--"])
    # E21 run split vs hash split
    rs = group("xv-f-srunsplit-jv3", range(1))
    if rs:
        for task, met, models, nm in (("F-ps@fam3", "macroF1", CLF, "F-ps fam3"), ("F-pp@fam3", "macroF1", CLF, "F-pp fam3")):
            a, ma, *_ = cell(rs, task, met, models, None, ci=False)
            b, mb, *_ = cell(srand, task, met, models, A, ci=False)
            rows.append(["E21 split method", f"{nm}: run split (1 seed) vs hash split (5)", "macro-F1", f"{a} vs {b}"])
        rows.append(["E21 split method", "R: run split vs hash split", "MRR s→p / p→s",
                     f"{rmrr(rs, 's2p')[0]} / {rmrr(rs, 'p2s')[0]} vs {rmrr(srand, 's2p', A)[0]} / {rmrr(srand, 'p2s', A)[0]}"])
    rows.append(["--"])
    # campaign-disjoint split
    for task, met, models, nm in (("F-ss@fam3", "macroF1", CLF, "F-ss fam3"), ("F-ps@fam3", "macroF1", CLF, "F-ps fam3"),
                                  ("D-ps", "F1", None, "D-ps F1 (q100)")):
        fx = "proto-q100" if task == "D-ps" else None
        a, *_ = cell(scamp, task, met, models or [], AC, ci=False, fixed=fx)
        b, *_ = cell(srand, task, met, models or [], A, ci=False, fixed=fx)
        rows.append(["S-camp (campaign-disjoint)", f"{nm}: S-camp vs S-rand", met, f"{a} vs {b}"])
    rows.append(["--"])
    # E22 header vs payload
    for cid, lab in (("nh", "N-h header-only network view"), ("np", "N-p protocol labels only")):
        runs, ag = group(f"xv-f-srand-{cid}", range(3)), agg_json(f"f2-{cid}")
        a, *_ = cell(runs, "F-pp@fam3", "macroF1", CLF, ag, ci=False)
        b, *_ = cell(runs, "F-sp@fam3", "macroF1", CLF, ag, ci=False)
        rows.append(["E22 header vs payload", lab, "F-pp / F-sp fam3 / R s→p", f"{a} / {b} / {rmrr(runs, 's2p', ag)[0]}"])
    header = ["test", "setting", "metric", "value"]
    notes = ("S-rand v2 test unless noted; mean ± SD over seeds (5 main, 3 ablation, 1 run split). H0 floors: a "
             "classifier on one metadata feature, train → test. The matched set pairs each malware unit with an iotfw "
             "unit of the same ISA, link type, stripped state and size bin. The leaky run shows how much R comes "
             "from C2 strings that match across the views.")
    table("t7_shortcut", header, rows, wide=True, align="llll", caption="Shortcut and leakage tests.", notes=notes)
    table("shortcut_summary", header, rows, wide=True, align="llll", sub="extra",
          caption="Shortcut and leakage summary for reviewers (H0 floors, masks, leaky model, M1, run split, S-camp).",
          notes=notes)


if __name__ == "__main__":
    main()
