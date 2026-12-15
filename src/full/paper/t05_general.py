"""T5 generalization: iotfw source holdout (E10), open set (E12, LOFO), cross-dataset (E16), cross-ISA LOAO (E17),
time split (E15) and seeds summary. Values: mean ± SD over seeds [t 95 % CI] unless noted."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import (CLF, DET_CLF, SRAND, cell, f5v, fmt, get, group, metrics, missing, msci,  # noqa: E402
                               rp, table, val_pick)

LOAO = ["arm", "mips", "mipsel", "ppc", "x86", "x86_64", "m68k-sh4"]


def vendor_pass(run, key: str = "E10-vendor") -> dict | None:
    """E10-vendor metrics of the newest xeval pass of a run that has them (xeval.py --vendor-holdout)."""
    import json
    for d in sorted(Path(run).glob("xeval*"), key=lambda p: (len(p.name), p.name), reverse=True):
        if (d / "metrics.json").exists():
            M = json.load(open(d / "metrics.json"))
            if key in M:
                return M[key]
    return None


def mrow(block, item, metric, vals, d=3):
    m, s, c, n = msci(vals)
    return [block, item, metric, fmt(m, s, c, d, n) if m is not None else "–", str(n)]


def main():
    rows = []
    srand = [rp(r) for r in SRAND]
    # E10 iotfw source holdout (D-ss, val-chosen model)
    model = val_pick(srand, "D-ss", "AUROC", DET_CLF)
    srcs = sorted(((metrics(str(srand[0])) or {}).get("D-ss", {}).get(model, {}).get("source_holdout") or {})
                  .get("per_source", {}))
    for s in srcs:
        vals = [get(metrics(str(r)), "D-ss", model, "source_holdout", "per_source", s, "AUROC") for r in srand]
        rows.append(mrow("E10 iotfw source holdout", f"left-out source {s} ({model})", "D-ss AUROC", vals, 4))
    rows.append(["--"])
    # E10 iotfw vendor holdout (xeval --vendor-holdout pass; benign test = pool ELF only in the vendor's images)
    vend = [vendor_pass(r) for r in srand]
    if not any(vend):
        missing("T5 E10 vendor holdout", "no xeval pass with the E10-vendor key in the S-rand runs")
    else:
        for v in sorted(next(x for x in vend if x)["per_vendor"]):
            vals = [get(x, "per_vendor", v, model, "holdout", "AUROC") if x else None for x in vend]
            fpr = [get(x, "per_vendor", v, model, "holdout", "FPR") if x else None for x in vend]
            nb = next(x for x in vend if x)["per_vendor"][v]["n_benign"]
            rows.append(mrow("E10 iotfw vendor holdout", f"left-out vendor {v} ({nb} ELF, {model})", "D-ss AUROC",
                             vals, 4))
            rows.append(mrow("E10 iotfw vendor holdout", f"left-out vendor {v}", "FPR at cal threshold", fpr, 4))
        ow = [vendor_pass(r, "E10-owrt-time") for r in srand]
        if any(ow):
            for key, lab in (("AUROC", "D-ss AUROC"), ("FPR", "FPR at cal threshold")):
                vals = [get(x, "per_vendor", "owrt-time", model, "holdout", key) if x else None for x in ow]
                nb = next(x for x in ow if x)["per_vendor"]["owrt-time"]["n_benign"]
                rows.append(mrow("E10 OpenWrt release-series time split", f"series ≥ 23.05 held out ({nb} ELF, {model})",
                                 lab, vals, 4))
        rows.append(["--"])
    # E12 open set: main runs (hajime, msrc novel families) and LOFO runs
    for grp, lab in (("hajime", "hajime (main runs)"), ("msrc:pnscan", "msrc pnscan (novel)"),
                     ("msrc:redmenshen", "msrc redmenshen (novel)"), ("msrc:lightaidra", "msrc lightaidra")):
        rows.append(["E12 open set", lab + ", static", "AUROC k10", f5v(f"E12/static/k10/{grp}/AUROC", ci=True), "5"])
    rows.append(["E12 open set", "hajime (main runs), network", "AUROC k10",
                 f5v("E12/network/k10/hajime/AUROC", ci=True), "5"])
    for lf in ("mirai", "tsunami"):
        runs = group(f"xv-f-lofo-{lf}-jv3", range(3))
        for view in ("static", "network"):
            for sc in ("k10", "proto"):
                vals = []
                for r in runs:
                    M = None
                    for part in ("test",):
                        M = metrics(str(r), part)
                    vals.append(get(M, "E12", view, sc, f"lofo:{lf}", "AUROC"))
                if any(v is not None for v in vals):
                    rows.append(mrow("E12 open set (LOFO)", f"left-out {lf}, {view}", f"AUROC {sc}", vals))
    rows.append(["--"])
    # E16 cross-dataset (static)
    pre = "E16-2122/iotmal_seen_2122|all"
    rows.append(["E16 cross-dataset", "iotmal 2021-22 (23 674), detection", "recall at cal threshold",
                 f5v(f"{pre}/recall_cal", ci=True), "5"])
    rows.append(["E16 cross-dataset", "iotmal 2021-22, family", "fam3 macro-F1 kNN10 all fit malware",
                 f5v(f"{pre}/family/knn10-all/macroF1", ci=True), "5"])
    rows.append(["E16 cross-dataset", "iotmal 2021-22, family from pcaps", "fam3 macro-F1 kNN10 pcap gallery",
                 f5v(f"{pre}/family/knn10-pcap/macroF1", ci=True), "5"])
    pre = "E16-msrc/msrc_evalparts_srand|all"
    rows.append(["E16 cross-dataset", "msrc builds (420), detection", "recall at cal threshold",
                 f5v(f"{pre}/recall_cal", ci=True), "5"])
    rows.append(["E16 cross-dataset", "msrc builds, family", "fam3 macro-F1 kNN10 all fit malware",
                 f5v(f"{pre}/family/knn10-all/macroF1", ci=True), "5"])
    rows.append(["E16 cross-dataset", "msrc builds, family from pcaps", "fam3 macro-F1 kNN10 pcap gallery",
                 f5v(f"{pre}/family/knn10-pcap/macroF1", ci=True), "5"])
    rows.append(["--"])
    # E17 LOAO (1 seed each): test malware of the left-out ISA only
    n_loao = 0
    for isa in LOAO:
        runs = group(f"xv-f-loao-{isa}-jv3", range(1))
        if not runs:
            continue
        M = metrics(str(runs[0]), "test", "loao")
        L = (M or {}).get("loao")
        if not L:
            continue
        n_loao += 1
        v = [get(L, "D-ss", "lr", "AUROC"), get(L, "D-ss", "lr", "TPR@1%FPR"), get(L, "D-ps", "proto-q100", "recall"),
             get(L, "F-ss@fam3", "lr", "macroF1"), get(L, "R", "s2p|same_isa", "MRR"), get(L, "R", "p2s|same_isa", "MRR")]
        txt = (f"D-ss AUROC {v[0]:.4f}, TPR@1%FPR {v[1]:.3f}" if v[0] is not None else "D-ss –")
        txt += f"; D-ps recall {v[2]:.3f}" if v[2] is not None else ""
        txt += f"; F-ss fam3 {v[3]:.3f}" if v[3] is not None else ""
        txt += f"; R MRR {v[4]:.3f} / {v[5]:.3f}" if v[4] is not None else ""
        rows.append(["E17 LOAO (1 seed)", f"left-out {isa.replace('-', '+')}", "lr / proto-q100", txt, "1"])
    if n_loao == 0:
        missing("T5 E17 rows", "the LOAO test passes (xeval --loao) have no metrics yet")
    rows.append(["--"])
    # E15 time split (S-time, 3 seeds): same tasks as T3 on the later test period
    for stem, lab in (("xv-f-stime-jv3", "E15 S-time (test from 2017-12)"), ("xv-f-sunk-jv3", "E19 S-unk (test = VT-unknown + rest)")):
        runs = group(stem, range(3))
        for task, met, models, fixed, name in (("D-ss", "F1", DET_CLF, None, "D-ss F1"),
                                              ("D-ps", "F1", None, "proto-q100", "D-ps F1 (q100)"),
                                              ("F-ss@fam3", "macroF1", CLF, None, "F-ss fam3"),
                                              ("F-ps@fam3", "macroF1", CLF, None, "F-ps fam3")):
            txt, model, *_ = cell(runs, task, met, models or [], None, fixed=fixed)
            rows.append([lab, f"{name} ({model})", "test", txt, str(len(runs))])
        vals = [get(metrics(str(r)), "R", "s2p|same_isa", "MRR") for r in runs]
        rows.append(mrow(lab, "R s→p MRR", "test", vals))
    table("t5_general", ["block", "item", "metric", "value", "seeds"], rows, wide=True, align="lllll",
          caption="Generalization: benign source and vendor holdout, open set, cross-dataset, cross-ISA and time split.",
          notes=("Mean ± SD [t 95 % CI over seeds]. Downstream models chosen on val. Open-set score k10 = 1 − mean "
                 "cosine to the 10 nearest known units; proto = 1 − max cosine to the known-family prototypes. E16: "
                 "downstream models fit on the S-rand train part, no retraining. E10 vendor: downstream fit and cal "
                 "without any iotfw unit of the vendor's images; benign test = all pool ELF only in that vendor's "
                 "images; the encoder is not retrained. LOAO: one seed per left-out ISA; "
                 "test malware of that ISA only, all test iotfw; m68k+sh4 have no pcaps (no R, no D-ps)."))


if __name__ == "__main__":
    main()
