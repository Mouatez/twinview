"""T8 VirusTotal-unknown block (E19, S-unk runs: train on VT-known only; 3 seeds) + E14 VT-unknown bin of the main runs."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import RUNS, f5v, fmt, jload, missing, msci, table  # noqa: E402
from full.paper.e19_block import all_runs  # noqa: E402


def ms(vals, d=3):
    m, s, c, n = msci(vals)
    return fmt(m, s, c, d, n)


def main():
    R = all_runs()
    if not R:
        missing("T8", "no S-unk runs")
        return
    g = lambda *p: [x for x in ([_get(r, p) for r in R]) if x is not None]  # noqa: E731
    rows = [
        ["U1 novelty", "median 1 − max cos to train malware", "VT-known test", ms(g("U1", "nn_dist_median_known"))],
        ["U1 novelty", "", "VT-unknown test", ms(g("U1", "nn_dist_median_unknown"))],
        ["U1 novelty", "share in a campaign with train members", "VT-known / VT-unknown",
         f"{ms(g('U1', 'share_known_in_train_campaign'))} / {ms(g('U1', 'share_unknown_in_train_campaign'))}"],
        ["U2 attribution", "kNN-10 vote threshold with precision ≥ 0.95 on VT-known", "threshold",
         ms(g("U2", "thr_prec95"), 2)],
        ["U2 attribution", "coverage of VT-unknown at that threshold", "share", ms(g("U2", "coverage_unknown_at_prec95"))],
        ["U2 attribution", "agreement with the C2-campaign majority family", f"n = {max(g('U2', 'campaign_n'))} per seed",
         ms(g("U2", "campaign_agree"))],
    ] + yara_rows() + [
        ["U3 detection", "TPR at the D-ss cal threshold (lr)", "VT-known / VT-unknown",
         f"{ms(g('U3', 'TPR_known'))} / {ms(g('U3', 'TPR_unknown'))}"],
        ["U4 retrieval", "MRR p→s, same-ISA gallery", "VT-known / VT-unknown",
         f"{ms(g('U4', 'MRR_p2s_known'))} / {ms(g('U4', 'MRR_p2s_unknown'))}"],
        ["--"],
        ["E14 (main S-rand runs)", "TPR of VT-unknown paired test binaries", "D-ss lr / D-ps proto-q100",
         f"{f5v('E14/lr/vt_unknown/TPR')} / {f5v('E14/D-ps:proto-q100/vt_unknown/TPR')}"],
        ["E14 (main S-camp runs)", "TPR of VT-unknown paired test binaries", "D-ss lr / D-ps proto-q100",
         f"{f5v('E14/lr/vt_unknown/TPR', 'scamp')} / {f5v('E14/D-ps:proto-q100/vt_unknown/TPR', 'scamp')}"],
    ]
    table("t8_vtunk", ["check", "measure", "group", "value"], rows, wide=True, align="llll",
          caption="VirusTotal-unknown binaries: automatic checks U1-U4 (S-unk, train on VT-known only).",
          notes=(f"Mean ± SD [t 95 % CI] over {len(R)} S-unk seeds; test = "
                 f"{R[0]['n_test_known']} VT-known and {R[0]['n_test_unknown']} VT-unknown paired binaries. "
                 "There is no ground truth for VT-unknown samples; each check is indirect. U4 queries = active test runs."))


def yara_rows() -> list:
    """E19 U2(c) from the newest runs/*-e19-yara (src/full/study/yara_e19.py)."""
    ds = sorted(RUNS.glob("*-e19-yara/metrics.json"))
    if not ds:
        missing("T8 U2(c) YARA", "no runs/*-e19-yara dir (src/full/study/yara_e19.py)")
        return [["U2 attribution", "public YARA rules (Mirai, Gafgyt, Tsunami)", "–", "not run (see MISSING)"]]
    M = jload(ds[-1])
    c = jload(ds[-1].parent / "config.json")
    k = M["knn_vs_yara"]
    ku = k["agree_unknown"]["values"]
    nu = max(d["n_unknown"] for d in k["per_run"].values())
    return [
        ["U2 attribution", f"public YARA rules (Elastic, commit {c['rules_commit'][:7]}): a family rule matches",
         "VT-known / VT-unknown", f"{M['yara_known']['coverage']:.3f} / {M['yara_unknown']['coverage']:.3f}"],
        ["U2 attribution", "YARA family = AVClass family (rule check)", f"VT-known, n = {M['rules_vs_avclass']['n']}",
         f"{M['rules_vs_avclass']['agreement']:.3f}"],
        ["U2 attribution", "kNN family = YARA family (one-family match)", f"VT-unknown, n = {nu}", ms(ku)],
    ]


def _get(r, p):
    for k in p:
        if not isinstance(r, dict) or k not in r:
            return None
        r = r[k]
    return r


if __name__ == "__main__":
    main()
