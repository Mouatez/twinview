"""Tables from runs/*/metrics.json (no hand-made numbers).

One row per run (sorted by name), key metrics of one part, as Markdown (default) or TSV.
Run:  python3 src/feas/report.py --runs-dir runs [--part val] [--filter r16] [--tsv] [--cols ...]
"""
import argparse
import glob
import json
import os

# column name -> path in metrics[part]
COLS = {
    "s2n_MRR": "retrieval.s2n.MRR",
    "s2n_R@1": "retrieval.s2n.R@1",
    "s2n_R@10": "retrieval.s2n.R@10",
    "n2s_MRR": "retrieval.n2s.MRR",
    "s2n_sa_MRR": "retrieval.s2n_same_arch.MRR",
    "n2s_dis_MRR": "retrieval.n2s_with_distractors.MRR",
    "det_lr_AUROC": "detection.lr.AUROC",
    "det_lr_F1": "detection.lr.macroF1",
    "det_lr_FPR95": "detection.lr.FPR@95TPR",
    "det_knn_AUROC": "detection.knn.AUROC",
    "det_ho_AUROC": "detection.source_holdout.lr.AUROC",
    "famS_lr_F1": "family_static.lr.macroF1",
    "famN_lr_F1": "family_net.lr.macroF1",
    "clu_S_wf_NMI": "clustering.static_weak_family.NMI",
    "clu_N_camp_ARI": "clustering.net_campaign.ARI",
    "transfer_F1": "label_transfer.knn.macroF1",
    "arch_from_net": "shortcut.arch_from_net_acc",
}


def get(d, path):
    for p in path.split("."):
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=os.environ.get("RUNS", "runs"))
    ap.add_argument("--part", default="val")
    ap.add_argument("--filter", default="", help="substring of the run dir name")
    ap.add_argument("--cols", default=",".join(COLS), help="comma list of: " + ",".join(COLS))
    ap.add_argument("--tsv", action="store_true")
    a = ap.parse_args()
    cols = a.cols.split(",")
    rows = []
    for mp in sorted(glob.glob(os.path.join(a.runs_dir, "*", "metrics.json"))):
        run = os.path.basename(os.path.dirname(mp))
        if a.filter not in run:
            continue
        m = json.load(open(mp))
        done = os.path.join(os.path.dirname(mp), "done.json")
        dj = json.load(open(done)) if os.path.exists(done) else {}
        r = [run, str(dj.get("steps", "-")), str(dj.get("best_step", "-"))]
        for c in cols:
            v = get(m.get(a.part, {}), COLS[c])
            r.append(f"{v:.3f}" if isinstance(v, (int, float)) else "-")
        rows.append(r)
    head = ["run", "steps", "best"] + cols
    if a.tsv:
        print("\t".join(head))
        for r in rows:
            print("\t".join(r))
        return
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")


if __name__ == "__main__":
    main()
