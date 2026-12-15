"""E31 black-box transfer: the adversarial static texts of one seed run (attack.py adv_texts.jsonl.gz) are
embedded and scored with every other seed encoder (D-ss evasion still holds?). GPU.

    source scripts/env.sh; CUDA_VISIBLE_DEVICES=<g> $PY -I src/full/adv/transfer.py \
        --source <srand s0 run>/adv-A1 --runs <s1 run>,<s2 run> --spec docs/full/spec_v1.json \
        --out <srand s0 run>/adv-A1/transfer.json

For each target encoder, the transfer ASR = share of the source adversarial texts that the target D-ss scores
benign (prob < the target cal threshold). Reported next to the source (white-box) ASR on the same texts.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feas"))
from full import paths as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="an adv-<attack> dir with adv_texts.jsonl.gz")
    ap.add_argument("--runs", required=True, help="comma list of target train_xv run dirs")
    ap.add_argument("--spec", default=str(P.REPO / "docs/full/spec_v1.json"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from full.adv.score1 import Scorer
    src = Path(a.source).resolve()
    rows = [json.loads(x) for x in gzip.open(src / "adv_texts.jsonl.gz", "rt")]
    texts = [r["text"] for r in rows]
    out = {"kind": "adv-transfer", "source": str(src), "n": len(rows), "targets": {}}
    for rd in a.runs.split(","):
        sc = Scorer(rd, a.spec)
        E = sc.embed_texts(texts, "static")
        benign = [sc.dss_prob(E[i])[0] < sc.thr for i in range(len(rows))]
        out["targets"][str(Path(rd).name)] = {"transfer_asr_g1": round(float(np.mean(benign)), 4),
                                               "cal_threshold": sc.thr}
        del sc
    dst = Path(a.out or src / "transfer.json")
    json.dump(out, open(dst, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
