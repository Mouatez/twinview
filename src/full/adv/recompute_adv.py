"""Recompute the attack metrics (E31 adv-v2-*, E32 adv-e32-*) from the raw per-target paths and compare.

    python -I src/full/adv/recompute_adv.py --runs-dir $W/runs [--out <new dir>]

For each attack dir with log.jsonl.gz and metrics.json (attack.py format with token budgets): ASR G1/G2 at every
token budget and item checkpoint (cumulative: first step that reaches the goal), median tokens/items to G1/G2 and
mean tokens added, computed again from the per-target trajectories, must equal the stored values exactly.
Output (new dir): summary.json (per dir: n values compared, n different, first differences).
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np


def recompute(d: Path) -> dict:
    m = json.load(open(d / "metrics.json"))
    tbs = [int(x) for x in m["token_budgets"]]
    ibs = [int(x) for x in m["item_ckpts"]]
    rows = [json.loads(x) for x in gzip.open(d / "log.jsonl.gz", "rt")]
    n = max(1, len(rows))
    g1t = [r["g1_tok"] for r in rows]
    g2t = [r["g2_tok"] for r in rows]
    g1i = [r["g1_item"] for r in rows]
    g2i = [r["g2_item"] for r in rows]
    # the stored first-success values must follow from the trajectories
    traj_ok = all(r["g1_tok"] == next((p["tok"] for p in r["traj"] if not p["detected"]), None) and
                  r["g2_tok"] == next((p["tok"] for p in r["traj"] if p["flip"]), None) for r in rows)

    def asr(v, bs):
        return {str(b): round(sum(x is not None and x <= b for x in v) / n, 4) for b in bs}

    def med(v):
        v = [x for x in v if x is not None]
        return int(np.median(v)) if v else None
    new = {"n_targets": len(rows), "asr_g1": asr(g1t, tbs), "asr_g2": asr(g2t, tbs), "asr_g1_item": asr(g1i, ibs),
           "asr_g2_item": asr(g2i, ibs), "median_tokens_g1": med(g1t), "median_edits_g1": med(g1i),
           "median_tokens_g2": med(g2t), "median_edits_g2": med(g2i),
           "mean_tokens_added": round(float(np.mean([r["traj"][-1]["tok"] for r in rows])), 1) if rows else None}
    diff, cmp_ = [], 0
    for k, v in new.items():
        if isinstance(v, dict):
            for b, x in v.items():
                cmp_ += 1
                if m[k].get(b) != x:
                    diff.append(f"{k}[{b}] {m[k].get(b)} != {x}")
        else:
            cmp_ += 1
            if m.get(k) != v:
                diff.append(f"{k} {m.get(k)} != {v}")
    return {"dir": str(d), "n_values": cmp_, "n_diff": len(diff), "diff": diff[:5], "traj_consistent": traj_ok}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rd = Path(a.runs_dir)
    dirs = sorted(d for pat in ("*-xv-f-srand*-jv3-s[0-2]/adv-v2-A*", "*-xv-f-srand*-jv3-s[0-2]/adv-e32-*-A*")
                  for d in rd.glob(pat) if (d / "log.jsonl.gz").exists() and (d / "metrics.json").exists())
    res = [recompute(d) for d in dirs]
    out = Path(a.out or rd / f"{time.strftime('%Y-%m-%d-%H%M')}-e32-recompute-adv")
    out.mkdir(parents=True, exist_ok=False)
    summ = {"kind": "recompute-adv", "n_dirs": len(res), "n_values": sum(r["n_values"] for r in res),
            "n_diff": sum(r["n_diff"] for r in res), "traj_inconsistent": [r["dir"] for r in res if not r["traj_consistent"]],
            "dirs": res}
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print(json.dumps({k: summ[k] for k in ("n_dirs", "n_values", "n_diff", "traj_inconsistent")}))
    print(out)


if __name__ == "__main__":
    main()
