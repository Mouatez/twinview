"""E8 / E23 summary over seeds: mean, SD and n of the robust/score.py metrics, and the drop against the base variant.

    python -I src/full/robust/agg.py <kind> '<score dir glob>' [--out <json>]

<kind> = net | static | pairs | obf; one score dir per seed (the newest score-<kind>* dir per emb dir counts when the
glob matches several). Output: a markdown table on stdout; --out also writes the JSON
{variant: {metric: {mean, sd, n, drop_mean, drop_sd}}, "_runs": [...]}.
  net     metrics R p2s / s2p MRR (full and same-ISA gallery), F-sp and F-pp macro-F1, cosine to the base run
          embedding; drop = base - variant per seed (base = the "base" variant of the same score dir).
  static  AUROC, recall, FPR at the cal threshold, F-ss macro-F1, cosine to the original; drop vs "base|all".
          Also "matched": recall of the malware and FPR of the iotfw units present in both base and the variant
          (from preds.jsonl.gz), so the strip drop is on the same files.
  pairs   cosine packed/unpacked, recall per half, family agreement.
  obf     per corpus|pass: recall, family accuracy, cosine to the none member.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

NET = {"p2s_full_MRR": ("p2s|full", "MRR"), "s2p_full_MRR": ("s2p|full", "MRR"),
       "p2s_isa_MRR": ("p2s|same_isa", "MRR"), "s2p_isa_MRR": ("s2p|same_isa", "MRR"),
       "F-sp": ("F-sp_macroF1",), "F-pp": ("F-pp_macroF1",), "cos": ("cos_to_run_emb", "mean"),
       "n_active": ("n_active",)}
STATIC = {"AUROC": ("AUROC",), "recall": ("recall",), "FPR": ("FPR",), "F-ss": ("F-ss_macroF1",),
          "cos": ("cos_to_original",), "n": ("n",)}


def get(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d if isinstance(d, (int, float)) else None


def matched(sd: Path, thr: float) -> dict:
    """static: recall / FPR on the units present in base and in each variant."""
    sc = defaultdict(dict)
    y = {}
    with gzip.open(sd / "preds.jsonl.gz", "rt") as fh:
        for ln in fh:
            r = json.loads(ln)
            sc[r["variant"]][r["unit"]] = r["score"]
            y[r["unit"]] = r["y"]
    out = {}
    for v in sc:
        if v == "base":
            continue
        common = [u for u in sc[v] if u in sc["base"]]
        for kind, lab in (("recall", 1), ("FPR", 0)):
            us = [u for u in common if y[u] == lab]
            if us:
                out[f"{v}|matched"] = out.get(f"{v}|matched", {})
                out[f"{v}|matched"][kind] = float(np.mean([sc[v][u] >= thr for u in us]))
                out[f"{v}|matched"][f"{kind}_base"] = float(np.mean([sc["base"][u] >= thr for u in us]))
                out[f"{v}|matched"][f"n_{kind}"] = len(us)
    return out


def flatten(kind: str, M: dict, sd: Path) -> dict:
    """{variant: {metric: value}} of one score dir."""
    out = {}
    if kind == "net":
        for v, m in M.items():
            if not v.startswith("_"):
                out[v] = {k: get(m, p) for k, p in NET.items()}
    elif kind == "static":
        for v, m in M.items():
            if not v.startswith("_"):
                out[v] = {k: get(m, p) for k, p in STATIC.items()}
        for v, m in matched(sd, M["_meta"]["threshold"]).items():
            out[v] = m
    elif kind == "pairs":
        out["all"] = {k: M.get(k) for k in ("n", "cos_mean", "cos_p10", "recall_packed", "recall_unpacked", "family_agree")}
        for isa, m in (M.get("by_isa") or {}).items():
            out[f"isa:{isa}"] = dict(m)
    else:
        for v, m in M.items():
            if not v.startswith("_"):
                out[v] = {k: m.get(k) for k in ("n", "recall", "family_acc", "cos_to_none_mean", "n_ref_pairs")}
    return out


def ms(x):
    x = [v for v in x if v is not None]
    return (round(float(np.mean(x)), 4), round(float(np.std(x, ddof=1)), 4) if len(x) > 1 else 0.0, len(x)) if x else (None, None, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("net", "static", "pairs", "obf"))
    ap.add_argument("glob")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    by_parent = defaultdict(list)
    for p in sorted(glob.glob(a.glob)):
        p = Path(p)
        if (p / "metrics.json").exists():
            by_parent[p.parent].append(p)
    dirs = [sorted(v, key=lambda q: (len(q.name), q.name))[-1] for v in by_parent.values()]
    F = [flatten(a.kind, json.load(open(d / "metrics.json")), d) for d in dirs]
    ref = {"net": "base", "static": "base|all"}.get(a.kind)
    res = {"_runs": [str(d) for d in dirs]}
    variants = sorted({v for f in F for v in f})
    for v in variants:
        mets = sorted({k for f in F for k in f.get(v, {})})
        res[v] = {}
        for k in mets:
            vals = [f.get(v, {}).get(k) for f in F]
            m, s, n = ms(vals)
            row = {"mean": m, "sd": s, "n": n}
            if ref and v != ref and not v.endswith("|matched"):
                dr = [f[ref][k] - f[v][k] for f in F if f.get(ref, {}).get(k) is not None and f.get(v, {}).get(k) is not None]
                row["drop_mean"], row["drop_sd"], _ = ms(dr)
            if v.endswith("|matched") and not k.endswith("_base") and not k.startswith("n_"):
                dr = [f[v][f"{k}_base"] - f[v][k] for f in F if f.get(v, {}).get(k) is not None]
                row["drop_mean"], row["drop_sd"], _ = ms(dr)
            res[v][k] = row
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    mets = sorted({k for v in variants for k in res[v]})
    print(f"{a.kind}: {len(dirs)} score dirs")
    print("| variant | " + " | ".join(mets) + " |")
    print("|---|" + "---|" * len(mets))
    for v in variants:
        cells = []
        for k in mets:
            r = res[v].get(k)
            if not r or r["mean"] is None:
                cells.append("–")
            else:
                c = f"{r['mean']:.3f}±{r['sd']:.3f}"
                if r.get("drop_mean") is not None:
                    c += f" (Δ {r['drop_mean']:+.3f})"
                cells.append(c)
        print(f"| {v} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
