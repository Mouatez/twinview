"""E31 aggregation: attack-run metrics (adv/attack.py) over the seed runs -> docs/full/full/e31.json.

    python -I src/full/adv/agg.py --runs-dir $W/runs --prefix xv-f-srand-jv3 --seeds 0,1,2 \
        --out docs/full/full/e31.json [--mit-runs <names>] [--transfer <dir>] [--problem <dir>]

Reads each run's adv-<attack>/metrics.json (A0, A1, A2, A3, Ar, A4). Reports ASR vs budget per attack and goal
(mean/SD over seeds), median edits, mean tokens, and the adaptive gain over Ar (A1 - Ar at the max budget).
Optional: a mitigation run group (clean metrics from its xeval + ASR of its adv runs), a transfer summary and a
problem-space summary (problem_space.py) copied in.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402

ATTACKS = ["A0", "A1", "A2", "A3", "Ar", "A4"]


def ms(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None
    return {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0,
            "n": len(v)}


def clean(runs):
    """Clean test metrics of a run group, as T03 reads them (val-chosen downstream model, mean/SD over seeds)."""
    from full.paper.common import CLF, DET_CLF, get, metrics, val_pick
    out = {}
    for name, task, met in (("D-ss AUROC", "D-ss", "AUROC"), ("D-ss F1", "D-ss", "F1"),
                            ("F-ss", "F-ss@fam3", "macroF1"), ("F-ps", "F-ps@fam3", "macroF1"),
                            ("F-pp", "F-pp@fam3", "macroF1")):
        model = val_pick(runs, task, met, DET_CLF if task.startswith("D-") else CLF)
        vals = [get(metrics(str(r), "test"), task, model, met) for r in runs] if model else []
        out[name] = dict(ms(vals) or {}, model=model)
    for d in ("s2p", "p2s"):
        out[f"R {d} MRR"] = ms([get(metrics(str(r), "test"), "R", f"{d}|same_isa", "MRR") for r in runs])
    return out


def newest(run: Path, name: str, need: str = "metrics.json"):
    import re
    ds = sorted([d for d in run.glob(f"{name}*") if (d / need).exists() and re.fullmatch(re.escape(name) + r"(-\d+)?", d.name)],
                key=lambda d: (len(d.name), d.name))
    return json.load(open(ds[-1] / need)) if ds else None


CLEAN_KEYS = ("F1", "AUROC", "recall", "FPR_iotfw", "TPR@1%FPR", "F-ss", "threshold")


def defences(rd: Path, runs: list, mruns: list, seeds: list) -> dict:
    """E32 section: clean metrics per defence (one definition, adv/defend.py) and the adaptive attacks."""
    d2runs = [sorted(rd.glob(f"*-xv-e32-d2-f-srand-jv3-s{s}"))[-1] for s in seeds
              if sorted(rd.glob(f"*-xv-e32-d2-f-srand-jv3-s{s}"))]

    def agg_clean(ms_list, fss_from=None):
        out = {}
        for k in CLEAN_KEYS:
            v = [m.get(k) if m else None for m in ms_list]
            if k == "F-ss" and fss_from is not None:
                v = [f.get("F-ss") if f else None for f in fss_from]
            out[k] = ms(v)
        return out
    base_eval = [newest(r, "def-eval") for r in runs]
    mit_eval = [newest(r, "def-eval") for r in mruns]
    d2_eval = [newest(r, "def-eval") for r in d2runs]
    clean = {
        "none": agg_clean(base_eval),
        "D1": agg_clean([newest(r, "def-d1") for r in runs], base_eval),
        "D1g": agg_clean([newest(r, "def-d1g") for r in runs], base_eval),
        "D2": agg_clean(d2_eval),
        "D1+D2": agg_clean([newest(r, "def-d1d2") for r in runs], d2_eval),
        "D-ss v D1": agg_clean([newest(r, "def-dssd1") for r in runs], base_eval),
        "mitigation": agg_clean(mit_eval),
        "mitigation+D1": agg_clean([newest(r, "def-d1") for r in mruns], mit_eval)}
    d1m = [newest(r, "def-d1", "cal.json") for r in runs + mruns]
    att = {}
    for label, group, pre in (("D1", runs, "adv-e32-d1-"), ("D2", runs, "adv-e32-d2-"),
                              ("D1+D2", runs, "adv-e32-d1d2-"), ("D-ss v D1", runs, "adv-e32-dssd1-"),
                              ("D1g", runs, "adv-e32-d1gx-"), ("D1g (base-gradient filter)", runs, "adv-e32-d1g-"),
                              ("mitigation+D1", mruns, "adv-e32-d1-")):
        att[label] = {}
        for atk in ("A1", "A2", "A3", "Ar"):
            pres = [pre] + (["adv-e32-d1g-"] if pre == "adv-e32-d1gx-" else [])  # Ar (random) has no filter
            ml = []
            for r in group:
                for p_ in pres:
                    if (r / f"{p_}{atk}" / "metrics.json").exists():
                        ml.append(json.load(open(r / f"{p_}{atk}" / "metrics.json")))
                        break
            if not ml:
                continue
            bs = sorted({int(k) for m in ml for k in m.get("asr_g1", {})})
            att[label][atk] = {
                "n_seed": len(ml), "budget": ml[0].get("budget"), "n_targets": ms([m.get("n_targets") for m in ml]),
                "asr_g1": {str(b): ms([m["asr_g1"].get(str(b)) for m in ml]) for b in bs},
                "asr_g2": {str(b): ms([m["asr_g2"].get(str(b)) for m in ml]) for b in bs},
                "median_tokens_g1": ms([m.get("median_tokens_g1") for m in ml]),
                "mean_tokens_added": ms([m.get("mean_tokens_added") for m in ml])}
    a3r = {}
    for dname in ("d1", "dssd1", "d2", "d1d2"):
        ml = [newest(r, f"def-a3remove-{dname}") for r in runs]
        ml = [m for m in ml if m]
        if ml:
            a3r[dname] = {k: ms([m.get(k) for m in ml]) for k in ("n_detected", "rate_evade_header", "rate_evade_strip",
                                                                  "rate_evade_both")}
    gb = [newest(r, "def-d1gbound") for r in runs]
    gb = [m for m in gb if m]
    d1g_bound = {k: ms([m.get(k) for m in gb]) for k in ("bound_add_only", "bound_a3", "n_detected")} if gb else None
    mono = [newest(r, "def-mono") for r in runs]
    prob = {}
    if runs:
        for d in sorted(runs[0].glob("adv-e32-problem-*")):
            if (d / "metrics.json").exists():
                prob[d.name] = json.load(open(d / "metrics.json"))
    return {"clean": clean, "d1_m_thr": [{"m": c.get("m"), "thr": c.get("thr")} if c else None for c in d1m],
            "attacks": att, "a3_remove": a3r, "d1g_bound": d1g_bound, "mono": [m for m in mono if m], "problem_space": prob,
            "d2_runs": [str(r) for r in d2runs]}


def load(runs, attack):
    """Prefer the rerun dir adv-v2-<attack> (token-budget attacks), fall back to the old adv-<attack>."""
    out = []
    for r in runs:
        for sub in (f"adv-v2-{attack}", f"adv-{attack}"):
            m = r / sub / "metrics.json"
            if m.exists():
                out.append(json.load(open(m)))
                break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--prefix", default="xv-f-srand-jv3")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default=str(P.REPO / "docs/full/full/e31.json"))
    ap.add_argument("--transfer", default=None)
    ap.add_argument("--problem", default=None)
    ap.add_argument("--mit-prefix", default=None, help="run-name prefix of the mitigation (--aug-inject) seeds")
    ap.add_argument("--defences", action="store_true", help="E32: add the defence section (adv/defend.py outputs)")
    a = ap.parse_args()
    rd = Path(a.runs_dir)
    seeds = [int(s) for s in a.seeds.split(",")]

    def runs_of(prefix):
        out = []
        for s in seeds:
            ds = sorted(rd.glob(f"*-{prefix}-s{s}"))
            if ds:
                out.append(ds[-1])
        return out

    runs = runs_of(a.prefix)
    res = {"kind": "e31", "prefix": a.prefix, "seeds": seeds, "n_runs": len(runs), "attacks": {}}
    budgets = None
    for atk in ATTACKS:
        ms_list = load(runs, atk)
        if not ms_list:
            continue
        bs = sorted({int(k) for m in ms_list for k in m.get("asr_g1", {})})
        budgets = budgets or bs
        res["attacks"][atk] = {
            "n_seed": len(ms_list), "budget": ms_list[0].get("budget"),
            "asr_g1": {str(b): ms([m["asr_g1"].get(str(b)) for m in ms_list]) for b in bs},
            "asr_g2": {str(b): ms([m["asr_g2"].get(str(b)) for m in ms_list]) for b in bs},
            "median_edits_g1": ms([m.get("median_edits_g1") for m in ms_list]),
            "median_edits_g2": ms([m.get("median_edits_g2") for m in ms_list]),
            "median_tokens_g1": ms([m.get("median_tokens_g1") for m in ms_list]),
            "mean_tokens_added": ms([m.get("mean_tokens_added") for m in ms_list])}
        if any("random_asr_g2" in m for m in ms_list):  # A4: E23-style random dummy flows at the same budget
            res["attacks"][atk]["random_asr_g2"] = {str(b): ms([(m.get("random_asr_g2") or {}).get(str(b))
                                                                for m in ms_list]) for b in bs}
    # adaptive gain: A1 vs Ar at the max budget (G1)
    if "A1" in res["attacks"] and "Ar" in res["attacks"] and budgets:
        b = str(max(budgets))
        a1 = (res["attacks"]["A1"]["asr_g1"].get(b) or {}).get("mean")
        ar = (res["attacks"]["Ar"]["asr_g1"].get(b) or {}).get("mean")
        res["adaptive_gain_g1"] = {"budget": b, "A1": a1, "Ar": ar,
                                   "gain": round(a1 - ar, 4) if a1 is not None and ar is not None else None}
    if a.mit_prefix:
        mruns = runs_of(a.mit_prefix)
        res["mitigation"] = {"prefix": a.mit_prefix, "n_runs": len(mruns), "attacks": {}}
        for atk in ("A1", "A2", "A3"):
            ms_list = load(mruns, atk)
            if ms_list:
                bs = sorted({int(k) for m in ms_list for k in m.get("asr_g1", {})})
                res["mitigation"]["attacks"][atk] = {
                    "n_seed": len(ms_list), "budget": ms_list[0].get("budget"),
                    "asr_g1": {str(b): ms([m["asr_g1"].get(str(b)) for m in ms_list]) for b in bs},
                    "asr_g2": {str(b): ms([m["asr_g2"].get(str(b)) for m in ms_list]) for b in bs},
                    "median_tokens_g1": ms([m.get("median_tokens_g1") for m in ms_list]),
                    "mean_tokens_added": ms([m.get("mean_tokens_added") for m in ms_list])}
        # clean test metrics (xeval test pass; downstream model chosen on val as in T03) of both run groups
        res["clean"] = {"undefended": clean(runs), "mitigation": clean(mruns)}
    # black-box transfer: every runs' adv-v2-<A1|A3>/transfer.json (source seed -> the other seeds)
    tr = {}
    for atk in ("A1", "A3"):
        rows = []
        for r in runs:
            f = r / f"adv-v2-{atk}" / "transfer.json"
            if f.exists():
                d = json.load(open(f))
                wb = json.load(open(r / f"adv-v2-{atk}" / "metrics.json"))["asr_g1"]
                for tgt, v in d["targets"].items():
                    rows.append({"source": r.name, "target": tgt, "n": d["n"],
                                 "transfer_asr_g1": v["transfer_asr_g1"], "whitebox_asr_g1": wb.get(str(max(map(int, wb))))})
        if rows:
            tr[atk] = {"pairs": rows, "transfer_asr_g1": ms([x["transfer_asr_g1"] for x in rows]),
                       "whitebox_asr_g1": ms([x["whitebox_asr_g1"] for x in {x["source"]: x for x in rows}.values()])}
    if tr:
        res["transfer"] = tr
    elif a.transfer and Path(a.transfer).exists():
        res["transfer"] = json.load(open(a.transfer))
    if a.defences:
        res["defences"] = defences(rd, runs, runs_of(a.mit_prefix) if a.mit_prefix else [], seeds)
    if a.problem and Path(a.problem).exists():
        res["problem_space"] = json.load(open(a.problem))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for atk, d in res["attacks"].items():
        b = str(d["budget"])
        print(atk, "ASR_g1@%s" % b, (d["asr_g1"].get(b) or {}).get("mean"),
              "ASR_g2@%s" % b, (d["asr_g2"].get(b) or {}).get("mean"))
    if "adaptive_gain_g1" in res:
        print("adaptive gain G1:", res["adaptive_gain_g1"])


if __name__ == "__main__":
    main()
