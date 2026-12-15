"""E30 aggregation: per-window metrics of every strategy run -> AUT (TESSERACT area under time) per metric and
strategy, with seed mean/SD. Writes docs/full/full/e30.json.

    python -I src/full/drift/agg.py --windows docs/full/e30_windows.json --runs-dir $W/runs \
        --out docs/full/full/e30.json [--log $W/queue/e30.txt.log]

Strategy runs (by run name, from runs-dir or the queue log): e30-t3-<cut>-s<k> (full retrain, also T0 at the
first cut), e30-t2-<cut>-s<k> (incremental), e30-t1-<cut>-s<k> (head-only reembed). T0 = the first-cut T3 run
evaluated on all later windows. Each run has an e30win dir (evalwin.py). Per strategy and seed the per-window
series is: T0 = first-cut run at every window; T3/T2/T1 = the run whose cut starts that window (the nearest test
window of that cut). T1 and T2 at the first cut are the first-cut T3 run (a head-only refit or a fine-tune at
the first cut is that model). AUT over the test windows in time order: AUT = mean of the trapezoids / (n-1).
Metrics: D-ss recall@FPR1 and AUROC, F-ss, F-ps, F-pp fam3 macro-F1, R mean MRR.
CI (--boot B): paired group bootstrap. Per test window the nd_groups of the window binaries are drawn with
replacement (the same draws for every strategy and seed); every per-window metric is computed again from the raw
per-unit outputs of evalwin (preds.jsonl.gz) with the group weights; AUT per seed, mean over seeds; the 2.5/97.5
percentiles of the seed-mean AUT give the 95 % CI (test-sample uncertainty; the seed SD is reported apart).
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402

METRICS = [("D-ss recall@FPR1", lambda r: r["D-ss"]["recall_fpr1"]),
           ("D-ss AUROC", lambda r: r["D-ss"]["AUROC"]),
           ("F-ss", lambda r: r.get("F-ss")), ("F-ps", lambda r: r.get("F-ps")),
           ("F-pp", lambda r: r.get("F-pp")), ("R", lambda r: (r.get("R") or {}).get("mean"))]


def aut(series):
    """TESSERACT AUT: mean of the trapezoids over consecutive windows. series = list of values in time order."""
    v = [x for x in series if x is not None]
    if len(v) < 2:
        return v[0] if v else None
    return float(np.mean([(v[i] + v[i + 1]) / 2 for i in range(len(v) - 1)]))


def evalwin_dir(run: Path):
    ds = sorted([d for d in run.glob("e30win*") if (d / "metrics.json").exists()], key=lambda d: (len(d.name), d.name))
    return ds[-1] if ds else None


def latest_evalwin(run: Path):
    d = evalwin_dir(run)
    return json.load(open(d / "metrics.json")) if d else None


FAM3 = ("gafgyt", "mirai", "tsunami")


def fidx(x):
    return FAM3.index(x) if x in FAM3 else 3


class WinData:
    """Raw per-unit outputs of one evalwin dir for one window, as arrays with a group index per unit."""

    def __init__(self, rows, wid, t_fpr, gix):
        st = [r for r in rows if r["k"] == "s" and r["w"] == wid]
        sb = np.sort(np.array(next(r["ds"] for r in rows if r["k"] == "b")))
        ds = np.array([r["ds"] for r in st])
        self.s_g = np.array([gix[r["g"]] for r in st], dtype=int)
        self.rec = (ds >= t_fpr).astype(float)
        lo = np.searchsorted(sb, ds, "left")
        hi = np.searchsorted(sb, ds, "right")
        self.auc = (lo + 0.5 * (hi - lo)) / len(sb)  # per positive: share of negatives below (+ ties/2)
        fs = [r for r in st if r["fam"] in FAM3 and r["pf"] is not None]
        self.f_ss = (np.array([gix[r["g"]] for r in fs], dtype=int), np.array([fidx(r["fam"]) for r in fs]),
                     np.array([fidx(r["pf"]) for r in fs]))
        nt = [r for r in rows if r["k"] == "n" and r["w"] == wid]
        ng = np.array([gix[r["g"]] for r in nt], dtype=int)
        nf = np.array([fidx(r["fam"]) for r in nt])
        self.f_pp = (ng, nf, np.array([fidx(r["pp"]) for r in nt]))
        self.f_ps = (ng, nf, np.array([fidx(r["ps"]) for r in nt]))
        self.r = {}
        for d in ("s2p", "p2s"):
            rr = [r for r in rows if r["k"] == "r" and r["w"] == wid and r["d"] == d and r["rank"] > 0]
            self.r[d] = (np.array([gix[r["g"]] for r in rr], dtype=int), np.array([1.0 / r["rank"] for r in rr]))

    @staticmethod
    def wmean(Wt, g, v):
        if not len(g):
            return None
        w = Wt[:, g]
        den = w.sum(1)
        return np.where(den > 0, (w @ v) / np.maximum(den, 1e-12), np.nan)

    @staticmethod
    def wf1(Wt, t3):
        g, t, p = t3
        if not len(g):
            return None
        w = Wt[:, g]
        f1s, pres = [], []
        for c in range(3):
            tp = w @ ((t == c) & (p == c)).astype(float)
            fp = w @ ((t != c) & (p == c)).astype(float)
            fn = w @ ((t == c) & (p != c)).astype(float)
            den = 2 * tp + fp + fn
            f1s.append(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0))
            pres.append((w @ (t == c).astype(float)) > 0)
        f1s, pres = np.array(f1s), np.array(pres)
        return (f1s * pres).sum(0) / np.maximum(pres.sum(0), 1)

    def metrics(self, Wt):
        """Weighted metrics for every bootstrap row of Wt [B, n_groups] -> {metric: array[B]}."""
        out = {"D-ss recall@FPR1": self.wmean(Wt, self.s_g, self.rec), "D-ss AUROC": self.wmean(Wt, self.s_g, self.auc),
               "F-ss": self.wf1(Wt, self.f_ss), "F-ps": self.wf1(Wt, self.f_ps), "F-pp": self.wf1(Wt, self.f_pp)}
        a, b = self.wmean(Wt, *self.r["s2p"]), self.wmean(Wt, *self.r["p2s"])
        out["R"] = None if a is None or b is None else 0.5 * (a + b)
        return out


def find_runs(runs_dir: Path):
    """name e30-t<n>-<cut>-s<k> -> run dir (newest)."""
    out = {}
    for d in sorted(runs_dir.glob("*-xv-e30-t*")):
        m = re.search(r"xv-(e30-t[0-3]-\d{4}-\d\d-\d\d-s\d)$", d.name)
        if m:
            out[m.group(1)] = d
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", default=str(P.REPO / "docs/full/full/e30.json"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--boot", type=int, default=1000, help="group-bootstrap draws for the AUT CI (0: none)")
    ap.add_argument("--boot-seed", type=int, default=0)
    a = ap.parse_args()
    W = json.load(open(a.windows))
    wins = W["windows"]
    cuts = [c["cut"] for c in W["cuts"]]
    seeds = [int(s) for s in a.seeds.split(",")]
    runs = find_runs(Path(a.runs_dir))
    # window id of each cut's nearest test window: cut c starts window whose start_date == c
    cut_win = {}
    for c in cuts:
        for w in wins:
            if w["start_date"] == c:
                cut_win[c] = w["id"]
    test_wins = [cut_win[c] for c in cuts]  # time order

    def ev(name):
        return latest_evalwin(runs[name]) if name in runs else None

    strat_series = {}  # strategy -> seed -> {wid: {metric: val}}
    strat_dirs = {}  # strategy -> seed -> {wid: evalwin dir}
    missing = []
    for strat in ("T0", "T1", "T2", "T3"):
        strat_series[strat] = {}
        strat_dirs[strat] = {}
        for s in seeds:
            series, dirs = {}, {}
            if strat == "T0":
                nm0 = f"e30-t3-{cuts[0]}-s{s}"
                m = ev(nm0)
                if m is None:
                    missing.append(f"T0 s{s}")
                    continue
                for wid in test_wins:
                    if wid in m:
                        series[wid] = m[wid]
                        dirs[wid] = evalwin_dir(runs[nm0])
            else:
                tn = {"T1": "t1", "T2": "t2", "T3": "t3"}[strat]
                for c in cuts:
                    wid = cut_win[c]
                    nm = f"e30-t3-{c}-s{s}" if strat in ("T1", "T2") and c == cuts[0] else f"e30-{tn}-{c}-s{s}"
                    m = ev(nm)
                    if m is None:
                        missing.append(f"{strat} {c} s{s}")
                        continue
                    if wid in m:
                        series[wid] = m[wid]
                        dirs[wid] = evalwin_dir(runs[nm])
            strat_series[strat][s] = series
            strat_dirs[strat][s] = dirs

    # AUT per strategy, metric, seed; then mean/SD over seeds
    res = {"kind": "e30", "windows": [w["id"] for w in wins], "test_windows": test_wins,
           "window_dates": {w["id"]: [w["start_date"], w["end_date"], w["n"]] for w in wins},
           "cuts": cuts, "seeds": seeds, "missing": missing, "aut": {}, "per_window": {}}
    for mname, getter in METRICS:
        res["aut"][mname] = {}
        res["per_window"][mname] = {}
        for strat in ("T0", "T1", "T2", "T3"):
            auts, perw = [], defaultdict(list)
            for s in seeds:
                series = strat_series[strat].get(s, {})
                vals = [getter(series[wid]) if wid in series else None for wid in test_wins]
                for wid, v in zip(test_wins, vals):
                    if v is not None:
                        perw[wid].append(v)
                au = aut(vals)
                if au is not None:
                    auts.append(au)
            res["aut"][mname][strat] = {"mean": round(float(np.mean(auts)), 4) if auts else None,
                                        "sd": round(float(np.std(auts, ddof=1)), 4) if len(auts) > 1 else 0.0,
                                        "n_seed": len(auts)}
            res["per_window"][mname][strat] = {wid: [round(float(np.mean(v)), 4),
                                               round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0, len(v)]
                                               for wid, v in perw.items()}
    # GPU time per strategy: train_s + embed_s of done.json (T0 = the first-cut T3 runs, also part of T3)
    gh = defaultdict(float)
    for name, d in runs.items():
        if (d / "done.json").exists():
            j = json.load(open(d / "done.json"))
            sec = (j.get("train_s") or 0) + (j.get("embed_s") or 0)
            st = name.split("-")[1].upper()
            gh[st] += sec
            if st == "T3" and f"-{cuts[0]}-" in name:
                gh["T0"] += sec
    res["gpu_h"] = {k: round(v / 3600, 1) for k, v in sorted(gh.items())}
    res["gpu_h"]["total_new_T1_T2_T3"] = round(sum(gh[k] for k in ("T1", "T2", "T3")) / 3600, 1)
    if a.boot:
        res["aut_ci"], res["boot_check"] = boot_ci(strat_dirs, test_wins, seeds, a.boot, a.boot_seed)
        res["boot"] = {"B": a.boot, "seed": a.boot_seed, "unit": "nd_group within each test window, paired"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("missing:", missing)
    for mname, _ in METRICS:
        print(mname, {st: res["aut"][mname][st]["mean"] for st in ("T0", "T1", "T2", "T3")})


def boot_ci(strat_dirs, test_wins, seeds, B, seed):
    """95 % CI of the seed-mean AUT per metric and strategy (paired group bootstrap, see the doc string)."""
    cache = {}

    def rows_of(d):
        if d not in cache:
            cfg = json.load(open(d / "config.json"))
            with gzip.open(d / "preds.jsonl.gz", "rt") as fh:
                cache[d] = (cfg["fpr1_threshold"], [json.loads(x) for x in fh])
        return cache[d]

    # group universe and draws per window (union over every dir used in that window)
    gix, Wt = {}, {}
    rng = np.random.default_rng(seed)
    for wid in test_wins:
        gs = set()
        for st in strat_dirs.values():
            for dirs in st.values():
                if wid in dirs:
                    gs |= {r["g"] for r in rows_of(dirs[wid])[1] if r.get("w") == wid}
        gs = sorted(gs)
        gix[wid] = {g: i for i, g in enumerate(gs)}
        n = len(gs)
        Wt[wid] = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(float)
    out, check = {}, []
    names = [m for m, _ in METRICS]
    for strat, by_seed in strat_dirs.items():
        per_seed = {m: [] for m in names}
        for s in seeds:
            dirs = by_seed.get(s, {})
            series = {m: [] for m in names}
            for wid in test_wins:
                if wid not in dirs:
                    for m in names:
                        series[m].append(None)
                    continue
                t_fpr, rows = rows_of(dirs[wid])
                wd = WinData(rows, wid, t_fpr, gix[wid])
                vals = wd.metrics(Wt[wid])
                ones = wd.metrics(np.ones((1, len(gix[wid]))))  # unweighted = the stored metric
                stored = json.load(open(dirs[wid] / "metrics.json"))[wid]
                for m, g in METRICS:
                    series[m].append(vals[m])
                    if ones[m] is not None and g(stored) is not None:
                        check.append(abs(float(ones[m][0]) - float(g(stored))))
            for m in names:
                cols = series[m]
                if sum(c is not None for c in cols) < 2:
                    continue
                arr = [c for c in cols if c is not None]
                per_seed[m].append(np.mean([(arr[i] + arr[i + 1]) / 2 for i in range(len(arr) - 1)], axis=0))
        out_s = {}
        for m in names:
            if per_seed[m]:
                mean_b = np.nanmean(np.stack(per_seed[m]), axis=0)
                lo, hi = np.nanpercentile(mean_b, [2.5, 97.5])
                out_s[m] = [round(float(lo), 4), round(float(hi), 4)]
        for m, v in out_s.items():
            out.setdefault(m, {})[strat] = v
    chk = {"n": len(check), "max_abs_diff_unweighted_vs_stored": round(float(max(check)), 8) if check else None}
    return out, chk


if __name__ == "__main__":
    main()
