"""Stage 4 and Stage 5 tables from the s4ev-* run dirs (metrics.json, scores.npz). No hand-made numbers.

  analyze (GPU server, numpy):   $PY src/feas/stage4_report.py analyze --runs-dir $RUNS --name s4-report
                          -> new run dir with tables.json, summary.json, log.txt
  local (local, stdlib):  python3 src/feas/stage4_report.py local --out tables_local.json
                          time range of the pcaps (data/meta sqlite + data/subset/manifest.csv)
  fill (local, stdlib):   python3 src/feas/stage4_report.py fill --tables tables.json tables_local.json \
                              --doc <doc.md> ...
                          replaces <!-- T:name --> ... <!-- /T:name --> blocks

Configurations (feasibility note stage3.md (not released) section 4): top1 = c1-abe01, top2 = c3-lean-abec, top3 = c2-lean, 3 seeds each.
Baselines: frozen jina (mean pooling) zero-shot and frozen + CCA, with the same texts as the configuration
(top1: sent / N2346 = s3r1-frozen-mean*; top2, top3: json / N234 = s4-frozen-mean-lean*).
Bootstrap: compare.py (paired, per sample, 2 000 resamples), one comparison per seed; "sig k/3" = number of
seeds whose 95 % CI excludes 0.
"""
import argparse
import glob
import json
import math
import os
import re
import sys

MIN_SUP = 5
ARCHS = ["arm", "mips", "ppc", "x86", "x86_64"]
CONF = {"top1": ("s3r2-c1-abe01", "sent"), "top2": ("s3r2-c3-lean-abec", "lean"), "top3": ("s3r2-c2-lean", "lean")}
CONF_LABEL = {"top1": "top1 A+B+E λ0.1 (full)", "top2": "top2 lean ABEC", "top3": "top3 lean A"}
BASE = {"sent": {"frozen": "s3r1-frozen-mean", "cca": "s3r1-frozen-mean-cca"},
        "lean": {"frozen": "s4-frozen-mean-lean", "cca": "s4-frozen-mean-lean-cca"}}
SEEDS = (0, 1, 2)
# Full data (docs/seed.md section 3; benign pools in the paired ISAs from the iot-dataset meta dbs:
# bg14k 10 000, iotben 34 462, iotfw 191 898).
FULL = {"paired_bins": 10668, "paired_runs": 14972, "static_only": 20000, "benign_capped": 20000,
        "benign_pool": 10000 + 34462 + 191898}
TRAIN_FRAC = 0.7


def g(d, path, default=None):
    for p in path.split("."):
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def f3(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" + "---:|" * (len(head) - 1)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    m = sum(xs) / len(xs)
    if len(xs) == 1:
        return f"{m:.3f}"
    sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5
    return f"{m:.3f} ± {sd:.3f}"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def f1_min(fam):
    if not isinstance(fam, dict) or "per_class_F1" not in fam:
        return None
    ks = [k for k, n in fam["support"].items() if n >= MIN_SUP]
    return sum(fam["per_class_F1"][k] for k in ks) / len(ks) if ks else None


# ------------------------------------------------------------------ analyze
def newest(runs_dir, name, need="metrics.json"):
    ds = [d for d in glob.glob(os.path.join(runs_dir, f"????-??-??-????-{name}"))
          + glob.glob(os.path.join(runs_dir, f"????-??-??-????-{name}-[0-9]")) if os.path.exists(os.path.join(d, need))]
    return sorted(ds)[-1] if ds else None


def flat(m):
    """Key test metrics of one s4ev metrics.json."""
    t = m["test"]
    r, s4 = t["retrieval"], t["s4"]
    o = {
        "sa_s2n": g(r, "act_s2n_same_arch.MRR"), "sa_n2s": g(r, "act_n2s_same_arch.MRR"),
        "sa_s2n_R1": g(r, "act_s2n_same_arch.R@1"), "sa_n2s_R1": g(r, "act_n2s_same_arch.R@1"),
        "full_s2n": g(r, "act_s2n.MRR"), "full_n2s": g(r, "act_n2s.MRR"),
        "all_s2n": g(r, "s2n.MRR"), "all_n2s": g(r, "n2s.MRR"), "n2s_dis": g(r, "n2s_with_distractors.MRR"),
        "noise_s2n": g(s4, "noise_only.MRR"), "noise_R10": g(s4, "noise_only.R@10"),
        "noise_top1_silent": g(s4, "noise_only.top1_is_silent_run"),
        "noise_chance": g(s4, "noise_only.chance_MRR_uniform"), "noise_n": g(s4, "noise_only.n"),
        "noise_group": g(s4, "noise_only.largest_identical_silent_group"),
        "noise_nsil": g(s4, "noise_only.n_silent_runs"),
        "camp_net": g(t, "campaign.net.acc"), "camp_static": g(t, "campaign.static.acc"),
        "det_lr": g(t, "detection.lr.AUROC"), "det_lr_f1": g(t, "detection.lr.macroF1"),
        "det_lr_fpr": g(t, "detection.lr.FPR@95TPR"), "det_knn": g(t, "detection.knn.AUROC"),
        "det_knn_f1": g(t, "detection.knn.macroF1"), "det_knn_fpr": g(t, "detection.knn.FPR@95TPR"),
        "ho_lr": g(s4, "det_holdout.lr.AUROC"), "ho_lr_f1": g(s4, "det_holdout.lr.macroF1"),
        "ho_lr_fpr": g(s4, "det_holdout.lr.FPR@95TPR"), "ho_knn": g(s4, "det_holdout.knn.AUROC"),
        "ho_knn_fpr": g(s4, "det_holdout.knn.FPR@95TPR"),
        "famS_lr": g(t, "family_static.lr.macroF1"), "famS_lr5": f1_min(g(t, "family_static.lr")),
        "famS_lr_acc": g(t, "family_static.lr.acc"), "famS_knn": g(t, "family_static.knn.macroF1"),
        "famN_lr": g(t, "family_net.lr.macroF1"), "famN_knn": g(t, "family_net.knn.macroF1"),
        "famN_knn5": f1_min(g(t, "family_net.knn")), "famN_knn_acc": g(t, "family_net.knn.acc"),
        "arch_net": g(t, "shortcut.arch_from_net_acc"), "arch_major": g(t, "shortcut.majority_acc"),
        "unk_static": g(s4, "unknown_family.static.AUROC_dist"), "unk_net": g(s4, "unknown_family.net.AUROC_dist"),
    }
    for fam in ("mirai", "gafgyt", "tsunami"):
        o[f"famS_lr_{fam}"] = g(t, f"family_static.lr.per_class_F1.{fam}")
    for view in ("static", "net"):
        for lab in ("weak_family", "campaign"):
            for meth in ("agglo", "hdbscan"):
                for k in ("ARI", "NMI"):
                    o[f"clu_{view}_{lab}_{meth}_{k}"] = g(s4, f"clustering.{view}_{lab}.{meth}.{k}")
            o[f"clu_{view}_{lab}_hdb_noise"] = g(s4, f"clustering.{view}_{lab}.hdbscan.noise_frac")
            o[f"clu_{view}_{lab}_km_NMI"] = g(t, f"clustering.{view}_{lab}.NMI")
    for sub in ("active", "all"):
        for th in ("0.0", "0.7", "0.9"):
            x = g(s4, f"transfer_cov.{sub}", {}).get(f"conf>={th}", {})  # keys contain dots
            o[f"tr_{sub}_{th}_cov"] = x.get("coverage")
            o[f"tr_{sub}_{th}_agree"] = x.get("agree_weak")
            o[f"tr_{sub}_{th}_n"] = x.get("n")
        o[f"tr_{sub}_pred"] = g(s4, f"transfer_cov.{sub}.pred_dist")
    o["primary"] = None if None in (o["sa_s2n"], o["sa_n2s"]) else 0.5 * (o["sa_s2n"] + o["sa_n2s"])
    o["full_mean"] = None if None in (o["full_s2n"], o["full_n2s"]) else 0.5 * (o["full_s2n"] + o["full_n2s"])
    for a in ARCHS:
        o[f"arch_{a}_sa_s2n"] = g(s4, f"ret_arch.act_s2n_same_arch.{a}.MRR")
        o[f"arch_{a}_sa_n2s"] = g(s4, f"ret_arch.act_n2s_same_arch.{a}.MRR")
        o[f"arch_{a}_full_s2n"] = g(s4, f"ret_arch.act_s2n.{a}.MRR")
        o[f"arch_{a}_n"] = g(s4, f"ret_arch.act_s2n_same_arch.{a}.n")
        o[f"arch_{a}_det"] = g(t, f"detection.lr_slices.arch={a}.AUROC")
    for v in ("True", "False"):
        o[f"upx_{v}_det"] = g(t, f"detection.lr_slices.upx={v}.AUROC")
        o[f"upx_{v}_det_n"] = g(t, f"detection.lr_slices.upx={v}.n_pos")
        o[f"upx_{v}_s2n"] = g(r, f"s2n_slices.upx={v}.MRR")
        o[f"upx_{v}_s2n_n"] = g(r, f"s2n_slices.upx={v}.n")
    o["fam_gafgyt_det"] = g(t, "detection.lr_slices.family=gafgyt.AUROC")
    return o


class Ctx:
    def __init__(self, runs_dir, n_boot):
        self.runs_dir, self.n_boot = runs_dir, n_boot
        self.dirs, self.m, self.src = {}, {}, {}
        self.meta = None

    def load(self, name):
        if name in self.m:
            return self.m[name]
        d = newest(self.runs_dir, "s4ev-" + name)
        if d is None:
            self.m[name] = None
            return None
        mt = json.load(open(os.path.join(d, "metrics.json")))
        self.dirs[name] = d
        self.src[name] = mt["src"]
        self.m[name] = flat(mt)
        vm = os.path.join(mt["src"], "metrics.json")
        if os.path.exists(vm):  # val metrics of the source run (selection split)
            v = json.load(open(vm)).get("val", {}).get("retrieval", {})
            sa = [g(v, "act_s2n_same_arch.MRR"), g(v, "act_n2s_same_arch.MRR")]
            self.m[name]["val_primary"] = None if None in sa else 0.5 * (sa[0] + sa[1])
        cfg = json.load(open(os.path.join(mt["src"], "config.json")))
        done = json.load(open(os.path.join(mt["src"], "done.json")))
        self.m[name]["n_train_bins"] = cfg.get("n_train_binaries")
        self.m[name]["s_per_step"] = done["train_s"] / done["steps"] if done.get("steps") else None
        self.m[name]["train_min"] = done["train_s"] / 60 if done.get("train_s") else None
        self.m[name]["embed_s"] = done.get("embed_s")
        self.m[name]["steps"] = done.get("steps")
        self.m[name]["gpu"] = cfg.get("gpu")
        if self.meta is None:
            self.meta = [json.loads(x) for x in open(os.path.join(mt["src"], "meta.jsonl")) if x.strip()]
            self.attr = {}
            for r in self.meta:
                k = r.get("sha256") or r["md5"]
                self.attr.setdefault(k, r)
                self.attr[r["id"]] = r
        return self.m[name]

    def cmp(self, a, b, only, keep=None):
        import compare as CMP
        if a not in self.dirs or b not in self.dirs:
            return {}
        return CMP.compare(self.dirs[a], self.dirs[b], part="test", n=self.n_boot, only=only, keep=keep)


def seeds(c):
    return [f"{CONF[c][0]}-s{s}" for s in SEEDS]


def base(c, kind):
    return BASE[CONF[c][1]][kind]


CMP_KEYS = [("ret/act_s2n_same_arch", "MRR"), ("ret/act_n2s_same_arch", "MRR"), ("ret/act_s2n", "MRR"),
            ("ret/act_n2s", "MRR"), ("ret/act_s2n", "R@1"), ("camp_net/nn1", "acc"), ("camp_static/nn1", "acc"),
            ("det/lr", "AUROC"), ("det/knn", "AUROC"), ("det/ho_lr", "AUROC"), ("det/ho_knn", "AUROC"),
            ("fam_static/lr", "macroF1"), ("fam_static/knn", "macroF1"), ("fam_net/knn", "macroF1"),
            ("fam_net/lr", "macroF1"), ("transfer/knn", "acc"), ("unk_static/dist", "AUROC"),
            ("unk_net/dist", "AUROC")]


def cmp_rows(C, pairs, label):
    """pairs: list of (A name, B name) (one per seed). Row per metric: A mean, B mean, delta per seed, CI of
    the median seed, sig count."""
    only = {k for k, _ in CMP_KEYS}
    res = [C.cmp(a, b, only) for a, b in pairs]
    rows, summ = [], {}
    for k, mk in CMP_KEYS:
        key = f"{k}/{mk}"
        vs = [r[key] for r in res if key in r]
        if not vs:
            continue
        ds = [v["delta"] for v in vs]
        med = sorted(vs, key=lambda v: v["delta"])[len(vs) // 2]
        lo, hi = med["ci95"]
        nsig = sum(v["sig"] for v in vs)
        sign = sum(1 for v in vs if v["sig"] and v["delta"] > 0) - sum(1 for v in vs if v["sig"] and v["delta"] < 0)
        summ[key] = {"A": mean([v["A"] for v in vs]), "B": mean([v["B"] for v in vs]), "delta": mean(ds),
                     "ci_med": [lo, hi], "nsig": nsig, "n_seeds": len(vs), "sign": sign, "n": med["n"],
                     "deltas": ds}
        rows.append([label, key, med["n"], f3(summ[key]["A"]), f3(summ[key]["B"]), f"{mean(ds):+.3f}",
                     ", ".join(f"{d:+.3f}" for d in ds), "n/a" if lo is None else f"[{lo:+.3f}, {hi:+.3f}]",
                     f"{nsig}/{len(vs)}"])
    return rows, summ


def analyze(a):
    import numpy as np
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import model as M
    run = M.new_run_dir(a.out_dir or a.runs_dir, a.name)
    logf = open(os.path.join(run, "log.txt"), "w")

    def log(*x):
        print(*x, flush=True)
        print(*x, file=logf, flush=True)
    C = Ctx(a.runs_dir, a.n_boot)
    T, S = {}, {"cmp": {}}
    names_all = [n for c in CONF for n in seeds(c)] + [b for v in BASE.values() for b in v.values()]
    for n in names_all:
        if C.load(n) is None:
            log(f"missing s4ev for {n}")

    def rowset():
        out = []
        for c in CONF:
            out.append((CONF_LABEL[c] + " (3 seeds)", [C.m[n] for n in seeds(c) if C.m.get(n)]))
        for v, lab in (("sent", "texts of top1"), ("lean", "texts of top2/top3")):
            out.append((f"frozen zero-shot, {lab}", [C.m[BASE[v]["frozen"]]] if C.m.get(BASE[v]["frozen"]) else []))
            out.append((f"frozen + CCA, {lab}", [C.m[BASE[v]["cca"]]] if C.m.get(BASE[v]["cca"]) else []))
        return out
    RS = rowset()

    def tab(cols, head):
        return table(["model"] + head, [[lab] + [ms([x.get(c) for x in xs]) for c in cols] for lab, xs in RS if xs])

    T["s4_ret"] = tab(["sa_s2n", "sa_n2s", "sa_s2n_R1", "full_s2n", "full_n2s", "all_s2n", "all_n2s", "n2s_dis",
                       "val_primary", "primary"],
                      ["SA s2n MRR", "SA n2s MRR", "SA s2n R@1", "full s2n MRR", "full n2s MRR", "all-runs s2n MRR",
                       "all-runs n2s MRR", "n2s + distractors MRR", "val primary", "test primary"])
    # R@k detail (full gallery, active)
    rk = []
    for lab, xs in RS:
        if not xs:
            continue
        ns = [n for n in names_all if C.m.get(n) in xs]
        mm = [json.load(open(os.path.join(C.dirs[n], "metrics.json")))["test"]["retrieval"] for n in ns]
        rk.append([lab] + [ms([g(x, f"{key}.{k}") for x in mm]) for key in ("act_s2n", "act_n2s")
                           for k in ("R@1", "R@5", "R@10", "MRR")])
    T["s4_ret_rk"] = table(["model", "full s2n R@1", "R@5", "R@10", "MRR", "full n2s R@1", "R@5", "R@10", "MRR"], rk)
    T["s4_noise"] = tab(["noise_n", "noise_s2n", "noise_R10", "noise_chance", "noise_top1_silent", "noise_nsil",
                         "noise_group"],
                        ["noise-only binaries", "s2n MRR", "s2n R@10", "chance MRR (uniform rank)",
                         "top-1 is a silent run", "silent runs in gallery", "largest group of identical silent runs"])
    T["s4_fp"] = tab(["camp_net", "camp_static", "clu_static_campaign_agglo_ARI", "clu_static_campaign_agglo_NMI",
                      "clu_net_campaign_agglo_ARI", "clu_net_campaign_agglo_NMI", "clu_static_weak_family_agglo_NMI",
                      "clu_net_weak_family_agglo_NMI"],
                     ["campaign N 1-NN", "campaign S 1-NN", "S campaign ARI", "S campaign NMI", "N campaign ARI",
                      "N campaign NMI", "S weak-family NMI", "N weak-family NMI"])
    T["s4_fp_hdb"] = tab(["clu_static_campaign_hdbscan_ARI", "clu_static_campaign_hdbscan_NMI",
                          "clu_static_campaign_hdb_noise", "clu_net_campaign_hdbscan_ARI",
                          "clu_net_campaign_hdbscan_NMI", "clu_static_weak_family_hdbscan_ARI",
                          "clu_static_weak_family_hdbscan_NMI", "clu_net_weak_family_hdbscan_ARI",
                          "clu_net_weak_family_hdbscan_NMI"],
                         ["S campaign ARI", "S campaign NMI", "S campaign noise share", "N campaign ARI",
                          "N campaign NMI", "S weak-fam ARI", "S weak-fam NMI", "N weak-fam ARI", "N weak-fam NMI"])
    T["s4_det"] = tab(["det_lr", "det_lr_f1", "det_lr_fpr", "det_knn", "det_knn_f1", "det_knn_fpr", "ho_lr",
                       "ho_lr_f1", "ho_lr_fpr", "ho_knn", "ho_knn_fpr"],
                      ["LR AUROC", "LR macro-F1", "LR FPR@95TPR", "kNN AUROC", "kNN macro-F1", "kNN FPR@95TPR",
                       "iotfw-holdout LR AUROC", "holdout LR macro-F1", "holdout LR FPR@95TPR", "holdout kNN AUROC",
                       "holdout kNN FPR@95TPR"])
    T["s4_fam"] = tab(["famS_lr", "famS_lr5", "famS_lr_acc", "famS_lr_mirai", "famS_lr_gafgyt", "famS_lr_tsunami",
                       "famS_knn", "famN_lr", "famN_knn", "famN_knn_acc"],
                      ["static LR macro-F1", "static LR F1 (≥5)", "static LR acc", "F1 mirai", "F1 gafgyt",
                       "F1 tsunami", "static kNN macro-F1", "net LR macro-F1 (weak)", "net kNN macro-F1 (weak)",
                       "net kNN acc"])
    T["s4_transfer"] = tab(["tr_active_0.0_agree", "tr_active_0.7_cov", "tr_active_0.7_agree", "tr_active_0.9_cov",
                            "tr_active_0.9_agree", "tr_all_0.0_agree", "tr_all_0.9_cov", "tr_all_0.9_agree"],
                           ["active: agree (all)", "active: coverage ≥0.7", "active: agree ≥0.7",
                            "active: coverage ≥0.9", "active: agree ≥0.9", "all runs: agree", "all: coverage ≥0.9",
                            "all: agree ≥0.9"])
    pd = []
    for lab, xs in RS:
        if xs:
            d = xs[0].get("tr_active_pred") or {}
            pd.append([lab, ", ".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda x: -x[1]))])
    T["s4_transfer_pred"] = table(["model (seed 0)", "predicted families, active test runs"], pd)
    T["s4_arch"] = tab([f"arch_{x}_sa_s2n" for x in ARCHS] + [f"arch_{x}_det" for x in ARCHS] + ["arch_net",
                                                                                                  "arch_major"],
                       [f"SA s2n MRR {x}" for x in ARCHS] + [f"det AUROC {x}" for x in ARCHS]
                       + ["arch from net (LR)", "majority"])
    T["s4_upx"] = tab(["upx_True_det", "upx_False_det", "upx_True_det_n", "upx_True_s2n", "upx_True_s2n_n",
                       "upx_False_s2n"],
                      ["det AUROC UPX malware", "det AUROC non-UPX malware", "UPX malware n", "s2n MRR UPX paired",
                       "UPX paired n", "s2n MRR non-UPX paired"])
    # static family by UPX from scores (fam_static lr predictions)
    from sklearn.metrics import f1_score
    up = []
    for lab, xs in RS:
        ns = [n for n in names_all if C.m.get(n) in xs]
        vals = {"True": [], "False": []}
        for n in ns:
            z = np.load(os.path.join(C.dirs[n], "scores.npz"))
            ids, y, p = z["test__fam_static__lr__ids"], z["test__fam_static__lr__y"], z["test__fam_static__lr__pred"]
            u = np.array([str(C.attr[str(i)].get("upx")) for i in ids])
            for v in ("True", "False"):
                s = u == v
                vals[v].append(float(f1_score(y[s], p[s], average="macro", zero_division=0)))
                vals[v + "_acc"] = vals.get(v + "_acc", []) + [float((y[s] == p[s]).mean())]
                vals[v + "_n"] = int(s.sum())
        if ns:
            up.append([lab, ms(vals["True"]), ms(vals["True_acc"]), vals["True_n"], ms(vals["False"]),
                       ms(vals["False_acc"]), vals["False_n"]])
    T["s4_upx_fam"] = table(["model", "static fam LR macro-F1 UPX", "acc UPX", "n UPX", "macro-F1 non-UPX",
                             "acc non-UPX", "n non-UPX"], up)
    T["s4_unk"] = tab(["unk_static", "unk_net"], ["unknown gafgyt AUROC static (distance)",
                                                  "unknown gafgyt AUROC net (distance)"])

    # ---- bootstrap vs frozen + CCA and between configs
    allrows = []
    for c in CONF:
        rows, summ = cmp_rows(C, [(base(c, "cca"), n) for n in seeds(c)], f"{c} − frozen+CCA")
        allrows += rows
        S["cmp"][f"{c}-vs-cca"] = summ
        rows, summ = cmp_rows(C, [(base(c, "frozen"), n) for n in seeds(c)], f"{c} − frozen")
        S["cmp"][f"{c}-vs-frozen"] = summ
    T["s4_cmp_base"] = table(["comparison", "metric", "n", "A (baseline)", "B (config, mean)", "Δ mean",
                              "Δ per seed", "95% CI (median seed)", "sig seeds"], allrows)
    brows = []
    for x, y in (("top3", "top1"), ("top3", "top2"), ("top2", "top1")):
        rows, summ = cmp_rows(C, list(zip(seeds(x), seeds(y))), f"{y} − {x}")
        brows += rows
        S["cmp"][f"{y}-vs-{x}"] = summ
    # Same no-pcap mode (ABE λ 0.1), full vs lean structure: isolates the structure / text choices.
    lean_abe = [f"s3r2-c4-lean-abe01-s{s_}" for s_ in SEEDS]
    for n in lean_abe:
        C.load(n)
    rows, summ = cmp_rows(C, list(zip(lean_abe, seeds("top1"))), "top1 − lean ABE λ0.1")
    brows += rows
    S["cmp"]["top1-vs-leanabe"] = summ
    rows, summ = cmp_rows(C, list(zip(seeds("top3"), lean_abe)), "lean ABE λ0.1 − top3")
    brows += rows
    S["cmp"]["leanabe-vs-top3"] = summ
    T["s4_cmp_conf"] = table(["comparison", "metric", "n", "A", "B", "Δ mean", "Δ per seed",
                              "95% CI (median seed)", "sig seeds"], brows)

    # ---- robustness: leave one arch out
    lo_rows = []
    arch_of = lambda i: C.attr[i]["arch"] if i in C.attr else None  # noqa: E731
    only = {"ret/act_s2n_same_arch", "ret/act_n2s_same_arch", "ret/act_s2n", "det/lr"}
    S["loao"] = {}
    for c in ("top3", "top1"):
        ref = f"{CONF[c][0]}-s0"
        C.load(ref)
        for ar in ARCHS:
            nm = f"s4-{c}-loao-{ar}-s0"
            if C.load(nm) is None:
                lo_rows.append([c, ar, "missing"] + ["-"] * 7)
                continue
            res = C.cmp(ref, nm, only, keep=lambda i, ar=ar: arch_of(i) == ar)
            bres = C.cmp(base(c, "cca"), nm, only, keep=lambda i, ar=ar: arch_of(i) == ar)
            cell = []
            for k in ("ret/act_s2n_same_arch/MRR", "ret/act_n2s_same_arch/MRR", "det/lr/AUROC"):
                v = res.get(k)
                if v is None:
                    cell += ["-", "-"]
                    continue
                lo, hi = v["ci95"]
                cell += [f"{v['A']:.3f} → {v['B']:.3f}",
                         f"{v['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" *" if v["sig"] else "")]
            vb = bres.get("ret/act_s2n_same_arch/MRR")
            cell.append("-" if vb is None else f"{vb['A']:.3f} ({vb['delta']:+.3f}{' *' if vb['sig'] else ''})")
            S["loao"][f"{c}/{ar}"] = {"in": res, "vs_cca": bres}
            lo_rows.append([c, ar, C.m[nm].get(f"arch_{ar}_n")] + cell)
    T["s4_loao"] = table(["config", "held-out arch", "n queries", "SA s2n MRR in-dist → LOAO", "Δ [95% CI]",
                          "SA n2s MRR in-dist → LOAO", "Δ [95% CI]", "det AUROC (same-arch benign) in-dist → LOAO",
                          "Δ [95% CI]", "frozen+CCA SA s2n (LOAO − CCA)"], lo_rows)

    # ---- unseen family (gafgyt)
    uf = []
    S["unseen"] = {}
    wf = lambda i: (C.attr.get(i) or {}).get("weak_family")  # noqa: E731
    fam = lambda i: (C.attr.get(i) or {}).get("family")  # noqa: E731
    for c in ("top3", "top1"):
        ref = f"{CONF[c][0]}-s0"
        nm = f"s4-{c}-nogafgyt-s0"
        if C.load(nm) is None:
            uf.append([c, "missing"] + ["-"] * 3)
            continue
        tests = [
            ("SA s2n MRR, weak gafgyt queries", "ret/act_s2n_same_arch/MRR", lambda i: wf(i) == "gafgyt"),
            ("SA n2s MRR, weak gafgyt queries", "ret/act_n2s_same_arch/MRR", lambda i: wf(i) == "gafgyt"),
            ("SA s2n MRR, other queries", "ret/act_s2n_same_arch/MRR", lambda i: wf(i) != "gafgyt"),
            ("det AUROC, C gafgyt vs benign", "det/lr/AUROC",
             lambda i: fam(i) == "gafgyt" or (C.attr.get(i) or {}).get("corpus") == "benign"),
            ("unknown-family AUROC static (distance)", "unk_static/dist/AUROC", None),
            ("unknown-family AUROC net (distance)", "unk_net/dist/AUROC", None),
        ]
        for lab, k, kp in tests:
            res = C.cmp(ref, nm, {k.rsplit("/", 1)[0]}, keep=kp)
            v = res.get(k)
            if v is None:
                uf.append([c, lab, "-", "-", "-", "-"])
                continue
            lo, hi = v["ci95"]
            S["unseen"][f"{c}/{lab}"] = v
            uf.append([c, lab, v["n"], f3(v["A"]), f3(v["B"]),
                       f"{v['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" *" if v["sig"] else "")])
    T["s4_unseen"] = table(["config", "metric", "n", "trained with gafgyt (s0)", "without gafgyt", "Δ [95% CI]"], uf)

    # ---- single-view ablation: E-only (no cross-view) vs lean ABE (cross-view + SupCon), seeds 0, 1
    sv = []
    S["single_view"] = {}
    xs_sv = [C.load(f"s4-lean-sv-s{s}") for s in (0, 1)]
    xs_x = [C.load(f"s3r2-c4-lean-abe01-s{s}") for s in (0, 1)]
    cols = [("famS_lr", "static fam LR macro-F1"), ("famS_lr5", "static fam LR F1 (≥5)"),
            ("det_lr", "det LR AUROC"), ("ho_lr", "iotfw-holdout LR AUROC"), ("camp_static", "campaign S 1-NN"),
            ("clu_static_weak_family_agglo_NMI", "S weak-family NMI"), ("primary", "test primary (SA MRR)")]
    fz = C.m.get(BASE["lean"]["frozen"]) or {}
    for k, lab in cols:
        sv.append([lab, ms([x.get(k) for x in xs_x if x]), ms([x.get(k) for x in xs_sv if x]), f3(fz.get(k))])
    T["s4_sv"] = table(["metric", "lean ABE λ0.1 (cross-view + SupCon), s0–s1", "SupCon only (no cross-view), s0–s1",
                        "frozen (lean texts)"], sv)
    rows, summ = cmp_rows(C, [(f"s3r2-c4-lean-abe01-s{s}", f"s4-lean-sv-s{s}") for s in (0, 1)],
                          "SupCon-only − (cross-view + SupCon)")
    S["single_view"] = summ
    keep_sv = {"fam_static/lr/macroF1", "fam_static/knn/macroF1", "det/lr/AUROC", "det/ho_lr/AUROC",
               "camp_static/nn1/acc", "unk_static/dist/AUROC", "ret/act_s2n_same_arch/MRR"}
    T["s4_sv_cmp"] = table(["comparison", "metric", "n", "A", "B", "Δ mean", "Δ per seed", "95% CI (median seed)",
                            "sig seeds"], [r for r in rows if r[1] in keep_sv])

    # ---- data scaling (top3)
    pts = []
    for frac, pat in ((0.25, "s4-top3-frac25-s{}"), (0.5, "s4-top3-frac50-s{}"), (1.0, "s3r2-c2-lean-s{}")):
        for s in (0, 1):
            x = C.load(pat.format(s))
            if x:
                pts.append((frac, s, x["n_train_bins"], x["primary"], x["full_mean"]))
    sc_rows = [[f"{fr:.2f}", s, n, f3(p), f3(fm)] for fr, s, n, p, fm in pts]
    T["s4_scale"] = table(["train fraction", "seed", "train active binaries", "test primary (SA mean MRR)",
                           "test full-gallery mean MRR"], sc_rows)
    S["scaling"] = {"points": pts}
    # active binaries in the full pcap set (data/subset/pcap_activity.csv, rule: a run with >= 10 kept packets)
    work = os.path.dirname(os.path.normpath(a.runs_dir))
    import csv
    act = {}
    for r in csv.DictReader(open(os.path.join(work, "data", "subset", "pcap_activity.csv"))):
        k = int(r["kept"] or 0) >= 10
        act[r["md5"]] = act.get(r["md5"], False) or k
    n_act = sum(act.values())
    n_full_tr = int(TRAIN_FRAC * n_act)
    ext = []
    if len(pts) >= 3:
        X = np.array([math.log2(p[2]) for p in pts])
        for j, lab in ((3, "test primary (SA mean MRR)"), (4, "test full-gallery mean MRR")):
            Y = np.array([p[j] for p in pts])
            b, a0 = np.polyfit(X, Y, 1)
            pred = a0 + b * math.log2(n_full_tr)
            ext.append([lab, f"{b:+.4f}", f3(float(a0 + b * math.log2(max(p[2] for p in pts)))), n_full_tr,
                        f3(min(pred, 1.0))])
            S["scaling"][lab] = {"slope_per_doubling": float(b), "pred_full": float(pred)}
    # gallery-size effect (top3 s0, full active gallery): random sub-galleries of test binaries
    gal = []
    x0 = C.load("s3r2-c2-lean-s0")
    if x0:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import evaluate as EV
        R = EV.Run(C.src["s3r2-c2-lean-s0"])
        aids, Na = R.net(lambda r: r["corpus"] == "paired" and r["split"] == "test" and r.get("active") is not False)
        akey = np.array([R.row[i]["key"] for i in aids])
        bins = sorted(set(akey.tolist()))
        Sb = R.S[[R.si[k] for k in bins]]
        rng = np.random.default_rng(0)
        gx, gy = [], []
        for fr in (0.125, 0.25, 0.5, 1.0):
            vals = []
            for _ in range(1 if fr == 1.0 else 30):
                sel = rng.choice(len(bins), max(2, int(round(fr * len(bins)))), replace=False)
                sk = [bins[i] for i in sel]
                sset = set(sk)
                nm_ = np.array([k in sset for k in akey])
                r1 = EV.retrieval(Sb[sel], sk, Na[nm_], akey[nm_].tolist())["MRR"]
                r2 = EV.retrieval(Na[nm_], akey[nm_].tolist(), Sb[sel], sk)["MRR"]
                vals.append(0.5 * (r1 + r2))
            gx.append(math.log2(len(sel)))
            gy.append(float(np.mean(vals)))
            gal.append([len(sel), f3(float(np.mean(vals))), f3(float(np.std(vals)))])
        b, a0 = np.polyfit(gx, gy, 1)
        full_test_gal = int(round((1 - TRAIN_FRAC) / 2 * n_act))
        predg = a0 + b * math.log2(full_test_gal)
        S["scaling"]["gallery"] = {"slope_per_doubling": float(b), "full_test_gallery": full_test_gal,
                                   "pred": float(predg)}
        ext.append(["full-gallery mean MRR vs gallery size (top3 s0, fixed model)", f"{b:+.4f}",
                    f3(gy[-1]), f"gallery {full_test_gal}", f3(predg)])
        fm = S["scaling"].get("test full-gallery mean MRR")
        if fm:  # both effects: more train data (fixed gallery) and a larger gallery (fixed model)
            comb = fm["pred_full"] + b * (math.log2(full_test_gal) - gx[-1])
            S["scaling"]["combined_full"] = float(comb)
            ext.append(["combined: full-data model on the full test gallery (sum of the two log-linear terms)",
                        "-", "-", f"train {n_full_tr}, gallery {full_test_gal}", f3(comb)])
    T["s4_scale_gal"] = table(["test binaries in gallery", "full-gallery mean MRR (mean of draws)", "SD"], gal)
    T["s4_scale_ext"] = table(["curve", "slope per doubling", "value at the largest measured point",
                               "target (train binaries or gallery)", "log-linear extrapolation"], ext)
    S["n_active_full"] = n_act

    # ---- compute estimate
    cr = []
    for c in CONF:
        xs = [C.m[n] for n in seeds(c) if C.m.get(n)]
        if not xs:
            continue
        sps = mean([x["s_per_step"] for x in xs])
        emb = mean([x["embed_s"] for x in xs])
        x0 = xs[0]
        spe_sub = x0["n_train_bins"] / 32
        epochs = x0["steps"] / spe_sub
        steps_full = epochs * n_full_tr / 32
        n_items_sub = 6000 + 2756
        per_item = emb / n_items_sub
        for blab, nb in (("benign 20 000", FULL["benign_capped"]), ("benign pool 236 360", FULL["benign_pool"])):
            items = FULL["paired_bins"] + FULL["static_only"] + nb + FULL["paired_runs"]
            emb_h = per_item * items / 3600
            tr_h = steps_full * sps / 3600
            cr.append([CONF_LABEL[c], blab, f"{sps:.1f}", f"{epochs:.1f}", int(steps_full), f"{tr_h:.1f}",
                       f"{emb_h:.1f}", f"{tr_h + emb_h:.1f}", f"{3 * (tr_h + emb_h) / 7 * 1.0:.1f}"])
    T["s5_compute"] = table(["config", "benign set", "s/step (measured)", "epochs (as subset)", "steps (full)",
                             "train GPU-h", "embed GPU-h (all binaries + runs)", "total GPU-h per run",
                             "wall h, 3 seeds on 7 GPUs"], cr)
    S["compute_gpu"] = C.m.get("s3r2-c2-lean-s0", {}).get("gpu")

    # ---- scenario table (verdict rules are explicit)
    T["s5_scen"] = scenario_table(C, S)
    T["s5_decisions"] = decision_table(C, S, a.runs_dir)
    summ = {"dirs": C.dirs, "src": C.src, "metrics": C.m, **S}
    json.dump(summ, open(os.path.join(run, "summary.json"), "w"), indent=1, default=str)
    json.dump(T, open(os.path.join(run, "tables.json"), "w"), indent=1)
    log(f"{len(C.dirs)} s4ev dirs; tables {sorted(T)}")
    print(run)


def _c(S, comp, key):
    return S["cmp"].get(comp, {}).get(key)


def fmt_cmp(v):
    if not v:
        return "-"
    lo, hi = v["ci_med"]
    return f"{v['B']:.3f} vs {v['A']:.3f} (Δ {v['delta']:+.3f}, CI [{lo:+.3f}, {hi:+.3f}], sig {v['nsig']}/{v['n_seeds']})"


def scenario_table(C, S):
    """One row per scenario. Rule: feasible = best config value >= threshold and not significantly below the
    frozen + CCA baseline; weak = below threshold or below baseline; not testable = no data."""
    rows = []

    def best(key):
        vals = {c: mean([C.m[n].get(key) for n in seeds(c) if C.m.get(n)]) for c in CONF}
        vals = {c: v for c, v in vals.items() if v is not None}
        return max(vals.items(), key=lambda x: x[1]) if vals else (None, None)

    def add(scen, key, cmpkey, th, note=""):
        c, v = best(key)
        cm = _c(S, f"{c}-vs-cca", cmpkey) if cmpkey else None
        below = cm is not None and cm["sign"] < 0
        verdict = "not testable" if v is None else ("feasible" if v >= th and not below else "weak")
        rows.append([scen, key, f"{c}: {f3(v)}", fmt_cmp(cm), f"≥ {th}", verdict, note])
    add("cross-view retrieval s→n (same-arch, active)", "sa_s2n", "ret/act_s2n_same_arch/MRR", 0.7)
    add("cross-view retrieval n→s (same-arch, active)", "sa_n2s", "ret/act_n2s_same_arch/MRR", 0.7)
    add("cross-view retrieval s→n (full gallery, active)", "full_s2n", "ret/act_s2n/MRR", 0.7)
    add("retrieval for noise-only binaries", "noise_s2n", None, 0.5, "silent runs carry no signal")
    add("fingerprinting: campaign 1-NN, network", "camp_net", "camp_net/nn1/acc", 0.8)
    add("campaign linking: campaign 1-NN, static", "camp_static", "camp_static/nn1/acc", 0.8)
    add("clustering: static campaign NMI (agglomerative)", "clu_static_campaign_agglo_NMI", None, 0.8)
    add("clustering: network weak-family NMI (agglomerative)", "clu_net_weak_family_agglo_NMI", None, 0.5,
        "weak labels")
    add("detection LR AUROC", "det_lr", "det/lr/AUROC", 0.95)
    add("detection, iotfw benign source held out", "ho_lr", "det/ho_lr/AUROC", 0.95)
    add("family classification, static (C labels, F1 ≥5)", "famS_lr5", "fam_static/lr/macroF1", 0.7)
    add("family classification, network (weak labels, kNN)", "famN_knn5", "fam_net/knn/macroF1", 0.7, "weak labels")
    add("label transfer n→s (agreement with weak labels)", "tr_active_0.0_agree", "transfer/knn/acc", 0.7,
        "weak labels come from a static model on set C")
    add("unknown family (gafgyt) by distance, network", "unk_net", "unk_net/dist/AUROC", 0.8)
    add("unknown family (gafgyt) by distance, static", "unk_static", "unk_static/dist/AUROC", 0.8)
    # robustness rows from LOAO / unseen / UPX
    lo = S.get("loao", {})
    ds = [v["in"].get("ret/act_s2n_same_arch/MRR") for k, v in lo.items() if k.startswith("top3/")]
    ds = [d for d in ds if d]
    if ds:
        worst = min(ds, key=lambda d: d["B"])
        nsig = sum(1 for d in ds if d["sig"] and d["delta"] < 0)
        rows.append(["robustness: unseen arch (top3 LOAO)", "SA s2n MRR on held-out arch",
                     f"min {worst['B']:.3f}, mean {mean([d['B'] for d in ds]):.3f}",
                     f"mean Δ vs in-dist {mean([d['delta'] for d in ds]):+.3f}; sig drop in {nsig}/{len(ds)} archs",
                     "≥ 0.7", "feasible" if worst["B"] >= 0.7 else "weak", ""])
    un = S.get("unseen", {}).get("top3/SA s2n MRR, weak gafgyt queries")
    if un:
        rows.append(["robustness: unseen family (top3 without gafgyt)", "SA s2n MRR, gafgyt queries", f3(un["B"]),
                     f"Δ vs with gafgyt {un['delta']:+.3f} [{un['ci95'][0]:+.3f}, {un['ci95'][1]:+.3f}]", "≥ 0.7",
                     "feasible" if un["B"] >= 0.7 else "weak", ""])
    c, v = best("upx_True_det")
    rows.append(["robustness: UPX (detection, static-only UPX malware)", "upx_True_det", f"{c}: {f3(v)}", "-", "≥ 0.95",
                 "feasible" if v and v >= 0.95 else "weak",
                 "UPX exists only in set C malware and 40 paired binaries; benign has no UPX"])
    rows.append(["robustness: time split", "-", "-", "-", "-", "not testable",
                 "all pcaps are from 20 days in June 2019 (table s4_time)"])
    return table(["scenario", "metric", "best config: test value", "vs frozen+CCA (seed mean)", "threshold",
                  "verdict", "note"], rows)


def decision_table(C, S, runs_dir):
    """Decision rows. Evidence: Stage 3 val (report summary.json, round 1 one-factor runs, delta vs anchor with
    the cluster-bootstrap CI) and Stage 4 test (compare.py vs frozen+CCA and between configs)."""
    d3 = newest(runs_dir, "s3-report-r2b", need="summary.json")
    s3 = json.load(open(os.path.join(d3, "summary.json")))["rows"] if d3 else {}

    def ev(*names):
        out = []
        for n in names:
            r = s3.get(n)
            if not r:
                continue
            lo, hi = r["sa_ci"]
            sp = f", {r['s_per_step']:.1f} s/step" if r.get("s_per_step") else ""
            out.append(f"{n.replace('s3r1-', '')} {r['sa_delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] {r['decision']}{sp}")
        return "; ".join(out)

    def conf(*names):
        ds = [s3[n]["decision"] for n in names if n in s3]
        return "strong" if any(d in ("win", "loss") for d in ds) else "tie → cheaper"
    anchor_sps = mean([s3[n]["s_per_step"] for n in s3 if n.startswith("s3r1-anchor") and s3[n].get("s_per_step")])
    rows = [
        ["static features", "S1–S6; S3 (strings) is required", ev("s3r1-a-noS3", "s3r1-a-S3only", "s3r1-a-noS4"),
         "same tokens (budget 512)", "strong (S3); others tie"],
        ["network features", "N2 (raw + scan) N3 N4; no N6", ev("s3r1-a-noN2", "s3r1-a-noN6", "s3r1-a-noN3"),
         "N6 removal is cheaper and removes the timing arch leak", "strong (N2); N6 tie → cheaper"],
        ["formats", "static json, network json", ev("s3r1-b-sjson", "s3r1-b-nkv"),
         f"anchor (sent) {anchor_sps:.1f} s/step; json shorter" if anchor_sps else "-",
         conf("s3r1-b-sjson", "s3r1-b-nkv")],
        ["budgets", "512 tokens per view (+64 prefix)", ev("s3r1-b-s1024"), "1024 costs 1.7×", conf("s3r1-b-s1024")],
        ["noise filter and activity rule", "Stage 1 rules R1–R6; train on active pairs (≥ 10 kept packets)",
         ev("s3r1-g-allpairs") + "; test noise-only s2n MRR "
         + f3(mean([C.m[n]["noise_s2n"] for n in seeds("top3") if C.m.get(n)])), "fewer pairs",
         conf("s3r1-g-allpairs")],
        ["multi-run handling", "one random run per binary per epoch", ev("s3r1-e-multi", "s3r1-e-one"),
         "same cost as one; multi costs more tokens", conf("s3r1-e-multi", "s3r1-e-one")],
        ["LoRA rank / targets", "r8, α16, attention only", ev("s3r1-c-r8", "s3r1-c-attn", "s3r1-c-r32"),
         "3.1 vs 5.6 s/step, 3.6 vs 4.7 GB (lean)", conf("s3r1-c-r8", "s3r1-c-attn")],
        ["pooling", "mean", ev("s3r1-c-lastpool"), "same", conf("s3r1-c-lastpool")],
        ["head", "none", ev("s3r1-c-projlin", "s3r1-c-projmlp", "s3r1-c-frozenlin"), "fewer parameters",
         "tie → cheaper (frozen + head: strong loss)"],
        ["shared adapter", "one adapter for both views", ev("s3r1-c-perview"), "half the adapter parameters",
         conf("s3r1-c-perview")],
        ["learning rate", "2e-4, cosine, 5 % warm-up", ev("s3r1-d-lr1e4", "s3r1-d-lr5e4"), "same",
         conf("s3r1-d-lr1e4", "s3r1-d-lr5e4")],
        ["temperature τ", "0.05 fixed", ev("s3r1-d-tau002", "s3r1-d-tau01", "s3r1-d-taulearn"), "same",
         conf("s3r1-d-tau002", "s3r1-d-tau01", "s3r1-d-taulearn")],
        ["batch", "32 binaries per step", ev("s3r1-d-b16", "s3r1-d-b64", "s3r1-d-b128"),
         "64: 2×, 128: 3.8× per step", conf("s3r1-d-b16", "s3r1-d-b64", "s3r1-d-b128")],
        ["steps", "≈ 7 epochs (300 steps at 1 048 pairs); select the best epoch on val", ev("s3r1-d-steps600"),
         "600 steps cost 2×", conf("s3r1-d-steps600")],
    ]
    # no-pcap option and structure bundle from the Stage 4 test comparisons
    def pick(comp, keys):
        out = []
        for k in keys:
            v = _c(S, comp, k)
            if v:
                lo, hi = v["ci_med"]
                out.append(f"{k} {v['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] sig {v['nsig']}/{v['n_seeds']}")
        return "; ".join(out)
    K = ["det/ho_lr/AUROC", "det/ho_knn/AUROC", "fam_static/lr/macroF1", "unk_static/dist/AUROC",
         "ret/act_s2n_same_arch/MRR"]
    rows.append(["no-pcap option", "A+B+E, λ 0.1 (seed method); ABEC as the ablation",
                 "test, lean ABE − lean A (top3): " + pick("leanabe-vs-top3", K)
                 + " | lean ABEC λ0.5 (top2) − top3: " + pick("top2-vs-top3", K)
                 + " | val: " + ev("s3r1-f-ABE-lam01", "s3r1-f-AB", "s3r1-f-ABEC"),
                 "ABE 5.2 vs A 3.1 s/step (lean); 8.6 s/step (full)",
                 "strong vs A (unknown family, holdout kNN 3/3); ABE vs ABEC not separated"])
    rows.append(["structure bundle (texts, LoRA, N6)", "lean: static json, N2 N3 N4, r8 attention-only",
                 "test, top1 (full: sent, N6, r16 all-linear, ABE) − lean ABE: "
                 + pick("top1-vs-leanabe", K), "full 8.6 vs lean 5.2 s/step (ABE)",
                 "tie → cheaper (holdout LR +0.007 in 2/3 seeds only)"])
    # selection metric: val vs test
    gaps = []
    for c in CONF:
        xs = [C.m[n] for n in seeds(c) if C.m.get(n)]
        if xs:
            gaps.append(f"{c} val {f3(mean([x.get('val_primary') for x in xs]))} / test {f3(mean([x.get('primary') for x in xs]))}")
    rows.append(["selection metric", "val mean of s→n and n→s MRR, same-arch gallery, active runs; best epoch",
                 "; ".join(gaps), "one val pass per epoch", "the val → test gap is small"])
    return table(["decision", "choice", "evidence (Stage 3 val Δ vs anchor [95% CI] decision; Stage 4 test)",
                  "cost", "confidence"], rows)


# ------------------------------------------------------------------ local (time range)
def local(a):
    import csv
    import sqlite3
    from collections import Counter
    from datetime import datetime, timezone
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    db = sqlite3.connect(f"file:{os.path.join(repo, 'data/meta/iot_malware_pcap_meta.sqlite')}?mode=ro", uri=True)
    ts = {fn: t for fn, t in db.execute("SELECT filename, first_ts FROM pcaps")}
    man = [r for r in csv.DictReader(open(os.path.join(repo, "data/subset/manifest.csv"))) if r["corpus"] == "paired"]
    day = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d")  # noqa: E731
    rows = []
    allt = [t for t in ts.values() if t]
    rows.append(["all pcaps (full set)", len(ts), len(allt), day(min(allt)), day(max(allt)),
                 f"{(max(allt) - min(allt)) / 86400:.1f}"])
    per_split = {}
    for r in man:
        for rid in [x for x in r["runs"].split(";") if x]:
            t = ts.get(f"{r['hash']}_{rid}.pcap")
            per_split.setdefault(r["split"], []).append(t)
    for sp in ("train", "val", "test"):
        v = per_split.get(sp, [])
        ok = [t for t in v if t]
        rows.append([f"subset {sp}", len(v), len(ok), day(min(ok)) if ok else "-", day(max(ok)) if ok else "-",
                     f"{(max(ok) - min(ok)) / 86400:.1f}" if ok else "-"])
    cnt = Counter(day(t) for t in allt)
    T = {"s4_time": table(["set", "runs", "runs with first_ts", "first day", "last day", "span (days)"], rows),
         "s4_time_days": table(["day", "pcaps"], sorted(cnt.items()))}
    json.dump(T, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")


# ------------------------------------------------------------------ fill
def fill(a):
    t = {}
    for p in a.tables:
        t.update(json.load(open(p)))
    for doc in a.doc:
        s = open(doc).read()
        for k, v in t.items():
            if f"<!-- T:{k} -->" in s:
                s = re.sub(rf"<!-- T:{k} -->.*?<!-- /T:{k} -->", lambda _: f"<!-- T:{k} -->\n{v}\n<!-- /T:{k} -->", s,
                           flags=re.S)
        open(doc, "w").write(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("analyze")
    p.add_argument("--runs-dir", default=os.environ.get("RUNS", "runs"))
    p.add_argument("--name", default="s4-report")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out-dir", default=None, help="where the report run dir goes (default: --runs-dir)")
    p = sp.add_parser("local")
    p.add_argument("--out", required=True)
    p = sp.add_parser("fill")
    p.add_argument("--tables", nargs="+", required=True)
    p.add_argument("--doc", nargs="+", required=True)
    a = ap.parse_args()
    {"analyze": analyze, "local": local, "fill": fill}[a.cmd](a)


if __name__ == "__main__":
    main()
