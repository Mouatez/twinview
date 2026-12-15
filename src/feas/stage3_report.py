"""Stage 3 tables from runs/*/metrics.json + scores.npz (no hand-made numbers).

Run names: s3r1-<factor>-<value>[-s<seed>] (round 1), s3r1-anchor-s<seed>, s3r2-<candidate>-s<seed>,
s3r1-frozen-<pool>[-cca] (baselines). The newest run dir with metrics.json is used for each name.

PRIMARY = mean of the val s->n and n->s MRR on the same-arch gallery, active runs only
          (metrics keys retrieval.act_s2n_same_arch / act_n2s_same_arch).
Bootstrap: cluster bootstrap over the val binaries (2 000 resamples). A resample draws binaries; the s->n
query of each drawn binary and the n->s queries of its runs count with the draw weight. The reference
is the anchor: per-query reciprocal ranks averaged over the anchor seeds. Delta = run - anchor.
Decision rule (stage3.md): "win" / "loss" = the 95 % CI excludes 0 AND |delta| > 2 x the anchor seed SD.
Secondary close calls use compare.py (paired per-sample bootstrap, B = run, A = anchor seed 0).

  analyze (GPU server, numpy):  $PY src/feas/stage3_report.py analyze --runs-dir $RUNS --name s3-report-r1
                         -> new run dir with tables.json (Markdown per table), summary.json, log
  fill (local, stdlib):  python3 src/feas/stage3_report.py fill --tables tables.json --doc <doc.md>
                         replaces <!-- T:name --> ... <!-- /T:name --> blocks
"""
import argparse
import glob
import json
import os
import re
import sys

MIN_SUP = 5
FACTORS = {"a": "a. features", "b": "b. format / budget", "c": "c. structure", "d": "d. training",
           "e": "e. multi-run", "f": "f. no-pcap", "g": "g. noise"}


def g(d, path, default=None):
    for p in path.split("."):
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" + "---:|" * (len(head) - 1)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ------------------------------------------------------------------ analyze
def newest(runs_dir, name):
    ds = []
    for d in glob.glob(os.path.join(runs_dir, f"????-??-??-????-{name}")) + \
            glob.glob(os.path.join(runs_dir, f"????-??-??-????-{name}-[0-9]")):
        if os.path.exists(os.path.join(d, "metrics.json")):
            ds.append(d)
    return sorted(ds)[-1] if ds else None


def names(runs_dir):
    out = set()
    for d in glob.glob(os.path.join(runs_dir, "????-??-??-????-s3r*")):
        if os.path.exists(os.path.join(d, "metrics.json")):
            out.add(re.sub(r"-\d+$", "", os.path.basename(d)[16:]))  # names never end in -<digits>
    return sorted(out)


def f1_min(fam):
    """Macro-F1 over classes with >= MIN_SUP samples (from per_class_F1 + support)."""
    if not isinstance(fam, dict) or "per_class_F1" not in fam:
        return None
    ks = [k for k, n in fam["support"].items() if n >= MIN_SUP]
    return sum(fam["per_class_F1"][k] for k in ks) / len(ks) if ks else None


def row_metrics(d):
    m = json.load(open(os.path.join(d, "metrics.json")))["val"]
    cfg = json.load(open(os.path.join(d, "config.json")))
    done = json.load(open(os.path.join(d, "done.json")))
    r = m["retrieval"]
    sa = [g(r, "act_s2n_same_arch.MRR"), g(r, "act_n2s_same_arch.MRR")]
    fu = [g(r, "act_s2n.MRR"), g(r, "act_n2s.MRR")]
    return {
        "dir": os.path.basename(d),
        "primary": None if None in sa else 0.5 * (sa[0] + sa[1]),
        "sa_s2n": sa[0], "sa_n2s": sa[1],
        "full_mean": None if None in fu else 0.5 * (fu[0] + fu[1]),
        "full_s2n": fu[0], "full_n2s": fu[1],
        "full_s2n_R1": g(r, "act_s2n.R@1"), "full_s2n_R10": g(r, "act_s2n.R@10"),
        "famS_lr_F1": g(m, "family_static.lr.macroF1"), "famS_lr_F1min": f1_min(g(m, "family_static.lr")),
        "famN_knn_F1min": f1_min(g(m, "family_net.knn")), "famN_knn_acc": g(m, "family_net.knn.acc"),
        "camp_net": g(m, "campaign.net.acc"), "camp_static": g(m, "campaign.static.acc"),
        "det_lr": g(m, "detection.lr.AUROC"), "det_iotfw": g(m, "detection.source_holdout.lr.AUROC"),
        "arch_net": g(m, "shortcut.arch_from_net_acc"),
        "steps": done.get("steps"), "best_step": done.get("best_step"),
        "train_min": round(done["train_s"] / 60, 1) if done.get("train_s") is not None else None,
        "embed_min": round(done["embed_s"] / 60, 1) if done.get("embed_s") is not None else None,
        "peak_gb": done.get("peak_mem_gb"), "kind": cfg.get("kind"),
        "s_per_step": (done["train_s"] / done["steps"]) if done.get("steps") else None,
    }


class RR:
    """Per-binary reciprocal-rank sums for the cluster bootstrap (val, active, one gallery kind)."""

    def __init__(self, d, kind, bins, bidx, run2bin):
        import numpy as np
        z = np.load(os.path.join(d, "scores.npz"))
        suf = "_same_arch" if kind == "sa" else ""
        sid, sr = z[f"val__ret__act_s2n{suf}__ids"], z[f"val__ret__act_s2n{suf}__rank"]
        nid, nr = z[f"val__ret__act_n2s{suf}__ids"], z[f"val__ret__act_n2s{suf}__rank"]
        self.s = np.zeros(len(bins))
        self.cs = np.zeros(len(bins))
        self.n = np.zeros(len(bins))
        self.cn = np.zeros(len(bins))
        for k, r in zip(sid, sr):
            if r > 0:
                self.s[bidx[k]] += 1 / r
                self.cs[bidx[k]] += 1
        for i, r in zip(nid, nr):
            if r > 0:
                b = bidx[run2bin[i]]
                self.n[b] += 1 / r
                self.cn[b] += 1


def boot(W, a, b):
    """W [n_boot, n_bin] weights; a, b RR objects; returns stats of b - a per resample."""
    def st(x):
        return 0.5 * (W @ x.s / (W @ x.cs) + W @ x.n / (W @ x.cn))
    return st(b) - st(a)


def mean_rr(objs):
    import copy
    m = copy.deepcopy(objs[0])
    for f in ("s", "n"):
        setattr(m, f, sum(getattr(o, f) for o in objs) / len(objs))
    return m


def analyze(a):
    import numpy as np
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import compare as CMP
    import model as M
    run = M.new_run_dir(a.runs_dir, a.name)
    logf = open(os.path.join(run, "log.txt"), "w")

    def log(*x):
        print(*x, flush=True)
        print(*x, file=logf, flush=True)
    ns = names(a.runs_dir)
    dirs = {n: newest(a.runs_dir, n) for n in ns}
    log(f"{len(dirs)} runs with metrics")
    rows = {n: row_metrics(d) for n, d in dirs.items()}
    anchors = sorted(n for n in ns if n.startswith("s3r1-anchor-s"))
    if not anchors:
        raise SystemExit("no anchor runs")
    meta = [json.loads(x) for x in open(os.path.join(dirs[anchors[0]], "meta.jsonl")) if x.strip()]
    key = lambda r: r.get("sha256") or r["md5"]  # noqa: E731
    run2bin = {r["id"]: key(r) for r in meta}
    bins = sorted({key(r) for r in meta if r["split"] == "val" and r["corpus"] == "paired"})
    bidx = {k: i for i, k in enumerate(bins)}
    rng = np.random.default_rng(0)
    W = rng.multinomial(len(bins), np.ones(len(bins)) / len(bins), size=a.n_boot).astype(float)
    rr = {kind: {n: RR(dirs[n], kind, bins, bidx, run2bin) for n in ns} for kind in ("sa", "full")}
    ref = {kind: mean_rr([rr[kind][n] for n in anchors]) for kind in ("sa", "full")}
    prim = [rows[n]["primary"] for n in anchors]
    sd = float(np.std(prim, ddof=1)) if len(prim) > 1 else 0.0
    anc = {"primary_mean": float(np.mean(prim)), "primary_sd": sd, "primary_seeds": prim,
           "full_mean": float(np.mean([rows[n]["full_mean"] for n in anchors])), "runs": anchors}
    ref_val = {kind: float(0.5 * (ref[kind].s.sum() / ref[kind].cs.sum() + ref[kind].n.sum() / ref[kind].cn.sum()))
               for kind in ("sa", "full")}
    for n in ns:
        for kind in ("sa", "full"):
            d = boot(W, ref[kind], rr[kind][n])
            x = rr[kind][n]
            v = 0.5 * (x.s.sum() / x.cs.sum() + x.n.sum() / x.cn.sum())
            lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
            delta = v - ref_val[kind]
            sig = lo > 0 or hi < 0
            rows[n][f"{kind}_delta"], rows[n][f"{kind}_ci"], rows[n][f"{kind}_sig"] = delta, [lo, hi], sig
            if kind == "sa":
                rows[n]["decision"] = ("win" if delta > 0 else "loss") if sig and abs(delta) > 2 * sd else "tie"
    # secondary: compare.py vs anchor seed 0 (famS, det, famN, campaign)
    a0 = dirs[anchors[0]]
    for n in ns:
        if n in anchors[:1]:
            continue
        c = CMP.compare(a0, dirs[n], part="val", n=a.n_boot)
        rows[n]["cmp"] = {k: v for k, v in c.items() if k in (
            "fam_static/lr/macroF1", "det/lr/AUROC", "fam_net/knn/acc", "camp_net/nn1/acc", "camp_static/nn1/acc",
            "ret/act_s2n_same_arch/MRR", "ret/act_n2s_same_arch/MRR")}
    summary = {"anchor": anc, "ref_value": ref_val, "rows": rows, "dirs": dirs, "n_boot": a.n_boot,
               "n_val_bins": len(bins)}
    json.dump(summary, open(os.path.join(run, "summary.json"), "w"), indent=1, default=float)
    tables = build_tables(summary)
    json.dump(tables, open(os.path.join(run, "tables.json"), "w"), indent=1)
    log(f"anchor primary {anc['primary_mean']:.4f} sd {sd:.4f} ({prim})")
    print(run)


def label(n):
    """(factor key, value label, seed) from a run name."""
    m = re.match(r"s3r1-([a-g])-(.+?)(?:-s(\d+))?$", n)
    if m:
        return m.group(1), m.group(2), m.group(3) or "0"
    m = re.match(r"s3r1-anchor-s(\d+)$", n)
    if m:
        return "anchor", "default", m.group(1)
    m = re.match(r"s3r1-(frozen-.+)$", n)
    if m:
        return "base", m.group(1), "0"
    m = re.match(r"s3r2-(.+?)-s(\d+)$", n)
    if m:
        return "r2", m.group(1), m.group(2)
    return "other", n, "-"


def build_tables(S):
    rows = S["rows"]
    anc = S["anchor"]
    order = {"anchor": 0, "base": 1, **{k: 2 + i for i, k in enumerate(FACTORS)}, "r2": 20, "other": 30}
    ns = sorted(rows, key=lambda n: (order[label(n)[0]], label(n)[1], label(n)[2]))
    r1 = [n for n in ns if label(n)[0] != "r2"]
    r2 = [n for n in ns if label(n)[0] in ("r2", "anchor")]

    def fac(n):
        k, v, s = label(n)
        return FACTORS.get(k, k), v + ("" if s in ("0", "-") or k == "base" else f" (seed {s})")

    def ci(x):
        lo, hi = x
        return f"[{lo:+.3f}, {hi:+.3f}]"

    out = {}
    out["anchor"] = table(["item", "value"], [
        ["anchor primary (mean of seeds)", f3(anc["primary_mean"])],
        ["anchor primary SD over seeds", f3(anc["primary_sd"])],
        ["anchor primary per seed", ", ".join(f3(x) for x in anc["primary_seeds"])],
        ["anchor full-gallery mean MRR (mean of seeds)", f3(anc["full_mean"])],
        ["decision threshold 2 x SD", f3(2 * anc["primary_sd"])],
        ["val binaries (bootstrap clusters)", S["n_val_bins"]], ["bootstrap resamples", S["n_boot"]]])

    def main_rows(sel):
        return [[*fac(n), f3(rows[n]["primary"]), f"{rows[n]['sa_delta']:+.3f}", ci(rows[n]["sa_ci"]),
                 rows[n]["decision"], f3(rows[n]["sa_s2n"]), f3(rows[n]["sa_n2s"]), f3(rows[n]["full_mean"]),
                 f"{rows[n]['full_delta']:+.3f}", ci(rows[n]["full_ci"]), f3(rows[n]["full_s2n_R1"]),
                 f3(rows[n]["full_s2n_R10"])] for n in sel]
    head = ["factor", "value", "primary (SA mean MRR)", "Δ vs anchor", "95% CI", "decision", "SA s2n MRR",
            "SA n2s MRR", "full mean MRR", "full Δ", "full 95% CI", "full s2n R@1", "full s2n R@10"]
    out["r1_main"] = table(head, main_rows(r1))

    def sec_rows(sel):
        out = []
        for n in sel:
            r = rows[n]
            out.append([*fac(n), f3(r["famS_lr_F1"]), f3(r["famS_lr_F1min"]), f3(r["famN_knn_F1min"]),
                        f3(r["camp_net"]), f3(r["camp_static"]), f3(r["det_lr"]), f3(r["det_iotfw"]),
                        f3(r["arch_net"]), r["steps"] if r["steps"] is not None else "-",
                        r["best_step"] if r["best_step"] is not None else "-",
                        f"{r['s_per_step']:.1f}" if r["s_per_step"] else "-",
                        r["train_min"] if r["train_min"] is not None else "-",
                        r["peak_gb"] if r["peak_gb"] is not None else "-"])
        return out
    head2 = ["factor", "value", "famS LR F1", "famS LR F1 (≥5)", "famN kNN F1 (≥5)", "campaign N 1-NN",
             "campaign S 1-NN", "det LR AUROC", "det iotfw-holdout AUROC", "arch from net", "steps", "best step",
             "s/step", "train min", "peak GB"]
    out["r1_secondary"] = table(head2, sec_rows(r1))
    # compare.py close calls for the f factor and the baselines
    crow = []
    for n in r1:
        k = label(n)[0]
        if k not in ("f", "base", "g", "e") or "cmp" not in rows[n]:
            continue
        for mk, v in rows[n]["cmp"].items():
            lo, hi = v["ci95"]
            crow.append([*fac(n), mk, v["n"], f3(v["A"]), f3(v["B"]), f"{v['delta']:+.3f}",
                         "n/a" if lo is None else f"[{lo:+.3f}, {hi:+.3f}]", "yes" if v["sig"] else ""])
    out["r1_cmp"] = table(["factor", "value", "metric", "n", "anchor s0", "run", "Δ", "95% CI", "sig"], crow)
    if len(r2) > len([n for n in r2 if label(n)[0] == "anchor"]):
        out["r2_main"] = table(head, main_rows(r2))
        out["r2_secondary"] = table(head2, sec_rows(r2))
        # per candidate: mean +- SD over seeds
        cand = {}
        for n in r2:
            k, v, s = label(n)
            cand.setdefault("anchor" if k == "anchor" else v, []).append(rows[n])
        agg = []
        for c, rs in cand.items():
            def ms(f):
                xs = [r[f] for r in rs if r[f] is not None]
                if not xs:
                    return "-"
                m = sum(xs) / len(xs)
                sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0
                return f"{m:.3f} ± {sd:.3f}"
            agg.append([c, len(rs), ms("primary"), ms("full_mean"), ms("famS_lr_F1"), ms("det_lr"),
                        ms("det_iotfw"), ms("camp_net"), ms("arch_net"), ms("train_min")])
        out["r2_agg"] = table(["candidate", "seeds", "primary", "full mean MRR", "famS LR F1", "det LR AUROC",
                               "det iotfw AUROC", "campaign N", "arch from net", "train min"], agg)
    return out


# ------------------------------------------------------------------ fill
def fill(a):
    t = json.load(open(a.tables))
    s = open(a.doc).read()
    for k, v in t.items():
        if f"<!-- T:{k} -->" in s:
            s = re.sub(rf"<!-- T:{k} -->.*?<!-- /T:{k} -->", lambda _: f"<!-- T:{k} -->\n{v}\n<!-- /T:{k} -->", s,
                       flags=re.S)
    open(a.doc, "w").write(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("analyze")
    p.add_argument("--runs-dir", default=os.environ.get("RUNS", "runs"))
    p.add_argument("--name", default="s3-report")
    p.add_argument("--n-boot", type=int, default=2000)
    p = sp.add_parser("fill")
    p.add_argument("--tables", required=True)
    p.add_argument("--doc", required=True)
    a = ap.parse_args()
    analyze(a) if a.cmd == "analyze" else fill(a)


if __name__ == "__main__":
    main()
