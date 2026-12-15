"""Stage 2 tables (Markdown) from the stage2_eval.py metrics.json and the train.py dry-run dirs.

The document keeps hand-written text; each table sits between markers and is replaced in place:
    <!-- T:name -->  ...  <!-- /T:name -->
Run:  python3 src/feas/stage2_report.py --eval runs/<date>-stage2-eval [--cost RUN ...] --doc <doc.md>
      (--print NAME prints one table to stdout)
"""
import argparse
import json
import os
import re

import numpy as np

SG = ["sS1", "sS2", "sS3", "sS4", "sS5", "sS6", "sS7", "sall-kv-1024"]
NG = ["nN1", "nN2raw", "nN2masked", "nN2scan", "nN3", "nN4", "nN5", "nN6", "nall-kv-512"]
SNAME = {"sS1": "S1 header", "sS2": "S2 layout", "sS3": "S3 strings", "sS4": "S4 symbols", "sS5": "S5 disasm",
         "sS6": "S6 bytes", "sS7": "S7 packer", "sall-kv-1024": "all S1–S7"}
NNAME = {"nN1": "N1 DNS", "nN2raw": "N2 raw", "nN2masked": "N2 masked", "nN2scan": "N2 scan summary",
         "nN3": "N3 protocols", "nN4": "N4 flows", "nN5": "N5 payload", "nN6": "N6 timing", "nall-kv-512": "all N1–N6"}


def g(d, path, default=None):
    for p in path.split("."):
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def f2(x):
    return "–" if x is None else f"{x:.2f}"


def pc(x):
    return "–" if x is None else f"{100 * x:.0f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ------------------------------------------------------------------ tables
def t_tok_groups(m):
    tk = m["tokens"]
    rows = []
    for s in SG[:-1]:
        grp = s[1:]
        for c in ("paired", "static", "benign"):
            e = g(tk, f"static.{s}.{c}.groups.{grp}")
            rows.append([SNAME[s], c, f"{e['need']['p50']:.0f}", f"{e['need']['p90']:.0f}", f"{e['need']['p99']:.0f}",
                         pc(e["need_gt_budget"])])
    for n in NG[:-1]:
        grp = "N2" if n.startswith("nN2") else n[1:]
        for c in ("active", "silent"):
            e = g(tk, f"net.{n}.{c}.groups.{grp}")
            rows.append([NNAME[n], c + " runs", f"{e['need']['p50']:.0f}", f"{e['need']['p90']:.0f}",
                         f"{e['need']['p99']:.0f}", pc(e["need_gt_budget"])])
    return table(["group (alone, kv)", "stratum", "tokens p50", "p90", "p99", "% > budget (1024 S / 512 N)"], rows)


def t_tok_all(m):
    tk = m["tokens"]
    rows = []
    for view, specs, groups, strat in (("static", [f"sall-{f}-{b}" for f in ("kv", "json", "sent") for b in (512, 1024, 2048)],
                                        ["S1", "S2", "S3", "S4", "S5", "S6", "S7"], "all"),
                                       ("net", [f"nall-{f}-{b}" for f in ("kv", "json", "sent") for b in (256, 512)],
                                        ["N1", "N2", "N3", "N4", "N5", "N6"], "active")):
        for s in specs:
            e = g(tk, f"{view}.{s}.{strat}")
            hard = g(m, f"{view}.{s}.ntok.hard_trunc_rate")
            rows.append([s, f"{e['n_tokens']['p50']:.0f}", pc(hard)]
                        + [pc(e["groups"][x]["trunc_rate"]) if x in e["groups"] else "" for x in groups]
                        + [""] * (7 - len(groups)))
    return table(["spec", "tokens p50", "% hit max len", "% trunc G1", "G2", "G3", "G4", "G5", "G6", "G7"], rows) + \
        "\n\nG1..G7 = S1..S7 for static specs (all binaries) and N1..N6 for network specs (active runs)."


def t_static(m, specs, names=None):
    rows = []
    for s in specs:
        e = m["static"][s]
        cd = e["cross_default"]
        rows.append([names.get(s, s) if names else s, f3(g(e, "det.lr.AUROC")), f3(g(e, "det.knn.AUROC")),
                     f3(g(e, "det_noupx.lr.AUROC")), f3(g(e, "famS.lr.macroF1")), f3(g(e, "famS.knn.macroF1")),
                     f3(g(e, "famS.lr.macroF1_main")),
                     f3(g(e, "campS.acc")), f3(g(cd, "zs.s2n.MRR")), f3(g(cd, "cca.s2n.R@10")), f3(g(cd, "cca.s2n.MRR")),
                     f3(g(cd, "cca.n2s.MRR")), f3(g(e, "srcB.acc"))])
    return table(["static", "det LR AUROC", "det kNN AUROC", "det no-UPX LR", "famS LR F1", "famS kNN F1",
                  "famS LR F1 (≥5)", "campaign 1-NN", "zero-shot s2n MRR", "CCA s2n R@10", "CCA s2n MRR", "CCA n2s MRR",
                  "benign source acc"], rows)


def t_net(m, specs, names=None):
    rows = []
    for s in specs:
        e = m["net"][s]
        cd = e["cross_default"]
        rows.append([names.get(s, s) if names else s, f3(g(e, "famN.lr.acc")), f3(g(e, "famN.lr.macroF1_main")),
                     f3(g(e, "famN.knn.macroF1_main")),
                     f3(g(e, "campN.acc")), f3(g(e, "arch.acc")), f3(g(e, "arch.majority_acc")),
                     f"{e['n_distinct_val_emb']}/{e['n_val_active_runs']}", f3(g(cd, "zs.s2n.MRR")),
                     f3(g(cd, "cca.s2n.R@10")), f3(g(cd, "cca.s2n.MRR")), f3(g(cd, "cca.n2s.MRR"))])
    return table(["network", "famN LR acc", "famN LR F1 (≥5)", "famN kNN F1 (≥5)", "campaign 1-NN", "arch LR acc", "arch majority",
                  "distinct emb (val)", "zero-shot s2n MRR", "CCA s2n R@10", "CCA s2n MRR", "CCA n2s MRR"], rows)


def t_matrix(m, path):
    rows = []
    for s in SG:
        rows.append([SNAME[s]] + [f3(g(m["pairs"].get(f"{s}|{n}", {}), path)) for n in NG])
    return table(["static \\ network"] + [NNAME[n] for n in NG], rows)


def t_allall(m):
    e = m["net"]["nall-kv-512"]["cross_default"]
    rows = []
    for tag, lab in (("zs", "zero-shot"), ("cca", "CCA")):
        for q in ("s2n", "n2s", "s2n_same_arch", "n2s_same_arch"):
            r = e[tag][q]
            rows.append([lab, q, r["n"], f3(r["R@1"]), f3(r["R@5"]), f3(r["R@10"]), f3(r["MRR"])])
        a = e[tag]["s2n_all_runs"]
        for v in ("active", "noise"):
            r = a["by_bin_activity"][v]
            rows.append([lab, f"s2n all runs, {v} binaries (gallery {a['gallery']})", r["n"], f3(r["R@1"]),
                         f3(r["R@5"]), f3(r["R@10"]), f3(r["MRR"])])
    return table(["model", "query", "n", "R@1", "R@5", "R@10", "MRR"], rows) + \
        f"\n\nCCA: PCA dim {e['cca']['pdim']}, k {e['cca']['k']} (inner split of train), top canonical correlations " \
        f"{', '.join(f2(x) for x in e['cca']['rho_top5'])}; {e['cca']['n_train_pairs']} train pairs. " \
        f"Chance R@10 (s2n, active gallery) ≈ {f3(e['chance_R@10_s2n'])}."


def t_shortcut(m):
    u = m["upx"]
    s = m["static"]["sall-kv-1024"]
    rows = [["UPX rate paired / static_only / benign", " / ".join(
        f"{u['upx_rate'][c]['upx']}/{u['upx_rate'][c]['n']}" for c in ("paired", "static_only", "benign"))],
        ["det AUROC of the UPX flag alone (val)", f3(u["det_by_upx_flag_alone"]["AUROC"])],
        ["corpus (3-way) acc: UPX flag alone / majority", f"{f3(u['corpus_by_upx_flag_alone_acc'])} / {f3(u['corpus_majority_acc'])}"],
        ["corpus (3-way) acc from static emb (LR) / no-UPX", f"{f3(s['corpus']['acc'])} / {f3(s['corpus_noupx']['acc'])}"],
        ["det LR AUROC: UPX malware vs benign / no-UPX malware vs benign",
         f"{f3(s['det_slices']['lr']['upx_malware']['AUROC'])} / {f3(s['det_slices']['lr']['noupx_malware']['AUROC'])}"],
        ["det LR AUROC: paired vs benign / static_only vs benign",
         f"{f3(s['det_slices']['lr']['paired']['AUROC'])} / {f3(s['det_slices']['lr']['static_only']['AUROC'])}"],
        ["det LR AUROC all / UPX removed from fit and val", f"{f3(s['det']['lr']['AUROC'])} / {f3(s['det_noupx']['lr']['AUROC'])}"],
        ["det kNN AUROC all / UPX removed", f"{f3(s['det']['knn']['AUROC'])} / {f3(s['det_noupx']['knn']['AUROC'])}"],
        ["benign source acc (LR) / majority", f"{f3(s['srcB']['acc'])} / {f3(s['srcB']['majority_acc'])}"],
        ["benign source acc without x86_64 / majority", f"{f3(s['srcB_no_x86_64']['acc'])} / {f3(s['srcB_no_x86_64']['majority_acc'])}"],
        ["arch from network emb (LR, active runs) / majority",
         f"{f3(m['net']['nall-kv-512']['arch']['acc'])} / {f3(m['net']['nall-kv-512']['arch']['majority_acc'])}"]]
    return table(["check (static all kv-1024, network all kv-512, val)", "value"], rows)


def t_ndup(m, specs=("sall-kv-1024", "sS3", "sS5")):
    rows = []
    for sp in specs:
        nd = m["static"][sp]["ndup"]
        bb, mm = nd["centered"]["maxcos_benign_to_benign"], nd["centered"]["maxcos_malware_to_malware"]
        rb = nd["raw"]["maxcos_benign_to_benign"]
        rows.append([sp, f"{rb['p50']:.3f}", f"{bb['p10']:.3f} / {bb['p50']:.3f} / {bb['p90']:.3f}", pc(bb["gt0.9"]),
                     pc(bb["gt0.99"]),
                     f"{mm['p50']:.3f}", pc(mm["gt0.99"]), f"{nd['n_dropped_benign']} + {nd['n_dropped_malware']}",
                     f3(m["static"][sp]["det"]["lr"]["AUROC"]), f3(nd["lr"]["AUROC"]), f3(nd["knn"]["AUROC"]),
                     f"{nd['benign_val_in_train_group']}/{nd['n_benign_val']}", f3(nd["lr_group_dedup"]["AUROC"])])
    return table(["static spec", "raw max cos ben→ben p50", "centered max cos ben→ben p10/p50/p90", "% > 0.9",
                  "% > 0.99", "mal→mal p50",
                  "mal % > 0.99", "dropped (ben + mal)", "det LR AUROC", "dedup LR", "dedup kNN",
                  "val benign with group in train", "group-dedup LR"], rows)


def t_probe(m):
    rows = []
    for s in ("pS5", "pS8"):
        e = m["probe"][s]
        rows.append([s, e["n"], f3(e["det_lr"]["AUROC"]), f3(e["det_knn"]["AUROC"]), f3(e["famS_lr"]["macroF1"]),
                     f3(e["famS_knn"]["macroF1"]), e["famS_lr"]["n"]])
    return table(["spec (kv 1024)", "n", "det LR AUROC (5-fold)", "det kNN AUROC", "famS LR F1", "famS kNN F1",
                  "famS n"], rows)


CMP_KEYS = ["det/lr/AUROC", "det/knn/AUROC", "famS/lr/macroF1", "famN/lr/macroF1", "campS/nn1/acc", "campN/nn1/acc",
            "ret/ccas2n/MRR", "ret/zss2n/MRR"]


def t_compare(m, which):
    rows = []
    for k, v in m["compare"].items():
        a, b = k.split("|")
        if not which(a, b):
            continue
        for mk in CMP_KEYS:
            if mk in v:
                r = v[mk]
                lo, hi = r["ci95"]
                rows.append([a, b, mk, r["n"], f3(r["A"]), f3(r["B"]), f"{r['delta']:+.3f}",
                             f"[{lo:+.3f}, {hi:+.3f}]" if lo is not None else "–", "yes" if r["sig"] else ""])
    return table(["A", "B", "metric", "n", "A", "B", "B − A", "95% CI", "sig"], rows)


def t_cost(cost_runs):
    rows = []
    for d in cost_runs:
        cfg = json.load(open(os.path.join(d, "config.json")))
        log = [json.loads(x) for x in open(os.path.join(d, "train_log.jsonl")) if x.strip()]
        ss = [x["s"] for x in log if "loss" in x][2:]  # the first 2 steps include warm-up
        done = json.load(open(os.path.join(d, "done.json")))
        a = cfg["args"]
        rows.append([os.path.basename(d), a["batch"], a["max_static"], a["max_net"], len(ss) + 2,
                     f"{np.median(ss):.1f}" if ss else "–", f"{np.max(ss):.1f}" if ss else "–",
                     done.get("peak_mem_gb", "–"), done.get("embed_s", "–")])
    return table(["dry run", "batch", "max static", "max net", "steps", "s/step median (steps 3+)", "max",
                  "peak GB", "full embed s"], rows)


def build(m, cost_runs):
    T = {
        "tok_groups": t_tok_groups(m),
        "tok_all": t_tok_all(m),
        "static_groups": t_static(m, SG, SNAME),
        "net_groups": t_net(m, NG, NNAME),
        "matrix_r10": t_matrix(m, "cca.s2n.R@10"),
        "matrix_mrr": t_matrix(m, "cca.s2n.MRR"),
        "matrix_zs": t_matrix(m, "zs.s2n.MRR"),
        "allall": t_allall(m),
        "ser_static": t_static(m, [f"sall-{f}-{b}" for b in (512, 1024, 2048) for f in ("kv", "json", "sent")]),
        "ser_net": t_net(m, [f"nall-{f}-{b}" for b in (256, 512) for f in ("kv", "json", "sent")]),
        "shortcut": t_shortcut(m),
        "ndup": t_ndup(m),
        "probe": t_probe(m),
        "cmp_ser": t_compare(m, lambda a, b: a.startswith(("sall", "nall")) and b.startswith(("sall", "nall"))),
        "cmp_groups": t_compare(m, lambda a, b: a.startswith(("sS", "nN", "pS"))),
    }
    if cost_runs:
        T["cost"] = t_cost(cost_runs)
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True, help="stage2_eval.py run dir")
    ap.add_argument("--cost", nargs="*", default=[], help="train.py --dry-run dirs")
    ap.add_argument("--doc", default=None)
    ap.add_argument("--print", default=None)
    a = ap.parse_args()
    m = json.load(open(os.path.join(a.eval, "metrics.json")))
    T = build(m, a.cost)
    if a.print:
        print(T[a.print])
        return
    if a.doc:
        s = open(a.doc).read()
        for k, v in T.items():
            s = re.sub(rf"<!-- T:{k} -->.*?<!-- /T:{k} -->", lambda _: f"<!-- T:{k} -->\n{v}\n<!-- /T:{k} -->", s,
                       flags=re.S)
        open(a.doc, "w").write(s)
        return
    for k, v in T.items():
        print(f"\n### {k}\n\n{v}")


if __name__ == "__main__":
    main()
