"""F3 summary table (docs/full/f3_generalization_runs.md §4): test values of each F3 group with fixed downstream models.

    cd $W/code && nix-shell nix/cpu.nix --run 'WORK=$W python -I scripts/f3_summary.py'
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from full.paper.common import group, metrics, get, msci, xeval_dir
G = [("f-srand-jv3", 5), ("f-stime-jv3", 3), ("f-sunk-jv3", 3), ("f-lofo-mirai-jv3", 3), ("f-lofo-tsunami-jv3", 3),
     ("f-srunsplit-jv3", 1), ("f-srand-frac0.125-jv3", 1), ("f-srand-frac0.25-jv3", 1), ("f-srand-frac0.5-jv3", 1)] + \
    [(f"f-loao-{i}-jv3", 1) for i in ("arm", "mips", "mipsel", "ppc", "x86", "x86_64", "m68k-sh4")]
K = [("D-ss F1", ("D-ss", "lr", "F1")), ("D-ss AUROC", ("D-ss", "lr", "AUROC")), ("D-ps F1", ("D-ps", "proto-q100", "F1")),
     ("F-ss", ("F-ss@fam3", "lgbm", "macroF1")), ("F-pp", ("F-pp@fam3", "lgbm", "macroF1")),
     ("F-sp", ("F-sp@fam3", "lgbm", "macroF1")), ("F-ps", ("F-ps@fam3", "cproto", "macroF1")),
     ("R s2p", ("R", "s2p|same_isa", "MRR")), ("R p2s", ("R", "p2s|same_isa", "MRR"))]
print("| group | runs (test pass) | " + " | ".join(k for k, _ in K) + " |")
print("|---|---|" + "---:|" * len(K))
for g, n in G:
    rs = group("xv-" + g, range(n))
    Ms = [(metrics(str(r), "test", "loao") or {}).get("loao") if "loao" in g else metrics(str(r)) for r in rs]
    cells = []
    for _, p in K:
        v = [get(M, *p) for M in Ms if M]
        v = [x for x in v if x is not None]
        m, s, c, k = msci(v) if v else (None, None, None, 0)
        cells.append("–" if m is None else (f"{m:.3f}" if k == 1 else f"{m:.3f} ± {s:.3f}"))
    kd = "loao" if "loao" in g else "full"
    passes = ", ".join(f"{r.name[:15]}/{xeval_dir(str(r), 'test', kd).name}" for r in rs)
    print(f"| {g} ({len(rs)}) | {passes} | " + " | ".join(cells) + " |")
