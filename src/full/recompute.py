"""F7 recompute: compute the stored metrics of the full-phase runs again from their saved raw outputs and compare.

    nix-shell nix/cpu.nix --run 'python -I src/full/recompute.py list [--select main,sample|all]'
    nix-shell nix/cpu.nix --run 'python -I src/full/recompute.py run [--select main,sample] [--jobs 6] --dir DIR'
    nix-shell nix/cpu.nix --run 'python -I src/full/recompute.py summary DIR'

Runs: WORK/runs/<ts>-xv-f-* and <ts>-bl-f-* from 2026-12-05 21:16 on (views, agg, dry and rerun dirs excluded;
the newest dir per name). Passes of a run (each one is a job):
  xeval[-N]    xeval.py with the stored args (its config.json) on the saved embeddings (8 pinned BLAS threads)
  xcross*      xcross.py with the stored args (E16)
  cluster*     cluster.py with the stored args (E5/E6/E29; UMAP coordinates are not compared, only metrics.json)
  explain*     E27: summary.json again from the raw outputs occlusion.jsonl and tokens.jsonl.gz (occlusion means and
               signature shares: exact; the IG group shares and the IG completeness error come from the 6-decimal
               values of tokens.jsonl.gz, so they can differ in the 6th decimal)
  cost*        E28: the deterministic part of summary.json again from the saved embeddings (int8 vs fp32 and GPU
               fp16 vs CPU fp32 cosines); the timings are not reproducible by nature and are not compared
  preds        baseline runs without embeddings (trees, MalConv, packet CNN): the metrics again from
               preds.jsonl.gz (family tasks from the stored predictions: exact; detection from scores.npz, the
               full-precision scores (exact), or, in runs without scores.npz, from the preds scores, which are
               rounded to 6 decimals: the cal threshold and the AUROC can move a little)
Selection: main = every pass of f-srand-jv3-s* and f-scamp-jv3-s*; sample = per other group (name without the
seed) the lowest-seed run, its test passes (else its newest pass); all = every pass of every run.
Release copy: with WORK=<release dir>, the absolute paths of the original work dir in the stored args (views,
pool, open_extra, ...) are mapped to WORK, so the tools read only the release copy (--dir must be outside it).
A job never writes into the run dir: it makes a shadow dir OUT/<run>/<pass>/ with symlinks to the top-level
files of the run (units, embeddings, ids, config, split) and runs the tool there, so the tool writes
OUT/<run>/<pass>/<tool dir>/. The tools see CUDA_VISIBLE_DEVICES="".
Compare (xcmp.compare): every common leaf of the two metrics.json must be identical; also the sha256 of the
decompressed preds files. Output: OUT/config.json, OUT/results.jsonl (one line per job, appended; a job with a
line is skipped on a second call), OUT/summary.json.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "8"

import argparse  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "feas"))
from full import paths as P  # noqa: E402
from full import xcmp  # noqa: E402

RUNS = P.WORK / "runs"
START = "2026-12-05-2116"
MAIN = ("xv-f-srand-jv3", "xv-f-scamp-jv3")
SKIP = re.compile(r"^(xv-views-|xv-agg-|xv-rerun-|.*-dry$)")
PASS = re.compile(r"^(xeval(-\d+)?|xcross.*|cluster(-\d+)?|explain(-.+)?|cost(-\d+)?)$")
ORIG_W = "$WORK"  # work dir prefix of the stored configs (the release writes "$WORK/...")


def remap(v):
    """A stored absolute path of the original work dir -> the same path under WORK (release copy)."""
    if isinstance(v, str) and v.startswith(ORIG_W + "/") and str(P.WORK) != ORIG_W:
        return str(P.WORK) + v[len(ORIG_W):]
    if isinstance(v, list):
        return [remap(x) for x in v]
    return v


# ---------------------------------------------------------------- discovery
def run_name(d: Path) -> str:
    return d.name[16:]


def group_of(name: str) -> str:
    return re.sub(r"-s\d+$", "", name)


def seed_of(name: str) -> int:
    m = re.search(r"-s(\d+)$", name)
    return int(m.group(1)) if m else 0


def passes(run: Path) -> list[str]:
    def ok(d):
        if d.name.startswith("explain"):
            return all((d / f).exists() for f in ("summary.json", "occlusion.jsonl", "tokens.jsonl.gz"))
        if d.name.startswith("cost"):
            return (d / "summary.json").exists() and (d / "emb_cpu_static.npy").exists()
        return (d / "metrics.json").exists()
    out = [d.name for d in run.iterdir() if d.is_dir() and PASS.match(d.name) and ok(d)]
    if (run / "metrics.json").exists() and (run / "preds.jsonl.gz").exists():
        out.append("preds")

    def key(p):
        m = re.match(r"^(\D+?)(?:-(\d+))?$", p)
        return (m.group(1), int(m.group(2) or 1)) if m else (p, 0)
    return sorted(out, key=key)


def is_test(pdir: Path) -> bool:
    try:
        return json.load(open(pdir / "config.json"))["args"].get("eval_on", "test") == "test"
    except (OSError, ValueError, KeyError, AttributeError):
        return True


def discover(name_re: str | None = None) -> dict:
    """name -> newest run dir of that name (ts >= START, xv-f-* / bl-f-*; name_re: only names that match it)."""
    runs = {}
    for d in sorted(RUNS.iterdir()):
        if d.name[:15] < START or not d.is_dir():
            continue
        n = run_name(d)
        if not re.match(r"^(xv|bl)-f-", n) or SKIP.match(n):
            continue
        if name_re and not re.search(name_re, n):
            continue
        runs[n] = d  # sorted by ts: the newest wins
    return runs


def select(runs: dict, sel: set) -> list[tuple[str, Path, str, str]]:
    """[(selection, run dir, pass, group)] in run order: main test, sample, main val, other main passes."""
    jobs = []
    by_group = defaultdict(list)
    for n, d in runs.items():
        by_group[group_of(n)].append(d)
    for g, ds in sorted(by_group.items()):
        ds = sorted(ds, key=lambda d: seed_of(run_name(d)))
        if g in MAIN and ("main" in sel or "all" in sel):
            for d in ds:
                for p in passes(d):
                    jobs.append(("main", d, p, g))
        elif "all" in sel:
            for d in ds:
                for p in passes(d):
                    jobs.append(("all", d, p, g))
        elif "sample" in sel and g not in MAIN:
            for d in ds:
                ps = passes(d)
                if not ps:
                    continue
                tp = [p for p in ps if p == "preds" or (p.startswith("xeval") and is_test(d / p))]
                for p in (tp or ps[-1:]):
                    jobs.append(("sample", d, p, g))
                break

    def prio(j):
        s, d, p, g = j
        if s == "main" and p.startswith("xeval") and is_test(d / p) and p in ("xeval", "xeval-2"):
            return 0
        if s != "main":
            return 1
        if p.startswith("xeval") and not is_test(d / p):
            return 2
        return 3
    return sorted(jobs, key=prio)


# ---------------------------------------------------------------- tool commands
def cli(args: dict, positional: tuple, skip=()) -> list[str]:
    out = []
    for k in positional:
        out += [str(x) for x in args[k]] if isinstance(args[k], list) else [str(args[k])]
    for k, v in args.items():
        if k in positional or k in skip or v is None or v is False or v == "":
            continue
        f = "--" + k.replace("_", "-")
        if v is True:
            out.append(f)
        elif isinstance(v, list):
            for x in v:
                out += [f, str(x)]
        else:
            out += [f, str(v)]
    return out


def tool_cmd(kind: str, args: dict, shadow: Path) -> list[str]:
    a = {k: remap(v) for k, v in args.items()}
    a["run"] = str(shadow)
    py = [sys.executable, "-I"]
    if kind == "xeval":
        return py + [str(SRC / "full/xeval.py")] + cli(a, ("run",))
    if kind == "xcross":
        return py + [str(SRC / "full/xcross.py")] + cli(a, ("run", "emb"))
    if kind == "cluster":
        return py + [str(SRC / "full/cluster.py")] + cli(a, ("run",))
    raise ValueError(kind)


def kind_of(p: str) -> str:
    for k in ("xeval", "xcross", "cluster", "explain", "cost"):
        if p.startswith(k):
            return k
    return "preds"


def shadow_dir(out: Path, run: Path, p: str) -> Path:
    s = out / run.name / p
    s.mkdir(parents=True, exist_ok=True)
    for f in run.iterdir():
        if f.is_file() and not (s / f.name).exists():
            (s / f.name).symlink_to(f)
    return s


def preds_digest(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with gzip.open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- baselines from preds
def bl_from_preds(run: Path) -> dict:
    """Metrics of a baseline run again from preds.jsonl.gz (common.detection / common.family code)."""
    import numpy as np
    from full import xeval as XE
    from full.baselines import common as C
    cfg = json.load(open(run / "config.json"))
    S, N = C.load_units(Path(remap(cfg["views"])), cfg["args"].get("eval_on", "test"))
    um = {u["unit"]: u for u in S}
    um.update({u["unit"]: u for u in N})
    raw = np.load(run / "scores.npz") if (run / "scores.npz").exists() else None
    rows = defaultdict(list)
    for x in gzip.open(run / "preds.jsonl.gz", "rt"):
        r = json.loads(x)
        rows[(r["task"], r["model"])].append(r)
    M = {}
    for (task, m), rs in rows.items():
        if "score" in rs[0]:  # detection: cal + test scores
            cal = [r for r in rs if r["part"] == "cal"]
            tst = [r for r in rs if r["part"] == "test"]
            cu, tu = [um[r["unit"]] for r in cal], [um[r["unit"]] for r in tst]
            yc, yt = [r["y"] for r in cal], [r["y"] for r in tst]
            sc, st = np.array([r["score"] for r in cal]), np.array([r["score"] for r in tst])
            if raw is not None and f"{task}|{m}|cal|score" in raw.files:  # full-precision scores (F8 baselines)
                assert list(raw[f"{task}|{m}|cal|unit"]) == [r["unit"] for r in cal]
                assert list(raw[f"{task}|{m}|test|unit"]) == [r["unit"] for r in tst]
                sc, st = raw[f"{task}|{m}|cal|score"], raw[f"{task}|{m}|test|score"]
                M.setdefault("_raw_scores", []).append(f"{task}|{m}")
            matched = sorted(XE.Eval.matched(None, tu))
            ct = cu + tu
            matched_ct = sorted(XE.Eval.matched(None, ct))
            t = XE.best_threshold(yc, sc)
            rep = XE.bin_report(yt, st, t)
            rep["cal_F1"] = XE.r4(XE.f1_at(yc, sc, t))
            rep["matched"] = {"n": len(matched), "AUROC": XE.r4(XE.auroc([yt[i] for i in matched], st[matched])),
                              "F1": XE.r4(XE.f1_at([yt[i] for i in matched], st[matched], t))}
            sct = np.concatenate([sc, st])
            rep["matched_caltest"] = {"n": len(matched_ct),
                                      "AUROC": XE.r4(XE.auroc([ct[i]["label"] for i in matched_ct], sct[matched_ct]))}
            both = sorted({u["isa"] for u in tu if u["label"] == 1} & {u["isa"] for u in tu if u["label"] == 0})
            si = np.array([u["isa"] in both for u in tu])
            rep["shared_isa"] = {**XE.bin_report(np.asarray(yt)[si], st[si], t), "isas": both}
            rep["by_isa"], rep["by_corpus"] = XE.Eval.breakdown(tu, yt, st, t)
        else:  # family: stored predictions
            yt, p = [r["y"] for r in rs], [r["pred"] for r in rs]
            stored = json.load(open(run / "metrics.json"))[task][m]
            classes = stored["classes"]
            rep = XE.multi_report(yt, p, classes)
            rep["classes"] = classes
        M.setdefault(task, {})[m] = rep
    return M


def explain_from_raw(d: Path) -> dict:
    """E27 summary.json (attrib.py run) again from occlusion.jsonl and tokens.jsonl.gz (no model)."""
    import numpy as np
    from collections import Counter
    from full.explain.attrib import SIGNATURES
    rows = [json.loads(x) for x in open(d / "occlusion.jsonl")]
    toks = [json.loads(x) for x in gzip.open(d / "tokens.jsonl.gz", "rt")]
    summ = {"n_samples": len(json.load(open(d / "samples_run.json"))) if (d / "samples_run.json").exists() else None,
            "occlusion": {}, "signature": {}, "group_ig_share": {}}
    if summ["n_samples"] is None:
        del summ["n_samples"]
    agg = {"top_ig": defaultdict(Counter), "top_occ": defaultdict(Counter), "all": defaultdict(Counter),
           "n_top": Counter(), "n_all": Counter(), "group_ig_mass": defaultdict(Counter)}
    rel = []
    for t in toks:
        v = t["view"]
        rel.append(t["ig_relerr"])
        cand = [k for k in range(len(t["word"])) if t["word"][k]]
        for k in cand:
            agg["all"][v].update(t["sig"][k] or ["none"])
            agg["n_all"][v] += 1
            agg["group_ig_mass"][v][t["group"][k]] += float(abs(t["ig"][k]))
        for k in t["top_ig"]:
            agg["top_ig"][v].update(t["sig"][k] or ["none"])
        for k in t["top_occ"]:
            agg["top_occ"][v].update(t["sig"][k] or ["none"])
        agg["n_top"][v] += len(t["top_ig"])
    for view in ("static", "network"):
        for kind in ("partner", "proto"):
            per = defaultdict(list)
            for r in rows:
                if r["view"] == view and r["occl"] != "base" and r[f"drop_{kind}"] is not None:
                    per[r["occl"]].append(r[f"drop_{kind}"])
            summ["occlusion"][f"{view}|{kind}"] = {k: {"mean_drop": round(float(np.mean(x)), 6), "n": len(x)}
                                                    for k, x in sorted(per.items())}
        na, nt = agg["n_all"][view], agg["n_top"][view]
        if na:
            sig = {}
            for k in list(SIGNATURES) + ["any"]:
                def share(c, nn):
                    return round((nn - c["none"]) / nn if k == "any" else c[k] / nn, 6) if nn else None
                sig[k] = {"top_ig": share(agg["top_ig"][view], nt), "top_occ": share(agg["top_occ"][view], nt),
                          "base_rate": share(agg["all"][view], na)}
            summ["signature"][view] = sig
            tot = sum(agg["group_ig_mass"][view].values())
            summ["group_ig_share"][view] = {g: round(x / tot, 6) for g, x in agg["group_ig_mass"][view].items()} \
                if tot else {}
    summ["ig_completeness_relerr"] = {"median": round(float(np.median(rel)), 6),
                                      "p90": round(float(np.quantile(rel, .9)), 6)} if rel else None
    return summ


def cost_from_raw(d: Path) -> dict:
    """The deterministic part of the E28 summary.json (cost.py) again from the saved embeddings."""
    import numpy as np
    out = {"modes": {}}
    for m in ("int8", "int8x4", "int8a", "int8ax4"):
        if (d / f"emb_{m}_static.npy").exists():
            q = {}
            for key in ("static", "net"):
                c = (np.load(d / f"emb_cpu_{key}.npy") * np.load(d / f"emb_{m}_{key}.npy")).sum(1)
                q[key] = {"cos_mean": round(float(c.mean()), 6), "cos_min": round(float(c.min()), 6)}
            out["modes"][m] = {"int8_vs_fp32": q}
    if (d / "emb_gpu_static.npy").exists():
        out["modes"]["gpu"] = {"fp16_vs_cpu_fp32": {
            k: round(float((np.load(d / f"emb_cpu_{k}.npy") * np.load(d / f"emb_gpu_{k}.npy")).sum(1).mean()), 6)
            for k in ("static", "net")}}
    return out


def exact_keys(M: dict) -> set:
    """Leaves of a preds recompute that do not depend on rounded scores (family tasks; all tasks when the run
    has scores.npz with the full-precision scores)."""
    raw = set(M.get("_raw_scores", []))
    return {k for k, _ in xcmp.leaves(M) if not k.startswith("_raw") and
            (not k.startswith("D-ss") or "|".join(k.split("/")[:2]) in raw)}


# ---------------------------------------------------------------- jobs
LOCK = threading.Lock()
GATE = threading.Lock()


def mem_avail_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2 ** 20
    return 1e9


def do_job(out: Path, run: Path, p: str, sel: str, group: str, log, min_gb: float = 0) -> dict:
    kind = kind_of(p)
    stored = run / p if kind != "preds" else run
    t0 = time.time()
    res = {"run": run.name, "pass": p, "kind": kind, "selection": sel, "group": group}
    try:
        res["stored_git"] = json.load(open(stored / "config.json")).get("git")
    except (OSError, ValueError):
        res["stored_git"] = None
    shadow = shadow_dir(out, run, p)
    if kind in ("explain", "cost"):
        M = explain_from_raw(stored) if kind == "explain" else cost_from_raw(stored)
        new = shadow / f"{kind}-recompute"
        new.mkdir(exist_ok=True)
        json.dump(M, open(new / "metrics.json", "w"), indent=1, sort_keys=True)
        res["cmp"] = xcmp.compare(stored / "summary.json", new / "metrics.json")
        res["seconds"] = round(time.time() - t0, 1)
        return res
    if kind == "preds":
        M = bl_from_preds(run)
        new = shadow / "preds-recompute"
        new.mkdir(exist_ok=True)
        json.dump(M, open(new / "metrics.json", "w"), indent=1, sort_keys=True)
        c = xcmp.compare(stored / "metrics.json", new / "metrics.json")
        a = dict(xcmp.leaves(json.load(open(stored / "metrics.json"))))
        b = dict(xcmp.leaves(M))
        ex = sorted(exact_keys(M) & set(a))
        res["exact_part"] = {"n": len(ex), "n_diff": sum(a[k] != b[k] for k in ex)}
        res["cmp"] = c
        res["seconds"] = round(time.time() - t0, 1)
        return res
    args = json.load(open(stored / "config.json"))["args"]
    cmd = tool_cmd(kind, args, shadow)
    res["cmd"] = " ".join(cmd)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    if min_gb:
        with GATE:
            while mem_avail_gb() < min_gb:
                time.sleep(60)
            log(f"start {run.name}/{p} (MemAvailable {mem_avail_gb():.0f} GB)")
            proc = subprocess.Popen(cmd, stdout=open(shadow / "recompute.log", "a"), stderr=subprocess.STDOUT,
                                    env=env, cwd=str(SRC.parent))
            time.sleep(150)  # the next start sees the memory of this job
        rc = proc.wait()
        return finish(res, shadow, stored, kind, args, rc, t0)
    log(f"start {run.name}/{p}")
    with open(shadow / "recompute.log", "a") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(SRC.parent)).returncode
    return finish(res, shadow, stored, kind, args, rc, t0)


def finish(res, shadow, stored, kind, args, rc, t0) -> dict:
    res["rc"] = rc
    base = {"xeval": "xeval", "cluster": "cluster"}.get(kind, args.get("name", "xcross"))
    made = sorted([d for d in shadow.iterdir() if d.is_dir() and d.name.startswith(base)
                   and (d / "metrics.json").exists()], key=lambda d: d.stat().st_mtime)
    if rc != 0 or not made:
        res["status"] = "fail"
        res["seconds"] = round(time.time() - t0, 1)
        return res
    new = made[-1]
    res["new"] = str(new)
    res["cmp"] = xcmp.compare(stored / "metrics.json", new / "metrics.json")
    for f in ("preds.jsonl.gz", "preds_loao.jsonl.gz"):
        a, b = preds_digest(stored / f), preds_digest(new / f)
        if a or b:
            res.setdefault("preds_same", {})[f] = a == b
    if (stored / "table.csv").exists():
        res["table_same"] = (stored / "table.csv").read_bytes() == (new / "table.csv").read_bytes()
    res["seconds"] = round(time.time() - t0, 1)
    return res


def done_jobs(out: Path) -> set:
    f = out / "results.jsonl"
    if not f.exists():
        return set()
    return {(r["run"], r["pass"]) for r in map(json.loads, open(f)) if r.get("status") != "fail"}


def summary(out: Path) -> dict:
    rs = {}
    for r in map(json.loads, open(out / "results.jsonl")):
        rs[(r["run"], r["pass"])] = r  # the last line per job wins
    S = {"n_jobs": len(rs), "n_runs": len({r["run"] for r in rs.values()}), "by_kind": {}, "differ": [], "fail": []}
    for r in rs.values():
        k = S["by_kind"].setdefault(r["kind"], {"n": 0, "identical": 0, "preds_same": 0, "n_values": 0,
                                                "n_diff_values": 0})
        k["n"] += 1
        if r.get("status") == "fail":
            S["fail"].append(f"{r['run']}/{r['pass']}")
            continue
        c = r["cmp"]
        k["identical"] += c["identical"]
        k["n_values"] += c["n_common"]
        k["n_diff_values"] += c["n_diff"]
        k["preds_same"] += all(r.get("preds_same", {}).values()) if r.get("preds_same") else 0
        if not c["identical"]:
            S["differ"].append({"job": f"{r['run']}/{r['pass']}", "n_diff": c["n_diff"], "n_common": c["n_common"],
                                "max_abs_diff": c["max_abs_diff"], "first": c["diff"][:5],
                                "exact_part": r.get("exact_part"), "stored_git": r.get("stored_git")})
    json.dump(S, open(out / "summary.json", "w"), indent=1)
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("list", "run", "summary"))
    ap.add_argument("out", nargs="?", help="summary: the recompute dir")
    ap.add_argument("--select", default="main,sample", help="main, sample, all (comma list)")
    ap.add_argument("--jobs", type=int, default=6, help="tool processes at once (each with 8 BLAS threads)")
    ap.add_argument("--min-mem-gb", type=float, default=24, help="start a tool job only above this MemAvailable")
    ap.add_argument("--dir", default=None, help="run: recompute dir (default: a new RUNS/<ts>-f7-recompute)")
    ap.add_argument("--name-re", default=None, help="only runs whose name matches this regex (e.g. the E31 mitigation)")
    a = ap.parse_args()
    if a.cmd == "summary":
        print(json.dumps(summary(Path(a.out)), indent=1))
        return
    jobs = select(discover(a.name_re), set(a.select.split(",")))
    if a.cmd == "list":
        for s, d, p, g in jobs:
            print(f"{s}\t{g}\t{d.name}\t{p}")
        print(f"{len(jobs)} jobs, {len({d for _, d, _, _ in jobs})} runs", file=sys.stderr)
        return
    out = Path(a.dir) if a.dir else RUNS / f"{time.strftime('%Y-%m-%d-%H%M')}-f7-recompute"
    out.mkdir(parents=True, exist_ok=True)
    git = (SRC.parent / "GIT_COMMIT").read_text().strip() if (SRC.parent / "GIT_COMMIT").exists() else "unknown"
    json.dump({"kind": "f7_recompute", "args": vars(a), "git": git, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "jobs": [[s, str(d), p] for s, d, p, _ in jobs]}, open(out / f"config-{time.strftime('%H%M%S')}.json",
                                                                       "w"), indent=1)
    done = done_jobs(out)
    logf = open(out / "log.txt", "a")

    def log(m):
        with LOCK:
            line = time.strftime("%F %T ") + m
            print(line, flush=True)
            logf.write(line + "\n")
            logf.flush()

    def one(j):
        s, d, p, g = j
        if (d.name, p) in done:
            return
        try:
            r = do_job(out, d, p, s, g, log, a.min_mem_gb)
        except Exception as e:  # noqa: BLE001 (one failed job must not stop the others)
            r = {"run": d.name, "pass": p, "kind": kind_of(p), "selection": s, "group": g, "status": "fail",
                 "error": repr(e)}
        with LOCK:
            with open(out / "results.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
        c = r.get("cmp", {})
        log(f"done {d.name}/{p}: {r.get('status', 'ok')} identical={c.get('identical')} "
            f"n={c.get('n_common')} diff={c.get('n_diff')} preds_same={r.get('preds_same')} {r.get('seconds')}s")
    log(f"{len(jobs)} jobs ({len(done)} done before), {a.jobs} at once -> {out}")
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, jobs))
    S = summary(out)
    log(f"summary: {json.dumps({k: v for k, v in S.items() if k != 'differ'})}; differ {len(S['differ'])}")
    print(out)


if __name__ == "__main__":
    main()
