"""S8 Ghidra atoms (study): Ghidra headless on a list of samples, one JSON per sample.

Static analysis only: Ghidra imports, analyzes and decompiles the ELF files; nothing is executed.
Each job copies one zip member into its own temp dir (mode 0444), runs analyzeHeadless with one
post-script (ghidra/GhidraAtoms.java) on 1 CPU, and removes the temp dir (project included) after.

    nix-shell nix/ghidra.nix --run 'WORK=... python -I src/full/study/ghidra_run.py smoke --n 100 --jobs 16'
    nix-shell nix/ghidra.nix --run 'WORK=... python -I src/full/study/ghidra_run.py dsmall --jobs 24'
    python -I src/full/study/ghidra_run.py summary [--tag dsmall]

Output WORK/data/study/ghidra/<sha256>.json (also for failures, with `status`):
    sha256, id, corpus, isa, status (ok | ok_analysis_timeout | noload | rc<N> | kill_timeout | error),
    wall_s, script_ms, decompile_ms, ghidra_version, language, errors (log tail on failure)
    s8a: [{name, is_entry, size, ms, err, c}]  decompiled C, names normalized, addresses/offsets removed
    s8b: {pcode op: count} over all instructions, n_instructions
    s8c: n_functions, n_edges, depth (BFS from the ELF entry), n_reachable, extern_calls, named_calls, ...
    s8d: [{fn, s: [strings]}] strings referenced from the code of each function (normalized fn names)
    pcode_ngrams: {"op op op": count} P-code op 3-grams inside function bodies, top 300 (SB4, bridge.py)
The output dir is GHIDRA_OUT (default data/study/ghidra; the SB4 run uses data/study/ghidra_pc, --topn 0).
    c_raw: the decompiled C before normalization (trace)
Traces: _jobs_<tag>.txt (sha256 list), _index_<tag>.csv (one line per job), _summary_<tag>.json
(config, git commit, failure rate and time per corpus and ISA).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("GHIDRA_OUT", P.WORK / "data/study/ghidra"))  # SB4 run: data/study/ghidra_pc
TMP = P.WORK / "tmp/ghidra"
GH_HOME = P.WORK / "tmp/ghidra_home"   # shared XDG config/cache (compiled script), warmed up by one serial job
SMOKE_MIX = {"paired": 34, "iotmal": 22, "msrc": 11, "iotfw": 33}

# ---------------------------------------------------------------- normalization (S8a, S8d)
RE_ADDR_ID = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*?)_(?:r0x)?([0-9a-f]{16}|[0-9a-f]{8})\b")
RE_RAM = re.compile(r"\b([A-Za-z_]*Ram)([0-9a-f]{8}|[0-9a-f]{16})\b")   # iRam0001855c, _DAT style
RE_STACK = re.compile(r"\b(local|in_stack|[a-z]+Stack|local_res)_([0-9a-f]+)\b|\b(stack)0x([0-9a-f]+)\b")
RE_HEX = re.compile(r"\b0x([0-9a-fA-F]+)\b")


class Norm:
    """One per sample: address-named identifiers get stable numbers in order of first use."""

    def __init__(self, blocks):
        self.blocks = [(int(a), int(b)) for a, b in blocks]
        self.ids: dict[str, str] = {}
        self.per: dict[str, int] = defaultdict(int)

    def ident(self, name: str) -> str:
        m = RE_ADDR_ID.fullmatch(name)
        return self._id(m) if m else name

    def _id(self, m) -> str:
        full, pre = m.group(0), m.group(1)
        if pre.startswith(("s_", "u_", "PTR_s_", "PTR_u_")):   # string labels: keep the text, drop the address
            return pre
        if full not in self.ids:
            self.per[pre] += 1
            self.ids[full] = f"{pre}_{self.per[pre]}"
        return self.ids[full]

    def _in_image(self, v: int) -> bool:
        return any(a <= v <= b for a, b in self.blocks)

    def c(self, text: str) -> str:
        text = RE_ADDR_ID.sub(self._id, text)
        text = RE_RAM.sub(self._id, text)
        stack: dict[str, str] = {}

        def st(m):
            k = m.group(0)
            if k not in stack:
                stack[k] = f"{m.group(1) or m.group(3)}_{len(stack) + 1}"
            return stack[k]

        text = RE_STACK.sub(st, text)
        return RE_HEX.sub(lambda m: "ADDR" if len(m.group(1)) >= 4 and self._in_image(int(m.group(1), 16))
                          else m.group(0), text)


def atoms(raw: dict) -> dict:
    n = Norm(raw.get("blocks", []))
    fns = raw.get("functions", [])
    s8a = [{"name": n.ident(f["name"]), "is_entry": f["is_entry"], "size": f["size"], "ms": f["ms"],
            "err": f["err"], "c": n.c(f["c"])} for f in fns]
    cg = dict(raw.get("callgraph", {}))
    cg["named_calls"] = {k: v for k, v in cg.get("named_calls", {}).items()}
    s8d = [{"fn": n.ident(x["fn"]), "s": x["s"]} for x in raw.get("string_refs", [])]
    return {"s8a": s8a, "s8b": raw.get("pcode_hist", {}), "n_instructions": raw.get("n_instructions"),
            "pcode_ngrams": raw.get("pcode_ngrams", {}), "n_pcode_ngram_types": raw.get("n_pcode_ngram_types"),
            "s8c": cg, "s8d": s8d, "n_strings": raw.get("n_strings"), "n_string_refs": raw.get("n_string_refs"),
            "c_raw": [f["c"] for f in fns]}


# ---------------------------------------------------------------- one job
_Z: dict = {}


def _extract(row: dict, dst: str):
    zp = str(P.raw(row["zip"]))
    if zp not in _Z:
        _Z[zp] = zipfile.ZipFile(zp)
    with _Z[zp].open(row["member"]) as src, open(dst, "wb") as out:
        shutil.copyfileobj(src, out, 1 << 20)
    os.chmod(dst, 0o444)


def job(a):
    row, cfg = a
    sha = row["sha256"]
    dst = OUT / f"{sha}.json"
    prev = None
    if dst.exists():
        js = json.load(open(dst))
        if not (cfg.get("retry") and js["status"] != "ok"):
            return {k: js.get(k) for k in ("sha256", "corpus", "isa", "status", "wall_s")} | {"skip": 1}
        prev = {k: js.get(k) for k in ("status", "wall_s", "errors")}
    rec = {"sha256": sha, "id": row["id"], "corpus": row["corpus"], "isa": row["isa"], "size": row["size"],
           "ghidra_version": os.environ.get("GHIDRA_VERSION", ""), "errors": []}
    if prev:
        rec["retry_of"] = prev   # status of the first attempt (e.g. a timeout under CPU contention)
    TMP.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f"{sha[:12]}_", dir=TMP)
    t = time.perf_counter()
    try:
        binp = os.path.join(tmp, sha)
        _extract(row, binp)
        os.makedirs(os.path.join(tmp, "proj"))
        outj, logf = os.path.join(tmp, "out.json"), os.path.join(tmp, "log.txt")
        cmd = [os.path.join(os.environ["GHIDRA_HOME"], "support/analyzeHeadless"), os.path.join(tmp, "proj"), "p",
               "-import", binp, "-scriptPath", str(HERE / "ghidra"),
               "-postScript", "GhidraAtoms.java", outj, str(cfg["topn"]), str(cfg["decomp_timeout"]),
               "-deleteProject", "-analysisTimeoutPerFile", str(cfg["timeout"]), "-max-cpu", "1"]
        env = dict(os.environ, XDG_CONFIG_HOME=str(GH_HOME / "config"), XDG_CACHE_HOME=str(GH_HOME / "cache"),
                   _JAVA_OPTIONS=f"-Xmx{cfg['heap']} -XX:ActiveProcessorCount=1 -Djava.io.tmpdir={tmp}")
        with open(logf, "wb") as lf:
            pr = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=tmp, start_new_session=True)
            try:
                rc = pr.wait(timeout=cfg["hard_timeout"])
            except subprocess.TimeoutExpired:
                os.killpg(pr.pid, signal.SIGKILL)
                pr.wait()
                rc = None
        log = open(logf, errors="replace").read()
        timed_out = "timed out" in log.lower() and "analysis" in log.lower()
        if rc is None:
            rec["status"] = "kill_timeout"
        elif os.path.exists(outj):
            raw = json.load(open(outj))
            rec.update({k: raw.get(k) for k in ("ghidra_version", "language", "compiler", "script_ms", "decompile_ms")})
            rec.update(atoms(raw))
            rec["status"] = "ok_analysis_timeout" if timed_out else "ok"
        elif re.search(r"No load spec found|Import failed|Failed to import|ERROR REPORT", log):
            rec["status"] = "noload"
        else:
            rec["status"] = f"rc{rc}"
        if not rec["status"].startswith("ok"):
            rec["errors"] = [ln for ln in log.splitlines() if "ERROR" in ln or "Exception" in ln][:20] \
                or log.splitlines()[-20:]
    except Exception as e:  # noqa: BLE001
        rec["status"] = "error"
        rec["errors"].append(repr(e))
    finally:
        rec["wall_s"] = round(time.perf_counter() - t, 2)
        rec["maxrss_children_mb"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024
        shutil.rmtree(tmp, ignore_errors=True)
    tmpj = f"{dst}.{os.getpid()}.tmp"
    with open(tmpj, "w") as fh:
        json.dump(rec, fh)
    os.replace(tmpj, dst)
    return {k: rec.get(k) for k in ("sha256", "corpus", "isa", "status", "wall_s", "maxrss_children_mb")} | {"skip": 0}


# ---------------------------------------------------------------- job lists
def manifest() -> list[dict]:
    return list(csv.DictReader(open(P.BUILD / "manifest.csv")))


def pick_smoke(rows, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    tot = sum(SMOKE_MIX.values())
    out = []
    for c, k in SMOKE_MIX.items():
        rs = sorted((r for r in rows if r["corpus"] == c), key=lambda r: r["sha256"])
        # one per ISA first (so that sh4 and m68k are in), then random
        by = defaultdict(list)
        for r in rs:
            by[r["isa"]].append(r)
        want = round(n * k / tot)
        sel = [rng.choice(by[i]) for i in sorted(by)][:want]
        rest = [r for r in rs if r not in sel]
        sel += rng.sample(rest, want - len(sel))
        out += sel
    return out


def pick_dsmall(rows, path: Path, field: str | None) -> list[dict]:
    js = json.load(open(path))
    if field is None:
        cand = [k for k in js if "ghidra" in k.lower()]
        assert len(cand) == 1, f"ghidra field in {path}: {cand} (keys {list(js)[:20]})"
        field = cand[0]
    hs = js[field]
    if isinstance(hs, dict):   # {corpus: [hashes]}
        hs = [h for v in hs.values() for h in v]
    by = {}
    for r in rows:
        by.setdefault(r["sha256"], r)
        by.setdefault(r["id"], r)
    miss = [h for h in hs if h not in by]
    assert not miss, f"{len(miss)} hashes not in manifest, e.g. {miss[:3]}"
    seen, out = set(), []
    for h in hs:
        r = by[h]
        if r["sha256"] not in seen:
            seen.add(r["sha256"])
            out.append(r)
    return out


# ---------------------------------------------------------------- summary
def _q(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))], 1) if xs else None


def summary(tag: str) -> dict:
    jobs = [ln.strip() for ln in open(OUT / f"_jobs_{tag}.txt") if ln.strip()]
    cells = defaultdict(lambda: {"n": 0, "ok": 0, "ok_timeout": 0, "fail": defaultdict(int), "t": []})
    nfn, missing = [], 0
    for sha in jobs:
        f = OUT / f"{sha}.json"
        if not f.exists():
            missing += 1
            continue
        r = json.load(open(f))
        for key in (f"{r['corpus']}|{r['isa']}", f"{r['corpus']}|*", "*|*"):
            c = cells[key]
            c["n"] += 1
            c["t"].append(r["wall_s"])
            if r["status"] == "ok":
                c["ok"] += 1
            elif r["status"] == "ok_analysis_timeout":
                c["ok_timeout"] += 1
            else:
                c["fail"][r["status"]] += 1
        if r["status"].startswith("ok"):
            nfn.append(r["s8c"].get("n_functions", 0))
    tab = {}
    for k, c in sorted(cells.items()):
        tab[k] = {"n": c["n"], "ok": c["ok"], "ok_analysis_timeout": c["ok_timeout"], "fail": dict(c["fail"]),
                  "fail_rate": round(sum(c["fail"].values()) / c["n"], 3),
                  "t_mean": round(statistics.mean(c["t"]), 1), "t_p50": _q(c["t"], .5), "t_p90": _q(c["t"], .9),
                  "t_max": round(max(c["t"]), 1)}
    return {"tag": tag, "n_jobs": len(jobs), "missing": missing, "cells": tab,
            "n_functions_p50": _q(nfn, .5), "n_functions_p90": _q(nfn, .9)}


def run(rows: list[dict], tag: str, a):
    OUT.mkdir(parents=True, exist_ok=True)
    (GH_HOME / "config").mkdir(parents=True, exist_ok=True)
    (GH_HOME / "cache").mkdir(parents=True, exist_ok=True)
    with open(OUT / f"_jobs_{tag}.txt", "w") as fh:
        fh.writelines(r["sha256"] + "\n" for r in rows)
    cfg = {"topn": a.topn, "timeout": a.timeout, "decomp_timeout": a.decomp_timeout, "heap": a.heap,
           "hard_timeout": a.timeout + a.hard_extra, "retry": a.retry}
    commit = (P.WORK / "code/GIT_COMMIT").read_text().strip() if (P.WORK / "code/GIT_COMMIT").exists() else ""
    conf = {"tag": tag, "jobs": a.jobs, **cfg, "ghidra_home": os.environ.get("GHIDRA_HOME"),
            "ghidra_version": os.environ.get("GHIDRA_VERSION"), "git_commit": commit, "seed": a.seed,
            "start": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if a.retry:
        json.dump(conf, open(OUT / f"_config_{tag}_retry.json", "w"), indent=1)
    else:
        json.dump(conf, open(OUT / f"_config_{tag}.json", "w"), indent=1)
    idx = open(OUT / f"_index_{tag}.csv", "a")
    t0 = time.time()
    todo = [(r, cfg) for r in rows]
    first = job(todo[0])  # serial warm-up: compiles the script once into GH_HOME
    idx.write(",".join(str(first.get(k)) for k in ("sha256", "corpus", "isa", "status", "wall_s", "skip")) + "\n")
    done = 1
    with ProcessPoolExecutor(a.jobs) as ex:
        for res in ex.map(job, todo[1:], chunksize=1):
            done += 1
            idx.write(",".join(str(res.get(k)) for k in ("sha256", "corpus", "isa", "status", "wall_s", "skip")) + "\n")
            idx.flush()
            if done % 100 == 0:
                print(f"{done}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    s = summary(tag)
    s["wall_s"] = round(time.time() - t0)
    s["config"] = conf
    json.dump(s, open(OUT / f"_summary_{tag}.json", "w"), indent=1)
    print(json.dumps({k: s[k] for k in ("n_jobs", "missing", "wall_s")} | {"all": s["cells"].get("*|*")}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "dsmall", "summary"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dsmall", default=str(P.WORK / "data/study/dsmall.json"))
    ap.add_argument("--field", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--topn", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=120, help="Ghidra analysis timeout per sample (s)")
    ap.add_argument("--decomp-timeout", type=int, default=20, help="decompiler timeout per function (s)")
    ap.add_argument("--hard-extra", type=int, default=180, help="kill the job at timeout + this (s)")
    ap.add_argument("--heap", default="1536m")
    ap.add_argument("--retry", action="store_true", help="run again the samples whose status is not ok")
    a = ap.parse_args()
    if a.cmd == "summary":
        s = summary(a.tag or "dsmall")
        json.dump(s, open(OUT / f"_summary_{a.tag or 'dsmall'}.json.now", "w"), indent=1)
        print(json.dumps(s, indent=1))
        return
    rows = manifest()
    if a.cmd == "smoke":
        run(pick_smoke(rows, a.n, a.seed), a.tag or "smoke", a)
    else:
        run(pick_dsmall(rows, Path(a.dsmall), a.field), a.tag or "dsmall", a)


if __name__ == "__main__":
    main()
