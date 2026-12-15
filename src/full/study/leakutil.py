"""Shared helpers of the leakage study L1-L4 (overlap.py, leak.py, xview.py, labelleak.py).

Run dir: WORK/runs/<YYYY-MM-DD-HHMM>-study-<name>/ with config.json (args, git commit, script sha256, seed),
log.txt, and the outputs of the script. A run dir is never reused (a suffix -2, -3, ... is added).
D-small: WORK/data/study/dsmall.json (written by sample.py); `dsmall()` returns {corpus: {id: part}}.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402

STUDY = P.WORK / "data/study"
RUNS = P.WORK / "runs"
SFEAT = P.WORK / "data/features/static"
NFEAT = P.WORK / "data/features/network"
NROWS = P.WORK / "data/features/network_rows"
MAL = ("paired", "iotmal", "msrc")  # malware corpora of the corpus-ID and detection probes


class Run:
    def __init__(self, name: str, args: dict, seed: int = 0):
        RUNS.mkdir(parents=True, exist_ok=True)
        base = RUNS / f"{time.strftime('%Y-%m-%d-%H%M')}-study-{name}"
        d, i = base, 1
        while d.exists():
            i += 1
            d = Path(f"{base}-{i}")
        d.mkdir(parents=True)
        self.dir = d
        self.t0 = time.time()
        self._log = open(d / "log.txt", "a")
        script = Path(sys.argv[0]).resolve()
        cfg = {"name": name, "args": args, "seed": seed, "git_commit": git_commit(), "argv": sys.argv,
               "script": str(script), "script_sha256": sha_file(script),
               "leakutil_sha256": sha_file(Path(__file__)), "work": str(P.WORK), "host": os.uname().nodename,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        ds = STUDY / "dsmall.json"
        if ds.exists():
            cfg["dsmall_sha256"] = sha_file(ds)
        self.write_json("config.json", cfg)
        self.log(f"run dir {d}")

    def log(self, *a):
        msg = f"[{time.time() - self.t0:7.1f}s] " + " ".join(str(x) for x in a)
        print(msg, file=sys.stderr, flush=True)
        self._log.write(msg + "\n")
        self._log.flush()

    def write_json(self, name, obj):
        with open(self.dir / name, "w") as fh:
            json.dump(obj, fh, indent=1, sort_keys=True, default=_js)

    def write_csv(self, name, rows, cols=None):
        rows = list(rows)
        cols = cols or (list(rows[0].keys()) if rows else [])
        op = __import__("gzip").open if name.endswith(".gz") else open
        with op(self.dir / name, "wt", newline="") as fh:
            w = csv.DictWriter(fh, cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)


def _js(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if math.isnan(o) else float(o)
    if isinstance(o, (set, tuple)):
        return sorted(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else ""


def git_commit() -> str:
    for p in (P.REPO / "GIT_COMMIT",):
        if p.exists():
            return p.read_text().strip()
    try:
        import subprocess
        return subprocess.run(["git", "-C", str(P.REPO), "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        return ""


def manifest() -> list[dict]:
    return list(csv.DictReader(open(P.BUILD / "manifest.csv")))


def srand() -> dict:
    """{(corpus, id): part} of the S-rand split."""
    d = json.load(open(P.SPLITS / "s-rand.json"))
    return {(c, i): part for part in ("train", "val", "test") for c, ids in d[part].items() for i in ids}


def dsmall() -> dict:
    """D-small as {corpus: {id: part}} (part = study-train | study-val). Accepts the layouts
    {part: {corpus: [ids]}}, {"parts": {...}}, {corpus: {part: [ids]}} and {"samples": [{corpus, id, part}]}."""
    p = Path(os.environ.get("DSMALL", STUDY / "dsmall.json"))
    d = json.load(open(p))
    out: dict = {}

    def add(c, i, part):
        out.setdefault(c, {})[i] = part
    if isinstance(d.get("samples"), list):
        for r in d["samples"]:
            add(r["corpus"], r["id"], r.get("part", r.get("split", "")))
        return out
    src = d.get("parts", d.get("splits", d))
    for k, v in src.items():
        if not isinstance(v, dict):
            continue
        if any(x in k for x in ("train", "val")):
            for c, ids in v.items():
                if isinstance(ids, list):
                    for i in ids:
                        add(c, i, "study-val" if "val" in k else "study-train")
        else:
            for part, ids in v.items():
                if isinstance(ids, list) and any(x in part for x in ("train", "val")):
                    for i in ids:
                        add(k, i, "study-val" if "val" in part else "study-train")
    return out


def load_static(sha: str) -> dict | None:
    p = SFEAT / f"{sha}.json"
    if not p.exists():
        return None
    with open(p) as fh:
        return json.load(fh)


def load_net(stem: str) -> dict | None:
    p = NFEAT / f"{stem}.json"
    if not p.exists():
        return None
    with open(p) as fh:
        return json.load(fh)


def sizebin(n) -> str:
    """log4 size bin of a byte count (the matched-subset strata and the size tokens)."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        return "na"
    if n <= 0:
        return "0"
    return f"4^{int(math.log(n, 4))}"


def numbin(x) -> str:
    """log2 bin of a number (counts, sizes); small integers stay exact."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(x):
        return "nan"
    if abs(x) < 8 and x == int(x):
        return str(int(x))
    s = "-" if x < 0 else ""
    return f"{s}2^{int(math.log2(abs(x))) if abs(x) >= 1 else 'lt0'}"
