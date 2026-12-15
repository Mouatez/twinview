"""E8 early detection and E23 network evasion: edited network atoms of the test runs (CPU, offline pcaps).

    python -I src/full/robust/netvar.py build --views runs/<views dir> [--parts test] [--variants n1,...,dummy20]
        [--source store|pcap] [--seed 0] [--jobs 32] [--limit N] [--name f-srand]
    python -I src/full/robust/netvar.py check --views runs/<views dir> [--n 20] [--variants ...]

Runs: the network units of a xv_views.py views dir (units.jsonl), part --parts (default test).
Variants (src/full/rows.py VARIANTS): E8 early cuts n1, n3, n5, n10, n20 (first N kept packets) and t5, t10, t30,
t60 (first T seconds); E23 edits drop<p> (packet drop), noise<r> (sandbox noise re-added at ratio r), pad<B>
(random payload padding), frag<k> (payload fragmentation), jitter<s> (timing jitter), dummy<k> (k dummy flows).
Plus "base" (no edit: must give the atoms of the main cache).
Sources (both offline, nothing is run):
  store  the per-packet row store data/features/network_rows/<stem>.tsv.gz (rows.read_store). netx.py check
         shows extract_rows(read_store(f)) == extract(pcap); so a row edit = the same edit on a copy of the pcap.
  pcap   a copy of the pcap from the v2 zip in WORK/tmp/robust (as netx.py), parsed by tshark
         (extract_network.tshark_stream), noise flag set by feas/noise.is_noise, the same row edits, then the
         copy is deleted.
RNG per job: random.Random(f"{seed}:{variant}:{stem}") (the netx.py rule, so store variants equal the files in
data/features/network_var/ for seed 0). Features: extract_network.extract_rows; atoms: study/atoms.network_atoms
(no row store read, so no N8/N9/NB1; the spec network atoms are N2.raw, N2.masked, N3.mix).

Output (new dir, never reused): WORK/runs/<YYYY-MM-DD-HHMM>-robust-net-<name>/ with
  cache/network.jsonl.gz + cache/meta.json   atom rows {"unit": "<stem>@<variant>", "corpus", "atoms"}
  units.json      xembed direct list {"network": [...], "meta": {unit: {stem, variant, kind, bin, part, half,
                  family, isa, active, n_kept}}} -> xembed.py prep <run> --units units.json --cache cache
  status.csv      stem, variant, status, n_packets, n_kept, seconds
  config.json (args, git commit, seed, views, run list sha256), log.txt, done.json
check: rebuild "base" and a few variants from the store and from the pcap copy, compare atoms (and base with
the main cache); writes WORK/runs/<...>-robust-netcheck/check.json.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from feas import extract_network as EN  # noqa: E402
from full import paths as P  # noqa: E402
from full import rows as R  # noqa: E402

ROWS = P.WORK / "data/features/network_rows"
NET = P.WORK / "data/features/network"
TMP = P.WORK / "tmp/robust"
RUNS = Path(os.environ.get("RUNS", P.WORK / "runs"))
SPEC_ATOMS = ("N2.raw", "N2.masked", "N3.mix")
EARLY = {"n", "t"}


def git_hash() -> str:
    import subprocess
    root = Path(__file__).resolve().parents[3]
    try:
        h = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=10).stdout.strip()
        if h:
            return h
    except (OSError, subprocess.SubprocessError):
        pass
    p = root / "GIT_COMMIT"
    return p.read_text().strip() if p.exists() else "unknown"


def new_run(kind: str, name: str) -> Path:
    base = RUNS / f"{time.strftime('%Y-%m-%d-%H%M')}-{kind}-{name}"
    d, i = base, 1
    while True:
        try:
            d.mkdir(parents=True)
            return d
        except FileExistsError:
            i += 1
            d = Path(f"{base}-{i}")


def logger(run: Path):
    fh = open(run / "log.txt", "a")

    def log(*x):
        m = time.strftime("%H:%M:%S ") + " ".join(map(str, x))
        print(m, flush=True)
        fh.write(m + "\n")
        fh.flush()
    return log


# ---------------------------------------------------------------- row sources
_Z: dict = {}


def pcap_rows(stem: str):
    """Rows of a pcap copy (from the v2 zip, deleted after the parse); `_noise` set by the noise filter."""
    from feas.noise import is_noise
    zp = str(P.raw("iot_malware_pcap_dataset.zip"))
    if zp not in _Z:
        _Z[zp] = zipfile.ZipFile(zp)
    TMP.mkdir(parents=True, exist_ok=True)
    tmp = TMP / f"{os.getpid()}_{stem}.pcap"
    with _Z[zp].open(P.PFX["pcap"] + stem + ".pcap") as src, open(tmp, "wb") as dst:
        while True:
            b = src.read(1 << 20)
            if not b:
                break
            dst.write(b)
    try:
        rows = []
        for r in EN.tshark_stream(str(tmp)):
            r["_noise"] = is_noise(r)
            rows.append(r)
    finally:
        tmp.unlink()
    return rows


def variant_js(stem: str, name: str, seed: int, source: str, base: dict, rows=None) -> dict:
    """Feature JSON of one variant (extract_rows on the edited rows)."""
    if rows is None:
        rows = list(R.read_store(str(ROWS / f"{stem}.tsv.gz"))) if source == "store" else pcap_rows(stem)
    rows = [dict(r) for r in rows]  # edits may change row dicts: each variant gets its own copy
    if name == "base":
        return EN.extract_rows(iter(rows))
    n6 = base.get("N6") or {}
    rng = random.Random(f"{seed}:{name}:{stem}")
    it, kw = R.variant(iter(rows), name, rng, n6.get("t_first"), n6.get("t_last"))
    return EN.extract_rows(it, **kw)


def atoms_of(js: dict) -> dict:
    from full.study import atoms as AT
    A = AT.network_atoms(js, "__no_store__", n9=False)
    return {a: [list(x) for x in A.get(a, [])] for a in SPEC_ATOMS}


def _job(args):
    stem, names, seed, source = args
    out = []
    try:
        base = json.load(open(NET / f"{stem}.json"))
        rows = list(R.read_store(str(ROWS / f"{stem}.tsv.gz"))) if source == "store" else pcap_rows(stem)
    except Exception as exc:  # noqa: BLE001
        return [(stem, n, "fatal", None, None, 0.0, f"{type(exc).__name__}: {exc}"[:200]) for n in names]
    for n in names:
        t1 = time.perf_counter()
        try:
            js = variant_js(stem, n, seed, source, base, rows)
            out.append((stem, n, "ok", js.get("n_packets"), js.get("n_kept"), round(time.perf_counter() - t1, 3),
                        json.dumps({"unit": f"{stem}@{n}", "corpus": "paired", "n_kept": js.get("n_kept", 0),
                                    "atoms": atoms_of(js)}, ensure_ascii=False)))
        except Exception as exc:  # noqa: BLE001
            out.append((stem, n, "fatal", None, None, 0.0, f"{type(exc).__name__}: {exc}"[:200]))
    return out


def test_runs(views: Path, parts: set) -> list[dict]:
    return [u for u in (json.loads(x) for x in open(views / "units.jsonl"))
            if u["view"] == "network" and u["part"] in parts]


def cmd_build(a):
    views = Path(a.views)
    names = a.variants.split(",") if a.variants else ["base"] + R.VARIANTS
    U = test_runs(views, set(a.parts.split(",")))
    if a.limit:
        U = U[: a.limit]
    run = new_run("robust-net", a.name or views.name.split("-xv-views-")[-1])
    log = logger(run)
    (run / "cache").mkdir()
    lst = "\n".join(sorted(u["unit"] for u in U)).encode()
    json.dump({"kind": "robust-net", "args": vars(a), "git": git_hash(), "seed": a.seed, "views": str(views.resolve()),
               "variants": names, "n_runs": len(U), "runs_sha256": hashlib.sha256(lst).hexdigest(),
               "atoms": SPEC_ATOMS, "host": os.uname().nodename, "started": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(run / "config.json", "w"), indent=1)
    log(f"{len(U)} runs x {len(names)} variants, source {a.source} -> {run}")
    by = {u["unit"]: u for u in U}
    size = {r["filename"][:-5]: int(r["packets"] or 0) for r in csv.DictReader(open(P.BUILD / "runs.csv"))}
    stems = sorted(by, key=lambda s: -size.get(s, 0))
    t0 = time.time()
    st, meta, ids = Counter(), {}, []
    with gzip.open(run / "cache/network.jsonl.gz", "wt") as fh, open(run / "status.csv", "w", newline="") as sf, \
            ProcessPoolExecutor(a.jobs) as ex:
        w = csv.writer(sf)
        w.writerow(["stem", "variant", "status", "n_packets", "n_kept", "seconds", "error"])
        for i, res in enumerate(ex.map(_job, [(s, names, a.seed, a.source) for s in stems], chunksize=2)):
            for stem, n, s, npk, nk, dt, line in res:
                st[s] += 1
                w.writerow([stem, n, s, npk, nk, dt, "" if s == "ok" else line])
                if s != "ok":
                    continue
                fh.write(line + "\n")
                u = by[stem]
                uid = f"{stem}@{n}"
                ids.append(uid)
                meta[uid] = {"stem": stem, "variant": n, "kind": "base" if n == "base" else
                             "early" if R.VAR_RE.match(n).group(1) in EARLY else "edit",
                             "bin": u["bin"], "md5": u["md5"], "part": u["part"], "half": u.get("half", ""),
                             "family": u.get("family", ""), "isa": u.get("isa", ""), "active": u.get("active"),
                             "campaign": u.get("campaign", ""), "n_kept": nk}
            if i % 200 == 0:
                log(f"{i}/{len(stems)} runs {dict(st)} {time.time() - t0:.0f}s")
    json.dump({"built": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "robust-net", "network_units": len(ids),
               "atoms": list(SPEC_ATOMS), "variants": names, "source": a.source}, open(run / "cache/meta.json", "w"),
              indent=1)
    json.dump({"network": sorted(ids), "meta": meta}, open(run / "units.json", "w"))
    done = {"status": dict(st), "units": len(ids), "seconds": round(time.time() - t0)}
    json.dump(done, open(run / "done.json", "w"), indent=1)
    log(f"done {done}")
    print(run)


def _check_job(args):
    stem, names, seed = args
    base = json.load(open(NET / f"{stem}.json"))
    rs = list(R.read_store(str(ROWS / f"{stem}.tsv.gz")))
    rp = pcap_rows(stem)
    out = {}
    for n in names:
        a1 = atoms_of(variant_js(stem, n, seed, "store", base, rs))
        a2 = atoms_of(variant_js(stem, n, seed, "pcap", base, rp))
        out[n] = {"equal": a1 == a2, "differ": [k for k in a1 if a1[k] != a2.get(k)]}
    return stem, out, atoms_of(variant_js(stem, "base", seed, "store", base, rs))


def cmd_check(a):
    views = Path(a.views)
    names = a.variants.split(",") if a.variants else ["base", "n5", "t30", "drop0.3", "noise0.5", "pad256", "frag2",
                                                       "jitter2", "dummy5"]
    U = test_runs(views, {"test"})
    rng = random.Random(0)
    act = [u["unit"] for u in U if u.get("active")]
    pick = rng.sample(act, min(a.n // 2, len(act))) + rng.sample([u["unit"] for u in U], min(a.n - a.n // 2, len(U)))
    run = new_run("robust-netcheck", views.name.split("-xv-views-")[-1])
    log = logger(run)
    cache = Path(json.load(open(views / "config.json"))["atoms_cache"])
    main = {}
    with gzip.open(cache / "network.jsonl.gz", "rt") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r["unit"] in pick:
                main[r["unit"]] = {k: r["atoms"].get(k, []) for k in SPEC_ATOMS}
    res, agg = {}, Counter()
    with ProcessPoolExecutor(a.jobs) as ex:
        for stem, out, base in ex.map(_check_job, [(s, names, a.seed) for s in pick]):
            out["base_vs_main_cache"] = {"equal": base == main.get(stem)}
            res[stem] = out
            for n, v in out.items():
                agg[(n, v["equal"])] += 1
    rep = {"git": git_hash(), "runs": len(pick), "variants": names,
           "equal": {n: agg[(n, True)] for n in names + ["base_vs_main_cache"]},
           "per_run": res}
    json.dump(rep, open(run / "check.json", "w"), indent=1)
    log(json.dumps(rep["equal"]))
    print(run)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--views", required=True)
    b.add_argument("--parts", default="test")
    b.add_argument("--variants", default="", help="comma list (default: base + rows.VARIANTS)")
    b.add_argument("--source", default="store", choices=("store", "pcap"))
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--jobs", type=int, default=32)
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--name", default=None)
    c = sub.add_parser("check")
    c.add_argument("--views", required=True)
    c.add_argument("--variants", default="")
    c.add_argument("--n", type=int, default=20)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--jobs", type=int, default=20)
    a = ap.parse_args()
    {"build": cmd_build, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
