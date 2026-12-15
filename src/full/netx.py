"""P1 network extraction: one feature JSON and one per-packet row store per sandbox run.

    python -I src/full/netx.py network  --jobs 64            # all runs of runs.csv (14 972 paired + 288 pcap-only)
    python -I src/full/netx.py variants --jobs 90            # E8/E23 variants for S-rand val+test runs (from the row stores)
    python -I src/full/netx.py check    --n 300              # rebuild from the row store == tshark JSON?

Outputs (WORK/data/...):
    features/network/<md5>_<run>.json       src/feas/extract_network.py groups N1-N6 (+ corpus)
    features/network_rows/<md5>_<run>.tsv.gz per-packet rows (src/full/rows.py), for (p,p) augmentation
    features/network_var/<variant>/<md5>_<run>.json   variants (rows.VARIANTS), key `variant` + `seed`
    build/network_index.csv, build/network_var_index.csv   status per job
The paired pcaps are read from the v2 zip (one member at a time, written to a tmp file for tshark and
removed after). The pcap-only traces are read in place. Pcaps are data only: tshark parses them offline.
Variant RNG: random.Random(f"{seed}:{variant}:{stem}"), so each variant file is deterministic.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feas import extract_network as EN  # noqa: E402
from full import paths as P  # noqa: E402
from full import rows as R  # noqa: E402

FEAT = P.WORK / "data/features"
NET, ROWS, VAR = FEAT / "network", FEAT / "network_rows", FEAT / "network_var"
TMP = P.WORK / "tmp/p1net"


def runs_table() -> list[dict]:
    return list(csv.DictReader(open(P.BUILD / "runs.csv")))


def stem_of(r: dict) -> str:
    return r["filename"][:-5]


_Z: dict = {}


def _pcap_path(r: dict) -> tuple[str, bool]:
    """(path for tshark, is_tmp)."""
    if r["corpus"] == "pcaponly":
        return str(P.raw("pcaponly/pcaps") / r["filename"]), False
    zp = str(P.raw("iot_malware_pcap_dataset.zip"))
    if zp not in _Z:
        _Z[zp] = zipfile.ZipFile(zp)
    TMP.mkdir(parents=True, exist_ok=True)
    tmp = TMP / f"{os.getpid()}_{r['filename']}"
    with _Z[zp].open(P.PFX["pcap"] + r["filename"]) as src, open(tmp, "wb") as dst:
        while True:
            b = src.read(1 << 20)
            if not b:
                break
            dst.write(b)
    return str(tmp), True


def _net_job(r: dict):
    stem = stem_of(r)
    dst, rst = NET / f"{stem}.json", ROWS / f"{stem}.tsv.gz"
    if dst.exists() and rst.exists():
        js = json.load(open(dst))
        return stem, "skip_" + ("fatal" if "_fatal" in js else "ok"), js.get("n_packets"), js.get("n_kept"), 0.0, \
            js.get("_fatal", "")
    t = time.perf_counter()
    md5, run = stem.split("_", 1)
    path, is_tmp = "", False
    try:
        path, is_tmp = _pcap_path(r)
        feats = EN.extract_rows(R.store_tee(EN.tshark_stream(path), str(rst)))
        js = {"hash": md5, "run_id": run, "corpus": r["corpus"], **feats}
    except Exception as exc:  # noqa: BLE001  (one bad pcap must not stop the run)
        js = {"hash": md5, "run_id": run, "corpus": r["corpus"], "_fatal": f"{type(exc).__name__}: {exc}"[:200]}
    finally:
        if is_tmp and path:
            os.unlink(path)
    tmp = f"{dst}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(js, fh, separators=(",", ":"))
    os.replace(tmp, dst)
    return stem, "fatal" if "_fatal" in js else "ok", js.get("n_packets"), js.get("n_kept"), \
        round(time.perf_counter() - t, 3), js.get("_fatal", "")


def cmd_network(a):
    NET.mkdir(parents=True, exist_ok=True)
    ROWS.mkdir(parents=True, exist_ok=True)
    rows = runs_table()
    if a.limit:
        rows = rows[: a.limit] + [r for r in rows if r["corpus"] == "pcaponly"][:5]
    rows.sort(key=lambda r: -int(r["packets"] or 0))  # big pcaps first
    by = {stem_of(r): r for r in rows}
    st, out = Counter(), []
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (stem, s, npk, nk, dt, err) in enumerate(ex.map(_net_job, rows, chunksize=1)):
            st[s] += 1
            r = by[stem]
            out.append({"stem": stem, "corpus": r["corpus"], "md5": r["md5"], "run_id": r["run_id"], "status": s,
                        "n_packets": npk, "n_kept": nk, "scan_packets": r["packets"], "scan_kept": r["kept"],
                        "seconds": dt, "error": err})
            if s.endswith("fatal"):
                print("fatal", stem, err, file=sys.stderr)
            if i % 500 == 0:
                print(f"network {i}/{len(rows)} {dict(st)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    out.sort(key=lambda x: x["stem"])
    idx = P.BUILD / "network_index.csv"
    with open(str(idx) + ".part", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0]))
        w.writeheader()
        w.writerows(out)
    os.replace(str(idx) + ".part", idx)
    mism = sum(1 for x in out if x["n_packets"] is not None and str(x["n_packets"]) != x["scan_packets"])
    print(json.dumps({"runs": len(out), "status": st, "packets_differ_from_scan": mism,
                      "seconds": round(time.time() - t0)}), flush=True)


# ---------------------------------------------------------------- variants
def _var_job(args):
    stem, name, seed = args
    dst = VAR / name / f"{stem}.json"
    if dst.exists():
        return stem, name, "skip", 0.0
    t = time.perf_counter()
    base = json.load(open(NET / f"{stem}.json"))
    md5, run = stem.split("_", 1)
    try:
        n6 = base.get("N6") or {}
        rng = random.Random(f"{seed}:{name}:{stem}")
        it, kw = R.variant(R.read_store(str(ROWS / f"{stem}.tsv.gz")), name, rng, n6.get("t_first"), n6.get("t_last"))
        js = {"hash": md5, "run_id": run, "corpus": base.get("corpus", ""), "variant": name, "seed": seed,
              **EN.extract_rows(it, **kw)}
    except Exception as exc:  # noqa: BLE001
        js = {"hash": md5, "run_id": run, "variant": name, "seed": seed, "_fatal": f"{type(exc).__name__}: {exc}"[:200]}
    tmp = f"{dst}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(js, fh, separators=(",", ":"))
    os.replace(tmp, dst)
    return stem, name, "fatal" if "_fatal" in js else "ok", round(time.perf_counter() - t, 3)


def split_stems(split: str, parts: list[str]) -> list[str]:
    sp = json.load(open(P.SPLITS / f"{split}.json"))
    want = set()
    for p in parts:
        want |= set(sp[p].get("paired", [])) | set(sp[p].get("pcaponly", []))
    ok = {x["stem"] for x in csv.DictReader(open(P.BUILD / "network_index.csv")) if x["status"].endswith("ok")}
    return sorted(stem_of(r) for r in runs_table() if r["md5"] in want and stem_of(r) in ok)


def cmd_variants(a):
    names = a.variants.split(",") if a.variants else R.VARIANTS
    stems = split_stems(a.split, a.parts.split(","))
    if a.limit:
        stems = stems[: a.limit]
    size = {r["filename"][:-5]: int(r["packets"] or 0) for r in runs_table()}
    stems.sort(key=lambda s: -size.get(s, 0))
    for n in names:
        (VAR / n).mkdir(parents=True, exist_ok=True)
    jobs = [(s, n, a.seed) for s in stems for n in names]
    st, out = Counter(), []
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (stem, n, s, dt) in enumerate(ex.map(_var_job, jobs, chunksize=4)):
            st[s] += 1
            out.append({"stem": stem, "variant": n, "status": s, "seconds": dt})
            if i % 5000 == 0:
                print(f"variants {i}/{len(jobs)} {dict(st)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    out.sort(key=lambda x: (x["variant"], x["stem"]))
    idx = P.BUILD / "network_var_index.csv"
    with open(str(idx) + ".part", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["stem", "variant", "status", "seconds"])
        w.writeheader()
        w.writerows(out)
    os.replace(str(idx) + ".part", idx)
    print(json.dumps({"split": a.split, "parts": a.parts, "runs": len(stems), "variants": names, "status": st,
                      "seconds": round(time.time() - t0)}), flush=True)


# ---------------------------------------------------------------- check: store rebuild == tshark JSON
def _strip(js):
    return {k: v for k, v in js.items() if k not in ("_time_ms", "hash", "run_id", "corpus")}


def _check_job(stem):
    js = json.load(open(NET / f"{stem}.json"))
    if "_fatal" in js:
        return stem, None, []
    re_ = EN.extract_rows(R.read_store(str(ROWS / f"{stem}.tsv.gz")))
    a, b = _strip(js), _strip(json.loads(json.dumps(re_)))
    return stem, a == b, [k for k in a if a.get(k) != b.get(k)]


def cmd_check(a):
    stems = sorted(p.name[:-5] for p in NET.glob("*.json"))
    rng = random.Random(0)
    pick = rng.sample(stems, min(a.n, len(stems)))
    size = {r["filename"][:-5]: int(r["packets"] or 0) for r in runs_table()}
    pick += sorted(stems, key=lambda s: -size.get(s, 0))[:5]  # also the largest runs
    res = Counter()
    bad = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for stem, ok, diff in ex.map(_check_job, pick):
            res[str(ok)] += 1
            if ok is False:
                bad.append({"stem": stem, "groups": diff})
    rep = {"checked": len(pick), "result": res, "differ": bad[:50]}
    json.dump(rep, open(P.BUILD / "network_rows_check.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("network")
    n.add_argument("--jobs", type=int, default=64)
    n.add_argument("--limit", type=int, default=0)
    v = sub.add_parser("variants")
    v.add_argument("--jobs", type=int, default=90)
    v.add_argument("--split", default="s-rand")
    v.add_argument("--parts", default="val,test")
    v.add_argument("--variants", default="", help="comma list (default: rows.VARIANTS)")
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--limit", type=int, default=0)
    c = sub.add_parser("check")
    c.add_argument("--n", type=int, default=300)
    c.add_argument("--jobs", type=int, default=64)
    a = ap.parse_args()
    {"network": cmd_network, "variants": cmd_variants, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
