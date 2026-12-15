"""P1 spot check: P1 feature JSON == fresh output of the feasibility extractors on the same samples.

    python -I src/full/p1spot.py --old <dir> --n 20      -> build/p1_spot.json

<dir> holds the feasibility versions of extract_static.py, extract_network.py and noise.py (git show
7738555^:src/feas/<f>), so the check also covers the P1 refactor of these files. The check writes each
sample (zip member, mode 0400) or pcap to WORK/tmp/p1spot for one call and removes it after. Static
samples: n random rows of static_index.csv per status ok/err, spread over the corpora (seed 0), plus 2
iotmalx_unpacked rows (bytes from `upx -d`, re-hashed). Network: n random runs of network_index.csv
(seed 0), plus the 2 largest. Nothing is executed: the extractors parse bytes; tshark reads the pcap.
Compared: all keys except `_time_ms` (timing).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import random
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full import paths as P  # noqa: E402
from full import statx  # noqa: E402

FEAT = P.WORK / "data/features"
TMP = P.WORK / "tmp/p1spot"


def load_old(d: Path):
    sys.path.insert(0, str(d))  # extract_network imports `noise` from its own dir
    mods = {}
    for name in ("extract_static", "extract_network"):
        spec = importlib.util.spec_from_file_location(f"old_{name}", d / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        mods[name] = m
    return mods


def _strip(js):
    return {k: v for k, v in json.loads(json.dumps(js)).items() if k not in ("_time_ms",)}


def _diff(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def _tmpfile(data: bytes, name: str) -> Path:
    TMP.mkdir(parents=True, exist_ok=True)
    p = TMP / name
    with open(p, "wb") as fh:
        fh.write(data)
    p.chmod(0o400)
    return p


def _rm(p: Path):
    if p.exists():
        p.chmod(0o600)
        p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    old = load_old(Path(a.old))
    rng = random.Random(0)
    man = {(r["corpus"], r["id"]): r for r in csv.DictReader(open(P.BUILD / "manifest.csv"))}
    sidx = [r for r in csv.DictReader(open(P.BUILD / "static_index.csv")) if r["status"] in ("ok", "err")]
    plain = [r for r in sidx if r["corpus"] != "iotmalx_unpacked"]
    pick = rng.sample(plain, a.n - 2) + rng.sample([r for r in sidx if r["corpus"] == "iotmalx_unpacked"], 2)
    res = {"static": [], "network": []}
    zs: dict = {}
    for r in pick:
        m = man[(r["corpus"], r["id"])]
        if r["corpus"] == "iotmalx_unpacked":
            src = man[("iotmalx_packed", m["pair"])]
            zn, mem = src["zip"], src["member"]
        else:
            zn, mem = m["zip"], m["member"]
        if zn not in zs:
            zs[zn] = zipfile.ZipFile(P.raw(zn))
        data = zs[zn].read(mem)
        if r["corpus"] == "iotmalx_unpacked":
            data, rc, msg = statx.upx_d(data, "spot")
            assert data is not None, (r["id"], rc, msg)
        f = _tmpfile(data, r["sha256"])
        try:
            fresh = _strip({"hash": r["sha256"], **old["extract_static"].extract(str(f))})
        finally:
            _rm(f)
        p1 = _strip(json.load(open(FEAT / "static" / f"{r['sha256']}.json")))
        d = _diff(p1, fresh)
        res["static"].append({"corpus": r["corpus"], "id": r["id"], "sha256": r["sha256"], "equal": not d, "diff": d})
    nidx = [r for r in csv.DictReader(open(P.BUILD / "network_index.csv")) if r["status"].endswith("ok")]
    big = sorted(nidx, key=lambda r: -int(r["n_packets"] or 0))[:2]
    for r in rng.sample(nidx, a.n - 2) + big:
        if r["corpus"] == "pcaponly":
            f, tmp = P.raw("pcaponly/pcaps") / f"{r['stem']}.pcap", False
        else:
            if "pz" not in zs:
                zs["pz"] = zipfile.ZipFile(P.raw("iot_malware_pcap_dataset.zip"))
            f, tmp = _tmpfile(zs["pz"].read(P.PFX["pcap"] + r["stem"] + ".pcap"), r["stem"] + ".pcap"), True
        try:
            fresh = _strip({"hash": r["md5"], "run_id": r["run_id"], "corpus": r["corpus"],
                            **old["extract_network"].extract(str(f))})
        finally:
            if tmp:
                _rm(f)
        p1 = _strip(json.load(open(FEAT / "network" / f"{r['stem']}.json")))
        d = _diff(p1, fresh)
        res["network"].append({"stem": r["stem"], "corpus": r["corpus"], "n_packets": r["n_packets"],
                               "equal": not d, "diff": d})
    summ = {v: f"{sum(x['equal'] for x in res[v])}/{len(res[v])} equal" for v in res}
    rep = {"summary": summ, **res}
    json.dump(rep, open(P.BUILD / "p1_spot.json", "w"), indent=1)
    print(json.dumps(rep["summary"]))
    for v in res:
        for x in res[v]:
            if not x["equal"]:
                print(v, x)


if __name__ == "__main__":
    main()
