"""P1 static extraction: src/feas/extract_static.py on every manifest row with a binary.

    python -I src/full/statx.py --jobs 90 [--corpora paired,iotmal,...] [--limit N]

Input: the members of the raw zips (manifest columns `zip`, `member`), read into memory in the worker.
Nothing is written to disk except for `upx -d`, and nothing is executed.
iotmalx_unpacked: the worker reads the packed original (the member of the paired iotmalx_packed row),
writes it to a tmp file (mode 0400) and runs `upx -d -o <out> <in>` (static decompression by the UPX
tool; the sample does not run). It records the exit code and the first error line, and compares
sha256(out) with the iotmalx dump sha256 (manifest id). The static JSON is made from the `upx -d` output.

Output: WORK/data/features/static/<sha256>.json, where sha256 is the hash of the analysed bytes (so a
file that is in two corpora is extracted once). build/static_index.csv has one row per manifest row:
corpus, id, sha256 (analysed bytes), sha_match (the bytes hash to the manifest sha256), status
(ok | err = some group failed | fatal = no JSON | noelf = no ELF header | upx_fail), err_groups,
upx_rc, upx_msg, seconds. A sample "fails" (p1_stats.json) when status is fatal, noelf or upx_fail.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feas import extract_static as ES  # noqa: E402
from full import paths as P  # noqa: E402

OUT = P.WORK / "data/features/static"
TMP = P.WORK / "tmp/p1upx"
CORPORA = ["paired", "iotmal", "msrc", "mollvm", "iotobf", "iotfw", "iotmalx_packed", "iotmalx_unpacked"]
UPX_TIMEOUT = 120

_Z: dict = {}


def _read(zname: str, member: str) -> bytes:
    if zname not in _Z:
        _Z[zname] = zipfile.ZipFile(P.raw(zname))
    return _Z[zname].read(member)


def _status_of(js: dict) -> tuple[str, str]:
    if "_fatal" in js:
        return "fatal", ""
    errs = js.get("_errors") or {}
    if "S1_raw" in errs:
        return "noelf", ",".join(sorted(errs))
    return ("err" if errs else "ok"), ",".join(sorted(errs))


def _write(js: dict, dst: Path):
    tmp = f"{dst}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(js, fh, separators=(",", ":"))
    os.replace(tmp, dst)


def upx_d(data: bytes, tag: str) -> tuple[bytes | None, int, str]:
    """Static `upx -d` on bytes -> (unpacked bytes or None, exit code, message)."""
    TMP.mkdir(parents=True, exist_ok=True)
    src, dst = TMP / f"{os.getpid()}_{tag}.in", TMP / f"{os.getpid()}_{tag}.out"
    for p in (src, dst):
        if p.exists():
            p.chmod(0o600)
            p.unlink()
    try:
        with open(src, "wb") as fh:
            fh.write(data)
        src.chmod(0o400)
        p = subprocess.run(["upx", "-d", "-q", "--no-color", "-o", str(dst), str(src)], capture_output=True,
                           timeout=UPX_TIMEOUT, stdin=subprocess.DEVNULL)
        msg = (p.stderr or p.stdout).decode("utf-8", "replace").strip().splitlines()
        msg = next((m for m in msg if "Exception" in m or "error" in m.lower()), msg[-1] if msg else "")
        out = dst.read_bytes() if p.returncode == 0 and dst.exists() else None
        return out, p.returncode, msg[:200]
    except subprocess.TimeoutExpired:
        return None, -9, "timeout"
    finally:
        for p in (src, dst):
            if p.exists():
                p.chmod(0o600)
                p.unlink()


def _job(r: dict) -> dict:
    t = time.perf_counter()
    res = {"corpus": r["corpus"], "id": r["id"], "sha256": "", "sha_match": "", "status": "", "err_groups": "",
           "upx_rc": "", "upx_msg": "", "seconds": 0.0}
    try:
        if r["corpus"] == "iotmalx_unpacked":
            data, rc, msg = upx_d(_read(r["_src_zip"], r["_src_member"]), r["id"][:16])
            res.update(upx_rc=rc, upx_msg=msg)
            if data is None:
                res.update(status="upx_fail", seconds=round(time.perf_counter() - t, 3))
                return res
        else:
            data = _read(r["zip"], r["member"])
        sha = hashlib.sha256(data).hexdigest()
        res.update(sha256=sha, sha_match=int(sha == r["sha256"]))
        dst = OUT / f"{sha}.json"
        if dst.exists():
            js = json.load(open(dst))
            res["status"], res["err_groups"] = _status_of(js)
            res["seconds"] = round(time.perf_counter() - t, 3)
            return res
        try:
            js = {"hash": sha, **ES.extract_bytes(data)}
        except Exception as exc:  # noqa: BLE001
            js = {"hash": sha, "_fatal": f"{type(exc).__name__}: {exc}"[:200]}
        _write(js, dst)
        res["status"], res["err_groups"] = _status_of(js)
    except Exception as exc:  # noqa: BLE001  (zip read error etc.)
        res.update(status="fatal", upx_msg=f"{type(exc).__name__}: {exc}"[:200])
    res["seconds"] = round(time.perf_counter() - t, 3)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=90)
    ap.add_argument("--corpora", default=",".join(CORPORA))
    ap.add_argument("--limit", type=int, default=0, help="first N rows per corpus (smoke test)")
    ap.add_argument("--index", default=str(P.BUILD / "static_index.csv"))
    a = ap.parse_args()
    want = a.corpora.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(open(P.BUILD / "manifest.csv")) if r["corpus"] in want or
            (r["corpus"] == "iotmalx_packed" and "iotmalx_unpacked" in want)]
    packed = {r["id"]: r for r in rows if r["corpus"] == "iotmalx_packed"}
    for r in rows:
        if r["corpus"] == "iotmalx_unpacked":
            src = packed[r["pair"]]
            r["_src_zip"], r["_src_member"] = src["zip"], src["member"]
    rows = [r for r in rows if r["corpus"] in want]
    if a.limit:
        per, sel = Counter(), []
        for r in rows:
            if per[r["corpus"]] < a.limit:
                per[r["corpus"]] += 1
                sel.append(r)
        rows = sel
    # interleave corpora so that the slow ones (upx, big iotfw ELF) spread over the run
    rows.sort(key=lambda r: hashlib.md5(r["id"].encode()).hexdigest())
    st, out = Counter(), []
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, res in enumerate(ex.map(_job, rows, chunksize=8)):
            st[(res["corpus"], res["status"])] += 1
            out.append(res)
            if i % 5000 == 0:
                print(f"static {i}/{len(rows)} {time.time() - t0:.0f}s "
                      f"{dict(Counter(s for (_, s) in st.elements()))}", file=sys.stderr, flush=True)
    out.sort(key=lambda x: (x["corpus"], x["id"]))
    idx = Path(a.index)
    with open(str(idx) + ".part", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0]))
        w.writeheader()
        w.writerows(out)
    os.replace(str(idx) + ".part", idx)
    summ = {c: dict(Counter(x["status"] for x in out if x["corpus"] == c)) for c in want}
    print(json.dumps({"rows": len(out), "by_corpus": summ, "seconds": round(time.time() - t0)}, indent=1), flush=True)


if __name__ == "__main__":
    main()
