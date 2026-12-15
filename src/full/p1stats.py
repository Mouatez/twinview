"""P1 statistics: failure rates per corpus and view, iotmalx `upx -d` result, token statistics, disk use.

    python -I src/full/p1stats.py --jobs 90     -> build/p1_stats.json

Failure (exit check of plan §12 P1: < 1 % per corpus): static status fatal, noelf or upx_fail
(src/full/statx.py); network status fatal (src/full/netx.py). A static JSON with a failed group
(status err) is not a failure; the group errors are counted apart.
Token statistics come from the texts (src/full/texts.py): n_tokens (final text), n_need (before
truncation) and the share of truncated texts, per spec, corpus and view.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full import paths as P  # noqa: E402

FEAT = P.WORK / "data/features"
TEXTS = P.WORK / "data/texts"
FAILS = {"fatal", "noelf", "upx_fail"}


def q(xs, ps=(0.5, 0.9, 0.99, 1.0)):
    if not xs:
        return None
    s = sorted(xs)
    return [s[min(len(s) - 1, int(p * (len(s) - 1)))] for p in ps]


def _s5(sha):
    try:
        js = json.load(open(FEAT / "static" / f"{sha}.json"))
    except (OSError, ValueError):
        return sha, None, None, None
    s5 = js.get("S5") or {}
    s1 = js.get("S1") or {}
    return sha, s5.get("mode"), s1.get("machine"), sorted((js.get("_errors") or {}))


def static_stats(jobs: int) -> dict:
    idx = list(csv.DictReader(open(P.BUILD / "static_index.csv")))
    shas = sorted({r["sha256"] for r in idx if r["sha256"] and r["status"] not in FAILS})
    with ProcessPoolExecutor(jobs) as ex:
        info = {sha: (m, mach, e) for sha, m, mach, e in ex.map(_s5, shas, chunksize=256)}
    out = {}
    by = defaultdict(list)
    for r in idx:
        by[r["corpus"]].append(r)
    for c, rs in sorted(by.items()):
        st = Counter(r["status"] for r in rs)
        fail = sum(st[s] for s in FAILS)
        modes = Counter(info.get(r["sha256"], (None,))[0] for r in rs if r["status"] not in FAILS)
        unsup = Counter(info[r["sha256"]][1] for r in rs if r["status"] not in FAILS and
                        info.get(r["sha256"], (None,))[0] == "unsupported")
        errg = Counter(g for r in rs if r["status"] == "err" for g in r["err_groups"].split(",") if g)
        secs = [float(r["seconds"]) for r in rs if r["seconds"]]
        out[c] = {"n": len(rs), "status": dict(st), "failed": fail, "fail_rate": round(fail / max(1, len(rs)), 5),
                  "pass_1pct": fail / max(1, len(rs)) < 0.01, "group_errors": dict(errg),
                  "s5_mode": {str(k): v for k, v in modes.items()}, "s5_unsupported_machine": dict(unsup),
                  "sha_mismatch": sum(r["sha_match"] == "0" for r in rs),
                  "seconds_q50_q90_q99_max": q(secs)}
    return out


def upx_stats() -> dict:
    rs = [r for r in csv.DictReader(open(P.BUILD / "static_index.csv")) if r["corpus"] == "iotmalx_unpacked"]
    ok = [r for r in rs if r["status"] != "upx_fail"]
    return {"n": len(rs), "upx_ok": len(ok), "upx_fail": len(rs) - len(ok),
            "upx_ok_rate": round(len(ok) / max(1, len(rs)), 5),
            "sha_match": sum(r["sha_match"] == "1" for r in ok),
            "sha_match_rate_of_ok": round(sum(r["sha_match"] == "1" for r in ok) / max(1, len(ok)), 5),
            "sha_match_rate_of_all": round(sum(r["sha_match"] == "1" for r in ok) / max(1, len(rs)), 5),
            "exit_codes": dict(Counter(r["upx_rc"] for r in rs)),
            "fail_messages": Counter(r["upx_msg"][:80] for r in rs if r["status"] == "upx_fail").most_common(10)}


def network_stats() -> dict:
    idx = list(csv.DictReader(open(P.BUILD / "network_index.csv")))
    out = {}
    for c in sorted({r["corpus"] for r in idx}):
        rs = [r for r in idx if r["corpus"] == c]
        st = Counter(r["status"].replace("skip_", "") for r in rs)
        secs = [float(r["seconds"]) for r in rs if r["seconds"] and float(r["seconds"]) > 0]
        out[c] = {"n": len(rs), "status": dict(st), "failed": st["fatal"],
                  "fail_rate": round(st["fatal"] / max(1, len(rs)), 5), "pass_1pct": st["fatal"] / max(1, len(rs)) < 0.01,
                  "packets_differ_from_p0_scan": sum(r["n_packets"] != r["scan_packets"] for r in rs if r["n_packets"]),
                  "seconds_q50_q90_q99_max": q(secs), "seconds_sum": round(sum(secs))}
    vp = P.BUILD / "network_var_index.csv"
    if vp.exists():
        v = list(csv.DictReader(open(vp)))
        out["variants"] = {"n": len(v), "status": dict(Counter(r["status"] for r in v)),
                           "runs": len({r["stem"] for r in v}), "variants": len({r["variant"] for r in v})}
    ck = P.BUILD / "network_rows_check.json"
    if ck.exists():
        out["row_store_check"] = json.load(open(ck))
    return out


def _tok(path):
    per = defaultdict(lambda: {"tok": [], "need": [], "trunc": 0, "n": 0})
    for ln in open(path):
        r = json.loads(ln)
        d = per[r["corpus"]]
        d["tok"].append(r["n_tokens"])
        d["need"].append(r["n_need"])
        d["trunc"] += bool(r["trunc"])
        d["n"] += 1
    return path.stem, {c: {"n": d["n"], "n_tokens_q50_q90_q99_max": q(d["tok"]),
                           "n_need_q50_q90_q99_max": q(d["need"]), "trunc_share": round(d["trunc"] / max(1, d["n"]), 4),
                           "need_gt_256": round(sum(x > 256 for x in d["need"]) / max(1, d["n"]), 4),
                           "need_gt_512": round(sum(x > 512 for x in d["need"]) / max(1, d["n"]), 4),
                           "need_gt_1024": round(sum(x > 1024 for x in d["need"]) / max(1, d["n"]), 4)}
                       for c, d in sorted(per.items())}


def token_stats(jobs: int) -> dict:
    files = sorted(TEXTS.glob("*.jsonl"))
    with ProcessPoolExecutor(min(jobs, max(1, len(files)))) as ex:
        res = dict(ex.map(_tok, files))
    meta = {}
    for f in files:
        m = f.with_suffix(".meta.json")
        if m.exists():
            meta[f.stem] = json.load(open(m)).get("token_count")
    return {"token_count": sorted(set(meta.values())), "specs": res}


def disk() -> dict:
    out = {}
    for p in ["data/features/static", "data/features/network", "data/features/network_rows",
              "data/features/network_var", "data/texts", "data/build"]:
        d = P.WORK / p
        if d.exists():
            out[p] = subprocess.run(["du", "-sh", str(d)], capture_output=True, text=True).stdout.split()[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=90)
    a = ap.parse_args()
    rep = {"static": static_stats(a.jobs), "iotmalx_upx": upx_stats(), "network": network_stats(),
           "tokens": token_stats(a.jobs), "disk": disk()}
    fails = {f"static/{c}": v["fail_rate"] for c, v in rep["static"].items() if not v["pass_1pct"]}
    fails.update({f"network/{c}": v["fail_rate"] for c, v in rep["network"].items()
                  if isinstance(v, dict) and "pass_1pct" in v and not v["pass_1pct"]})
    rep["exit_check"] = {"rule": "failed < 1 % per corpus and view", "fails": fails, "pass": not fails}
    json.dump(rep, open(P.BUILD / "p1_stats.json", "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("exit_check", "iotmalx_upx", "disk")}, indent=1))


if __name__ == "__main__":
    main()
