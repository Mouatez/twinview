"""L3 cross-view shortcut: string-match retrieval without learning on D-small.

    python -I src/full/study/xview.py [--gallery val|all]

Query = a paired D-small binary with >= 1 active run; gallery = the active runs of the query set (study-val,
or all D-small paired). Score = Jaccard of token sets:
  static  : IPs, domain names and ports found in S3 (categories ip, domain, url, other and the xor-decoded
            copy; ports only as "ip:port" or "host:port" or "port <n>").
  network : N1 query names; N2.raw IPs and ports; N2.scan ports; N5 payloads, both the text and the hex
            fields decoded to bytes (the P1 review: IPs and names inside out_hex/in_hex).
Variants: raw (ip + dom + port); net16 (IPs -> /16, names removed); c2mask (IPs and names removed, also
from the hex payloads: ports only); ipdom (ip + dom, no ports).
Rank = 1 + gallery non-positives above the best positive + 0.5 x ties (as src/feas/evaluate.py; exact
float compare), gallery full and same-ISA. MRR, R@1 share (rank == 1 exactly), share with a nonzero score
on a positive. Outputs: ranks.csv, tokens.jsonl.gz, metrics.json, ids.csv.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import ipaddress
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402
from full.study import leakutil as U  # noqa: E402

IP = re.compile(r"(?<![\d.])((?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3})(?::(\d{1,5}))?(?![\d.])")
DOM = re.compile(r"(?<![A-Za-z0-9\-.])((?:[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?\.)+"
                 r"(?:com|net|org|info|biz|ru|cn|xyz|top|tk|ml|ga|cf|gq|pw|cc|me|io|us|uk|de|nl|su|ws|online|"
                 r"site|club|fun|space|win|ir|br|in|eu|to|ly|co|tv|onion|duckdns\.org|ddns\.net|no-ip\.org|"
                 r"[a-z]{2,6}))(?::(\d{1,5}))?(?![A-Za-z0-9\-])", re.I)
PORTW = re.compile(r"\bport\s*[:=]?\s*(\d{1,5})\b", re.I)
HEX = re.compile(r"^[0-9a-fA-F]{8,}$")
NOTDOM = {"busybox", "libc.so", "ld.so"}
VARIANTS = ["raw", "net16", "c2mask", "ipdom"]


def _ok_ip(s):
    try:
        a = ipaddress.ip_address(s)
        return not (a.is_unspecified or a.is_loopback or a.is_multicast or str(a).endswith(".255"))
    except ValueError:
        return False


def toks_from_text(s: str, out: set):
    for ip, port in IP.findall(s):
        if _ok_ip(ip):
            out.add(f"ip:{ip}")
            if port:
                out.add(f"port:{int(port)}")
    for d, port in DOM.findall(s):
        d = d.lower().rstrip(".")
        if d in NOTDOM or d.split(".")[-1] in ("so", "c", "h", "o", "sh", "txt", "conf", "log", "pid", "bin", "py"):
            continue
        if re.fullmatch(r"[\d.]+", d):
            continue
        out.add(f"dom:{d}")
        if port:
            out.add(f"port:{int(port)}")
    for p in PORTW.findall(s):
        out.add(f"port:{int(p)}")


def static_tokens(js: dict) -> set:
    out: set = set()
    s3 = js.get("S3") or {}
    for blk in (s3.get("cats") or {}, (s3.get("decoded") or {}).get("cats") or {}):
        for c in ("ip", "domain", "url", "other", "shell", "path"):
            for x in blk.get(c) or []:
                toks_from_text(x, out)
    return out


def _walk(x, out_txt: list):
    if isinstance(x, dict):
        for k, v in x.items():
            if isinstance(v, str) and k.endswith("_hex") and HEX.match(v or "x"):
                try:
                    out_txt.append(bytes.fromhex(v[: len(v) // 2 * 2]).decode("latin-1"))
                except ValueError:
                    pass
            else:
                _walk(v, out_txt)
    elif isinstance(x, list):
        for v in x:
            _walk(v, out_txt)
    elif isinstance(x, str):
        out_txt.append(x)


def net_tokens(js: dict) -> set:
    out: set = set()
    for q in (js.get("N1") or {}).get("queries") or []:
        name = (q[0] if isinstance(q, list) else str(q)).lower().rstrip(".")
        out.add(f"dom:{name}")
    n2 = js.get("N2") or {}
    for e in n2.get("raw") or []:
        if _ok_ip(str(e.get("ip"))) and e.get("type") != "private":
            out.add(f"ip:{e.get('ip')}")
        out.add(f"port:{e.get('port')}")
    for e in n2.get("scan") or []:
        out.add(f"port:{e.get('port')}")
    txt: list = []
    _walk(js.get("N5") or {}, txt)
    for s in txt:
        toks_from_text(s, out)
    return out


def variant(t: set, v: str) -> frozenset:
    if v == "raw":
        return frozenset(t)
    if v == "ipdom":
        return frozenset(x for x in t if not x.startswith("port:"))
    if v == "c2mask":
        return frozenset(x for x in t if x.startswith("port:"))
    if v == "net16":
        return frozenset(("net:" + ".".join(x[3:].split(".")[:2])) if x.startswith("ip:") else x
                         for x in t if not x.startswith("dom:"))
    raise ValueError(v)


def jacc(a, b):
    if not a or not b:
        return 0.0
    i = len(a & b)
    return i / (len(a) + len(b) - i) if i else 0.0


def ranks(S, qk, gk, qa=None, ga=None):
    gk = np.asarray(gk, dtype=object)
    ga = None if ga is None else np.asarray(ga, dtype=object)
    r = np.full(len(qk), -1.0)
    for i, k in enumerate(qk):
        ok = np.ones(len(gk), bool) if qa is None else (ga == qa[i])
        pos = (gk == k) & ok
        if not pos.any():
            continue
        best = S[i][pos].max()
        neg = ~pos & ok
        r[i] = 1 + int(((S[i] > best) & neg).sum()) + 0.5 * int(((S[i] == best) & neg).sum())
    return r


def summ(r, S=None, qk=None, gk=None):
    r = r[r > 0]
    return {"n": int(len(r)), "MRR": round(float((1 / r).mean()), 4) if len(r) else None,
            "R@1": round(float((r == 1).mean()), 4) if len(r) else None,
            "R@10": round(float((r <= 10).mean()), 4) if len(r) else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--galleries", default="val,all")
    a = ap.parse_args()
    run = U.Run("xview", vars(a))
    man = {(r["corpus"], r["id"]): r for r in U.manifest()}
    ds = json.load(open(U.STUDY / "dsmall.json"))
    runs = [r for r in csv.DictReader(open(P.BUILD / "runs.csv")) if r["active"] == "1"]
    act = {}
    for r in runs:
        act.setdefault(r["md5"], []).append(r["run_id"])
    sidx = {(r["corpus"], r["id"]): r["sha256"] for r in csv.DictReader(open(P.BUILD / "static_index.csv"))}
    Q = [r for r in ds["rows"] if r["corpus"] == "paired" and r["id"] in act]
    stok, ntok, isa = {}, {}, {}
    for r in Q:
        m = man[("paired", r["id"])]
        js = U.load_static(sidx.get(("paired", r["id"]), m["sha256"])) or {}
        stok[r["id"]] = static_tokens(js)
        isa[r["id"]] = m["isa"]
        for rid in act[r["id"]]:
            ntok[f"{r['id']}_{rid}"] = net_tokens(U.load_net(f"{r['id']}_{rid}") or {})
    run.log(f"queries {len(Q)}, runs {len(ntok)}")
    with gzip.open(run.dir / "tokens.jsonl.gz", "wt") as fh:
        for k, v in stok.items():
            fh.write(json.dumps({"view": "static", "key": k, "tokens": sorted(v)}) + "\n")
        for k, v in ntok.items():
            fh.write(json.dumps({"view": "network", "key": k, "tokens": sorted(v)}) + "\n")
    run.write_csv("ids.csv", ({"md5": r["id"], "part": r["part"], "isa": isa[r["id"]], "runs": ";".join(act[r["id"]])}
                              for r in Q), ["md5", "part", "isa", "runs"])
    met = {"token_stats": {
        "static_nonempty": round(float(np.mean([bool(v) for v in stok.values()])), 4),
        "static_with_ip_or_dom": round(float(np.mean([any(x[:3] in ("ip:", "dom") for x in v) for v in stok.values()])), 4),
        "net_with_ip_or_dom": round(float(np.mean([any(x[:3] in ("ip:", "dom") for x in v) for v in ntok.values()])), 4),
        "pairs_sharing_ip_or_dom": round(float(np.mean([
            any(variant(stok[k.split('_')[0]], 'ipdom') & variant(v, 'ipdom')) for k, v in ntok.items()])), 4)}}
    out_rows = []
    for gal in a.galleries.split(","):
        qs = [r["id"] for r in Q if gal == "all" or r["part"] == "study-val"]
        gks = [k for k in ntok if k.split("_")[0] in set(qs)]
        gkey = [k.split("_")[0] for k in gks]
        for v in VARIANTS:
            sv = [variant(stok[q], v) for q in qs]
            nv = [variant(ntok[g], v) for g in gks]
            S = np.array([[jacc(x, y) for y in nv] for x in sv], np.float32)
            for scope in ("full", "same_isa"):
                r = ranks(S, qs, gkey, *(([isa[q] for q in qs], [isa[g] for g in gkey]) if scope == "same_isa" else ()))
                key = f"{gal}|{v}|{scope}"
                pos_nz = [float(S[i][[j for j, g in enumerate(gkey) if g == q]].max() > 0) for i, q in enumerate(qs)]
                met[key] = {**summ(r), "gallery": len(gks), "share_pos_score_gt0": round(float(np.mean(pos_nz)), 4),
                            "random_MRR_1pos": round(float(np.mean(1.0 / np.arange(1, len(gks) + 1))), 4)}
                for q, x in zip(qs, r):
                    out_rows.append({"gallery": gal, "variant": v, "scope": scope, "md5": q, "rank": x})
                run.log(key, met[key])
    run.write_csv("ranks.csv.gz", out_rows, ["gallery", "variant", "scope", "md5", "rank"])
    run.write_json("metrics.json", met)
    run.log("done")


if __name__ == "__main__":
    main()
