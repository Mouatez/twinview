"""Stage 0/1 verification and statistics (input for feasibility note stage01.md (not released)).

Checks: no hash in two splits; 20 samples per corpus give non-empty text views; 0 `debian-` strings in
any network text (all runs, all formats); coverage per group per corpus; time per group per sample;
approximate token length per group (1 token per 3.2 chars unless --tokenizer is given).

    python -I src/feas/check_stage01.py --data data --out data/subset/stage01_check.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serialize import NETWORK, STATIC, Counter_, group_items, serialize  # noqa: E402


def covered(g: str, j: dict) -> bool:
    x = j.get(g)
    if not x:
        return False
    return {
        "S1": lambda: True,
        "S2": lambda: bool(x["sections"] or x["segments"]),
        "S3": lambda: sum(len(v) for v in x["cats"].values()) > 0,
        "S4": lambda: x["n_functions"] > 0 or bool(x["needed"]),
        "S5": lambda: any(f["n_insn"] for f in x["functions"]),
        "S6": lambda: True,
        "S7": lambda: True,
        "N1": lambda: bool(x["queries"]),
        "N2": lambda: bool(x["raw"] or x["scan"]),
        "N3": lambda: bool(x["protocols"]),
        "N4": lambda: x["n_flows"] > 0,
        "N5": lambda: bool(x["http"] or x["telnet"] or x["c2"] or x["udp"]),
        "N6": lambda: x.get("t_first") is not None,
    }[g]()


def q(xs):
    if not xs:
        return None
    s = sorted(xs)
    return {"mean": round(st.mean(s), 2), "p50": round(s[len(s) // 2], 2), "p90": round(s[int(0.9 * (len(s) - 1))], 2),
            "max": round(s[-1], 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer")
    a = ap.parse_args()
    D = Path(a.data)
    rows = list(csv.DictReader(open(D / "subset/manifest.csv")))
    sp = json.load(open(D / "subset/split.json"))
    rep: dict = {}
    # 1. leakage
    seen = defaultdict(set)
    for s in ("train", "val", "test"):
        for c, hs in sp[s].items():
            for h in hs:
                seen[h].add(s)
    rep["hash_in_two_splits"] = sum(len(v) > 1 for v in seen.values())
    rep["split_matches_manifest"] = all(r["split"] in seen[r["hash"]] for r in rows)
    sha = Counter(r["sha256"] for r in rows)
    rep["duplicate_sha256"] = sum(v > 1 for v in sha.values())
    count = Counter_(a.tokenizer)
    # 2. coverage, time, tokens
    cov = defaultdict(Counter)
    tms = defaultdict(lambda: defaultdict(list))
    toks = defaultdict(lambda: defaultdict(list))
    n_corpus = Counter()
    debian = 0
    net_runs = 0
    runs_by_act = defaultdict(Counter)
    for r in rows:
        c = r["corpus"]
        j = json.load(open(D / "features/static" / f"{r['hash']}.json"))
        n_corpus[c] += 1
        for g in STATIC:
            cov[c][g] += covered(g, j)
            tms[c][g].append(j["_time_ms"].get(g, 0))
            txt = "\n".join(f"{k}: {v}" for k, v in group_items(g, j))
            toks[c][g].append(count([txt])[0])
        if c != "paired":
            continue
        for run in filter(None, r["runs"].split(";")):
            n = json.load(open(D / "features/network" / f"{r['hash']}_{run}.json"))
            net_runs += 1
            ca = f"net_{r['activity']}"
            n_corpus[ca] += 1
            runs_by_act[ca]["kept>0"] += n["n_kept"] > 0
            for g in NETWORK:
                cov[ca][g] += covered(g, n)
                tms["net"][g].append(n["_time_ms"].get(g, 0))
                txt = "\n".join(f"{k}: {v}" for k, v in group_items(g, n))
                toks[ca][g].append(count([txt])[0])
            tms["net"]["tshark"].append(n["_time_ms"]["tshark"])
            for fmt in ("kv", "json", "sent"):
                t = serialize(n, NETWORK, fmt, token_budget=4096, tokenizer=count, dst="raw+masked+scan")
                debian += t.lower().count("debian-")
            raw = json.dumps(n)
            debian += raw.lower().count("debian-")
    rep["network_runs"] = net_runs
    rep["debian_strings_in_network_text_and_json"] = debian
    rep["runs_with_kept_packets"] = {k: dict(v) for k, v in runs_by_act.items()}
    rep["coverage_pct"] = {c: {g: round(100 * v / n_corpus[c], 1) for g, v in cov[c].items()} for c in cov}
    rep["n"] = dict(n_corpus)
    rep["time_ms"] = {c: {g: q(v) for g, v in d.items()} for c, d in tms.items()}
    rep["tokens_est"] = {c: {g: q(v) for g, v in d.items()} for c, d in toks.items()}
    # 3. 20 samples per corpus: non-empty static and network views
    rng = random.Random(0)
    smp = {}
    for c in ("paired", "static", "benign"):
        rs = sorted((r for r in rows if r["corpus"] == c), key=lambda r: r["hash"])
        pick = rng.sample(rs, 20)
        empty_s = empty_n = 0
        for r in pick:
            j = json.load(open(D / "features/static" / f"{r['hash']}.json"))
            body = [ln for ln in serialize(j, STATIC, "kv", token_budget=1024, tokenizer=count).splitlines()
                    if not ln.startswith("## ")]
            empty_s += len(body) == 0
            if c == "paired":
                for run in filter(None, r["runs"].split(";")):
                    n = json.load(open(D / "features/network" / f"{r['hash']}_{run}.json"))
                    body = [ln for ln in serialize(n, NETWORK, "kv", token_budget=512, tokenizer=count).splitlines()
                            if not ln.startswith("## ")]
                    empty_n += len(body) == 0
        smp[c] = {"empty_static_text": empty_s, "empty_network_text": empty_n if c == "paired" else None}
    rep["sample20"] = smp
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("time_ms", "tokens_est")}, indent=1))


if __name__ == "__main__":
    main()
