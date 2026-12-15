"""E30 time drift (TESSERACT style): test windows and one S-time-like split per training cut.

    python -I src/full/drift/windows.py hist --out docs/full/e30_windows.json     # month histogram + windows
    python -I src/full/drift/windows.py splits --windows docs/full/e30_windows.json  # data/build/splits/e30-cut-*.json

Units: paired VT-known binaries by vt.first_submission_date (manifest column). Windows are quarters that start in
December, March, June and September, so the old S-time cut (2017-12-01) is a window start. A window with fewer than
MIN_WIN paired binaries merges with the next window (the last one with the previous window). The rule is fixed
before any training and uses only the counts (no metric).
Training cuts: every window start whose earlier paired binaries number at least MIN_TRAIN, up to the start of the
last window. For a cut c the split is splits.s_time() with cut c: paired VT-known < c -> train/val 85/15 by
nd_group (a group with a member >= c is dropped: test wins), paired >= c -> test, VT-unknown not in the split;
iotmal seen pool: scan year 2019-2020 train/val, 2021-2022 test (the same in all cuts). iotfw: S-rand v2 parts
(stage3_set.py --fw-from, no time axis).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402
from full import splits as S  # noqa: E402

MIN_WIN = 100
MIN_TRAIN = 250
Q_START = (12, 3, 6, 9)  # months that start a quarter window


def month_hist(rows) -> Counter:
    return Counter(r["first_submission_date"][:7] for r in rows
                   if r["corpus"] == "paired" and r["vt_known"] == "1" and r["first_submission_date"])


def qstart(ym: str) -> str:
    """Start month (YYYY-MM) of the quarter window that holds month ym."""
    y, m = map(int, ym.split("-"))
    while m not in Q_START:
        m -= 1
        if m == 0:
            y, m = y - 1, 12
    return f"{y:04d}-{m:02d}"


def add_months(ym: str, k: int) -> str:
    y, m = map(int, ym.split("-"))
    m += k
    y += (m - 1) // 12
    m = (m - 1) % 12 + 1
    return f"{y:04d}-{m:02d}"


def make_windows(hist: Counter) -> list[dict]:
    qs = Counter()
    for ym, n in hist.items():
        qs[qstart(ym)] += n
    first, last = min(qs), max(qs)
    q, raw = first, []
    while q <= last:
        raw.append({"start": q, "end": add_months(q, 3), "n": qs.get(q, 0)})
        q = add_months(q, 3)
    out, cur = [], None
    for w in raw:  # merge forward until a window has MIN_WIN binaries
        cur = dict(w) if cur is None else {"start": cur["start"], "end": w["end"], "n": cur["n"] + w["n"]}
        if cur["n"] >= MIN_WIN:
            out.append(cur)
            cur = None
    if cur is not None:  # rest < MIN_WIN: merge into the previous window
        if out:
            out[-1] = {"start": out[-1]["start"], "end": cur["end"], "n": out[-1]["n"] + cur["n"]}
        else:
            out.append(cur)
    for i, w in enumerate(out):
        w["id"] = f"w{i}"
        w["start_date"] = w["start"] + "-01"
        w["end_date"] = w["end"] + "-01"  # exclusive
        w["months"] = {m: hist[m] for m in sorted(hist) if w["start"] <= m < w["end"]}
    return out


def window_of(date: str, wins: list[dict]) -> str | None:
    for w in wins:
        if w["start_date"] <= date < w["end_date"]:
            return w["id"]
    return None


def cmd_hist(a):
    rows = S.load()
    hist = month_hist(rows)
    wins = make_windows(hist)
    cuts, before = [], 0
    for i, w in enumerate(wins):
        if i > 0 and before >= MIN_TRAIN and i < len(wins):
            cuts.append({"cut": w["start_date"], "train_windows": [x["id"] for x in wins[:i]],
                         "test_windows": [x["id"] for x in wins[i:]], "paired_before_cut": before})
        before += w["n"]
    man = P.BUILD / "manifest.csv"
    out = {"kind": "e30-windows", "rule": {"quarter_start_months": list(Q_START), "min_paired_per_window": MIN_WIN,
                                           "min_paired_before_first_cut": MIN_TRAIN,
                                           "date": "vt.first_submission_date of paired VT-known binaries",
                                           "why_anchor": "2017-12-01 (old S-time cut) is a window start"},
           "manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest(),
           "month_hist": dict(sorted(hist.items())), "windows": wins, "cuts": cuts,
           "t0": cuts[0]["cut"] if cuts else None, "s_time_cut": S.TIME_CUT}
    dst = Path(a.out)
    if dst.exists() and not a.force:
        raise SystemExit(f"{dst} exists")
    dst.write_text(json.dumps(out, indent=1) + "\n")
    for w in wins:
        print(w["id"], w["start_date"], w["end_date"], w["n"])
    for c in cuts:
        print("cut", c["cut"], "before", c["paired_before_cut"], "test", c["test_windows"])


def cmd_splits(a):
    W = json.load(open(a.windows))
    rows = S.load()
    rbk = {r["key"]: r for r in rows}
    S.GSIZE.update(Counter(r["nd_group"] for r in rows if r["corpus"] == "iotmal"))
    base = S.base_parts(rows, random.Random(S.SEED))
    sums, summary = [], {}
    for c in W["cuts"]:
        name = f"e30-cut-{c['cut']}"
        rng = random.Random(f"{S.SEED}:{name}")
        parts, dropped, info = S.s_time(rows, base, rbk, rng, cut=c["cut"])
        info = dict(info, e30=True, windows_sha256=hashlib.sha256(Path(a.windows).read_bytes()).hexdigest(),
                    train_windows=c["train_windows"], test_windows=c["test_windows"])
        out = S.write(name, parts, dropped, info, None, rbk)
        p = P.SPLITS / f"{name}.json"
        sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
        wcount = Counter()
        for i in out["test"].get("paired", []):
            wcount[window_of(rbk[("paired", i)]["first_submission_date"], W["windows"])] += 1
        summary[name] = {"counts": out["counts"], "dropped": out["dropped_counts"], "paired_test_per_window": wcount}
        print(name, json.dumps(out["counts"]), json.dumps(out["dropped_counts"]), dict(wcount), flush=True)
    (P.SPLITS / "e30_SHA256SUMS").write_text("\n".join(sums) + "\n")
    json.dump(summary, open(P.SPLITS / "e30_summary.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hist")
    h.add_argument("--out", required=True)
    h.add_argument("--force", action="store_true")
    s = sub.add_parser("splits")
    s.add_argument("--windows", required=True)
    a = ap.parse_args()
    {"hist": cmd_hist, "splits": cmd_splits}[a.cmd](a)


if __name__ == "__main__":
    main()
