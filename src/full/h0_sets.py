"""H0 checks on the F0 unit sets (data/full/set_*.json from stage3_set.py). Exit code 1 when a leakage check fails.

    python -I src/full/h0_sets.py data/full/set_*.json [--extra data/full/extra/*.json] \
        [--spec docs/full/spec_v1.json] [--jobs 80] [--out data/full/h0_sets.json]

Per unit set (its split = data/build/splits/<set.split>.json):
1. Leakage: every unit is in the same part of the split; h0.check_split rules (ids in two parts, ids in the
   manifest, sha256, no left-out family / ISA / VT-unknown / test-period / eval-only / unseen-pool row in train
   or val); groups not in two parts: the split "groups" map (split v2: S-rand v2, S-camp) or the P0 nd_group,
   and the iotfw image group. Split v2 sets: the P0 nd_group of msrc is the source variant, which the build-target
   groups split on purpose (stage3_data.md), so msrc P0 nd_group crossings are listed as expected. Report only:
   the split-v2 iotfw TLSH group (S-rand v2 "groups" map) in two parts for the P0-based splits. S-runsplit is
   leaky by design (a binary follows its runs): paired is not checked for parts there.
   A set built with stage3_set.py --fw-from (F3 *_v2 sets): its iotfw parts are checked against the --fw-from set,
   and a split-v2 iotfw TLSH group in two parts is an error (not report only).
2. Labels: family5 share per corpus x part, ISA share per corpus x part.
3. Tokens: n_need (tokens before the budget) of the base text per view (atoms_full, spec masks, jina tokenizer),
   per corpus x part: mean, median, p95, share over the budget.
4. Shortcut floors: h0.probes (one metadata feature: linkage, libc, upx, stripped; malware vs iotfw; AUROC
   train -> test) on the unit set.
5. Atom coverage: share of static units (and runs of the paired binaries) in the atom cache ($STUDY_ATOMS).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "feas"))
from full import h0 as H  # noqa: E402
from full import paths as P  # noqa: E402
from full import xv_views as XV  # noqa: E402

PARTS = ("train", "val", "test")
CORPORA = ("paired", "iotmal", "msrc", "iotfw", "iotmalx_packed", "iotmalx_unpacked", "iotobf", "mollvm")


def units_of(d) -> dict:
    """(corpus, id) -> set of parts."""
    w = defaultdict(set)
    for p in PARTS:
        for c, ids in (d.get(p) or {}).items():
            if c in CORPORA and isinstance(ids, list):
                for i in ids:
                    w[(c, i)].add(p)
    return w


def cross(where: dict, key) -> dict:
    """value -> parts for values in two parts; key(k) -> value or None."""
    seen = defaultdict(set)
    for k, ps in where.items():
        v = key(k)
        if v:
            seen[v] |= ps
    return {v: sorted(ps) for v, ps in seen.items() if len(ps) > 1}


def check_leak(name, d, sp, rbk, v2groups) -> tuple[list, dict]:
    errs, info = [], {}
    leaky = bool(sp["info"].get("leaky"))
    where = units_of(d)
    spw = units_of(sp)
    fw_from = (d.get("params") or {}).get("fw_from")
    if fw_from:  # iotfw parts come from another unit set (S-rand v2 parts)
        fwp = {k: ps for k, ps in units_of(json.load(open(fw_from))).items() if k[0] == "iotfw"}
        spw = {**{k: ps for k, ps in spw.items() if k[0] != "iotfw"}, **fwp}
        info["iotfw_parts_from"] = fw_from
    for k, ps in where.items():
        if k not in spw:
            errs.append(f"{name}: unit not in split {k}")
        elif not ps <= spw[k]:
            errs.append(f"{name}: unit part {sorted(ps)} not in split part {sorted(spw[k])} {k}")
    sub = {p: {c: v for c, v in (d.get(p) or {}).items() if c in CORPORA} for p in PARTS}
    sub["info"] = dict(sp["info"], group_relaxed=True)  # groups are checked below
    if leaky:  # check_split stops early on leaky splits: check the non-paired corpora by hand
        sub["info"].pop("leaky")
        sub = {**sub, **{p: {c: v for c, v in sub[p].items() if c != "paired"} for p in PARTS}}
    errs += H.check_split(sp["name"], sub, rbk)
    if leaky:
        where = {k: ps for k, ps in where.items() if k[0] != "paired"}
    gmap = {tuple(k.split(":", 1)): g for k, g in (sp.get("groups") or {}).items()}
    if gmap:
        bad = cross(where, lambda k: gmap.get(k))
        if bad:
            errs.append(f"{name}: {len(bad)} split groups in two parts, e.g. {list(bad.items())[:3]}")
        nd = cross(where, lambda k: rbk[k]["nd_group"])
        unexp = {v: ps for v, ps in nd.items() if not v.startswith("msrc:")}
        info["p0_nd_group_cross_expected_msrc"] = sorted(v for v in nd if v.startswith("msrc:"))
        if unexp:
            errs.append(f"{name}: {len(unexp)} P0 nd_group values in two parts, e.g. {list(unexp.items())[:3]}")
    else:
        bad = cross(where, lambda k: rbk[k]["nd_group"])
        if bad:
            errs.append(f"{name}: {len(bad)} nd_group values in two parts, e.g. {list(bad.items())[:3]}")
        fw = {k: ps for k, ps in where.items() if k[0] == "iotfw"}
        nfw = len(cross(fw, lambda k: v2groups.get(k)))
        if fw_from:
            info["iotfw_v2_group_cross"] = nfw
            if nfw:
                errs.append(f"{name}: {nfw} split-v2 iotfw groups in two parts")
        else:
            info["iotfw_v2_group_cross_report_only"] = nfw
    bad = cross(where, lambda k: rbk[k]["image_group"] if k[0] == "iotfw" else None)
    if bad:
        errs.append(f"{name}: {len(bad)} iotfw image groups in two parts, e.g. {list(bad.items())[:3]}")
    bad = cross(where, lambda k: rbk[k]["sha256"])
    if bad:
        errs.append(f"{name}: {len(bad)} sha256 in two parts")
    return errs, info


def shares(d, rbk) -> dict:
    out = {}
    for p in PARTS:
        for c, ids in (d.get(p) or {}).items():
            if c not in CORPORA or not ids:
                continue
            for field in ("family5", "isa"):
                if field == "family5" and c == "iotfw":
                    continue
                cnt = Counter(rbk[(c, i)][field] or "none" for i in ids)
                out[f"{c}|{p}|{field}"] = {k: [v, round(v / len(ids), 4)] for k, v in cnt.most_common()}
    return out


# ---------------------------------------------------------------- tokens
def _need(args):
    view, unit, atoms = args
    items = XV.masked_items(atoms, view)
    _, need, _ = XV.render(items, view)
    return view, unit, need


def token_needs(static_units: set, runs: set, spec, jobs) -> tuple[dict, dict]:
    from full.study import atoms as AT
    jl = []
    for view, want in (("static", static_units), ("network", runs)):
        with gzip.open(AT.CACHE / f"{view}.jsonl.gz", "rt") as fh:
            for ln in fh:
                x = json.loads(ln)
                if x["unit"] in want:
                    jl.append((view, x["unit"], x["atoms"]))
    tok = str(P.WORK / "hf/jina_tokenizer.json")
    out = {"static": {}, "network": {}}
    with ProcessPoolExecutor(jobs, initializer=XV._init, initargs=(spec, tok)) as ex:
        for view, unit, need in ex.map(_need, jl, chunksize=64):
            out[view][unit] = need
    return out["static"], out["network"]


def tstats(v: list, budget: int) -> dict:
    if not v:
        return {"n": 0}
    v = sorted(v)
    return {"n": len(v), "mean": round(statistics.fmean(v), 1), "median": v[len(v) // 2],
            "p95": v[min(len(v) - 1, int(0.95 * len(v)))], "over_budget": round(sum(x > budget for x in v) / len(v), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--spec", default=str(P.REPO / "docs/full/spec_v1.json"))
    ap.add_argument("--jobs", type=int, default=80)
    ap.add_argument("--out", default=str(P.WORK / "data/full/h0_sets.json"))
    a = ap.parse_args()
    from full.study import atoms as AT
    rows = list(csv.DictReader(open(P.BUILD / "manifest.csv")))
    rbk = {(r["corpus"], r["id"]): r for r in rows}
    sidx = AT.static_sha(rows)
    v2 = json.load(open(P.SPLITS / "s-rand-v2.json"))
    v2groups = {tuple(k.split(":", 1)): g for k, g in v2["groups"].items()}
    runs_of = defaultdict(list)
    for r in csv.DictReader(open(P.BUILD / "network_index.csv")):
        if r["status"].endswith("ok"):
            runs_of[r["md5"]].append(r["stem"])
    have = {}
    for view in ("static", "network"):
        with gzip.open(AT.CACHE / f"{view}.jsonl.gz", "rt") as fh:
            have[view] = {ln[10:ln.index('"', 10)] for ln in fh}  # line starts with {"unit": "<id>"
    spec = XV.load_spec(a.spec)
    sets = {f: json.load(open(f)) for f in a.sets}
    extra = {f: json.load(open(f)) for f in a.extra}
    all_st, all_runs = set(), set()
    for d in list(sets.values()) + list(extra.values()):
        for k in units_of(d):
            if k in sidx:
                all_st.add(sidx[k])
            if k[0] == "paired":
                all_runs.update(runs_of.get(rbk[k]["md5"] or k[1], []))
    need_s, need_n = token_needs(all_st & have["static"], all_runs & have["network"], spec, a.jobs)
    rep, errs_all = {}, []
    for f, d in list(sets.items()) + list(extra.items()):
        is_set = f in sets
        name = Path(f).stem
        r = {"file": f}
        if is_set:
            sp = json.load(open(P.SPLITS / f"{d['split']}.json"))
            errs, info = check_leak(name, d, sp, rbk, v2groups)
            r["leak"] = {"pass": not errs, "n_errors": len(errs), "errors": errs[:50], **info}
            errs_all += errs
            r["shares"] = shares(d, rbk)
            r["probes"] = {s: {k: v[k]["auroc_train_to_test"] for k in ("linkage", "libc", "upx", "stripped")}
                           for s, v in H.probes(rows, {p: d.get(p) or {} for p in PARTS}, rbk).items()}
        cov, tok = {}, {}
        for p in PARTS:
            for c, ids in (d.get(p) or {}).items():
                if c not in CORPORA:
                    continue
                shas = [sidx.get((c, i)) for i in ids]
                miss = [i for i, s in zip(ids, shas) if s not in have["static"]]
                runs = [s for i in ids for s in runs_of.get(rbk[(c, i)]["md5"] or i, [])] if c == "paired" else []
                rmiss = [s for s in runs if s not in have["network"]]
                cov[f"{c}|{p}"] = {"n": len(ids), "static_missing": len(miss), "missing_ids": miss[:20],
                                   "runs": len(runs), "runs_missing": len(rmiss)}
                tok[f"static|{c}|{p}"] = tstats([need_s[s] for s in shas if s in need_s], spec["static"]["budget"])
                if runs:
                    tok[f"network|{c}|{p}"] = tstats([need_n[s] for s in runs if s in need_n],
                                                     spec["network"]["budget"])
        r["coverage"] = cov
        r["tokens"] = tok
        rep[name] = r
        print(name, "leak_pass" if r.get("leak", {}).get("pass", True) else "LEAK_FAIL",
              "missing", sum(v["static_missing"] for v in cov.values()), sum(v["runs_missing"] for v in cov.values()),
              flush=True)
    out = {"pass": not errs_all, "n_errors": len(errs_all), "atoms_cache": str(AT.CACHE), "spec": a.spec, "sets": rep}
    dst = Path(a.out)
    if dst.exists():
        raise SystemExit(f"{dst} exists; give a new --out")
    json.dump(out, open(dst, "w"), indent=1, default=int)
    print(json.dumps({"pass": out["pass"], "errors": errs_all[:10]}))
    sys.exit(0 if not errs_all else 1)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
