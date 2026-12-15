"""P0 H0 checks (plan §6) on data/build/{manifest.csv, splits/}. Writes data/build/h0_report.json.
Exit code 1 when check 1 (leakage) fails.

    python -I src/full/h0.py

1. Leakage: per split (not the leaky S-runsplit; no group checks on the *-relaxed variants): no id, sha256, near-dup group or iotfw image group in two
   parts; every id is in the manifest; split rules hold (no left-out family / ISA / VT-unknown / test-period
   sample / novel msrc family / eval-only corpus in train or val); splits/SHA256SUMS matches.
2. Labels: AVClass2 vs the VT threat label and VT threat family; iotmal family vs AVClass on shared hashes;
   family share per part (S-rand). Report only.
3. Arch leak (frozen model on network text): not in this script; done in P1/P2 (needs texts and the model).
4. Token statistics: P0 only prepares the sample of ids (h0_token_sample.json); the stats come in P1.
5. Reproducibility: not in this script; done in P2 (two runs with one seed; metrics again from raw outputs).
6. Shortcut probes: one metadata feature alone (link type, libc, UPX flag, stripped state) separates
   malware (paired; iotmal seen) from iotfw benign: AUROC of the malware rate per category, fitted on the
   S-rand train part and scored on the S-rand test part, and on the whole population.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full import paths as P  # noqa: E402
from full.splits import EVAL_ONLY, NOVEL, TIME_CUT  # noqa: E402

PARTS = ("train", "val", "test")


def load_split(p: Path) -> dict:
    return json.loads(p.read_text())


# ---------------------------------------------------------------- 1
def check_split(name, sp, rbk) -> list[str]:
    errs = []
    where = defaultdict(set)
    for part in PARTS:
        for c, ids in sp[part].items():
            for i in ids:
                where[(c, i)].add(part)
    if sp["info"].get("leaky"):
        return errs
    rows = {}
    for k, ps in where.items():
        if k[0] == "paired_run":
            continue
        if len(ps) > 1:
            errs.append(f"{name}: id in two parts {k} {sorted(ps)}")
        r = rbk.get(k)
        if r is None:
            errs.append(f"{name}: id not in manifest {k}")
            continue
        rows[k] = (r, next(iter(ps)))
    fields = ("sha256",) if sp["info"].get("group_relaxed") else ("sha256", "nd_group", "image_group")
    for field in fields:
        seen = defaultdict(set)
        for k, (r, p) in rows.items():
            if r[field]:
                seen[r[field]].add(p)
        bad = [v for v, ps in seen.items() if len(ps) > 1]
        if bad:
            errs.append(f"{name}: {len(bad)} {field} values in two parts, e.g. {bad[:3]}")
    info = sp["info"]
    is_time = name == "s-time" or name.startswith("e30-")  # E30 drift windows: s_time() with another cut
    cut = info.get("cut", TIME_CUT) if name.startswith("e30-") else TIME_CUT
    for k, (r, p) in rows.items():
        if p == "test":
            continue
        why = None
        if r["corpus"] in EVAL_ONLY:
            why = "eval-only corpus"
        elif r["family"] in NOVEL:
            why = "novel msrc family"
        elif name.startswith("lofo-") and r["family5"] == info["left_out"]:
            why = "left-out family"
        elif name.startswith("loao-") and r["isa"] in info["left_out"]:
            why = "left-out ISA"
        elif name == "s-unk" and r["corpus"] == "paired" and r["vt_known"] != "1":
            why = "VT-unknown"
        elif is_time and r["corpus"] == "paired" and (r["vt_known"] != "1" or r["first_submission_date"] >= cut):
            why = "test period / VT-unknown"
        elif is_time and r["corpus"] == "iotmal" and r["scan_year"] in ("2021", "2022"):
            why = "iotmal test years"
        elif r["corpus"] == "iotmal" and r["pool"] != "seen":
            why = "iotmal unseen pool"
        if why:
            errs.append(f"{name}: {why} in {p}: {k}")
    return errs


def check_sums() -> list[str]:
    errs = []
    for ln in (P.SPLITS / "SHA256SUMS").read_text().split("\n"):
        if ln:
            h, f = ln.split("  ", 1)
            if hashlib.sha256((P.SPLITS / f).read_bytes()).hexdigest() != h:
                errs.append(f"SHA256SUMS mismatch: {f}")
    return errs


# ---------------------------------------------------------------- 2
def labels(rows, srand, rbk) -> dict:
    pr = [r for r in rows if r["corpus"] == "paired" and r["vt_known"] == "1" and r["family_raw"]]
    agree_label = Counter()
    agree_fam = Counter()
    for r in pr:  # only where VT gives a threat label (about 40 % of the known binaries have none)
        f = r["family_raw"].lower()
        if r["vt_threat_label"]:
            agree_label[(r["family5"], f in r["vt_threat_label"].lower())] += 1
        if r["vt_threat_family"]:
            agree_fam[(r["family5"], f in r["vt_threat_family"].lower().replace(" ", "").split(","))] += 1

    def rate(c):
        out = {}
        for fam in sorted({k[0] for k in c}):
            n = c[(fam, True)] + c[(fam, False)]
            out[fam] = {"n": n, "agree": round(c[(fam, True)] / n, 4) if n else None}
        tot = sum(c.values())
        out["all"] = {"n": tot, "agree": round(sum(v for k, v in c.items() if k[1]) / tot, 4) if tot else None}
        return out
    # iotmal family vs AVClass where the same sha256 is in both (paired rows keep it; iotmal row was left out)
    db = P.ro(P.raw("iotmal.meta.db"))
    shared = []
    for r in rows:
        if r["corpus"] == "paired":
            x = db.execute("SELECT family_norm FROM samples WHERE sha256 = ?", (r["sha256"],)).fetchone()
            if x:
                shared.append({"md5": r["id"], "avclass": r["family_raw"], "iotmal": x[0]})
    share = {}
    for part in PARTS:
        for c in ("paired", "iotmal", "msrc"):
            ids = srand[part].get(c, [])
            cnt = Counter(rbk[(c, i)]["family5"] or "none" for i in ids)
            share[f"{part}/{c}"] = {k: [v, round(v / len(ids), 4)] for k, v in sorted(cnt.items())}
    missing = [f"{c}:{fam}" for c in ("paired",) for fam in ("gafgyt", "mirai", "tsunami", "hajime", "other")
               if not any(rbk[(c, i)]["family5"] == fam for i in srand["test"].get(c, []))]
    return {"with_vt_threat_label": f"{sum(agree_label.values())} of {len(pr)}",
            "avclass_in_vt_threat_label": rate(agree_label), "avclass_in_vt_threat_family": rate(agree_fam),
            "iotmal_vs_avclass_shared_hash": shared, "family_share_s_rand": share,
            "warn_family_missing_in_test": missing}


# ---------------------------------------------------------------- 4
def token_sample(srand, rbk) -> dict:
    rng = random.Random(0)
    out = {}
    for c in ("paired", "pcaponly", "iotmal", "msrc", "iotfw"):
        ids = sorted(srand["train"].get(c, []) + srand["val"].get(c, []))
        out[c] = sorted(rng.sample(ids, min(500, len(ids))))
    out["paired_runs"] = sorted(f"{i}_{run}" for i in out["paired"] for run in rbk[("paired", i)]["runs"].split(";") if run)
    p = P.BUILD / "h0_token_sample.json"
    p.write_text(json.dumps(out, indent=0))
    return {"status": "prepared", "file": str(p), "n": {k: len(v) for k, v in out.items()},
            "todo": "P1: token length per view and share truncated at budgets 256/512/1024 (src/full/texts.py)"}


# ---------------------------------------------------------------- 6
def auroc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return round(float(roc_auc_score(y, s)), 4) if len(set(y)) == 2 else None


def probes(rows, srand, rbk) -> dict:
    feats = {"linkage": lambda r: r["linkage"], "libc": lambda r: r["libc"], "upx": lambda r: str(r["upx"]),
             "stripped": lambda r: r["stripped"]}
    sets = {"paired_vs_iotfw": ("paired",), "iotmal_vs_iotfw": ("iotmal",)}

    def pick(cs, part=None):
        out = []
        for r in rows:
            if r["corpus"] in cs or r["corpus"] == "iotfw":
                if r["corpus"] == "iotmal" and r["pool"] != "seen":
                    continue
                if part is None or r["id"] in partset[part].get(r["corpus"], ()):
                    out.append(r)
        return out
    partset = {p: {c: set(v) for c, v in srand[p].items()} for p in PARTS}
    rep = {}
    for sname, cs in sets.items():
        full = pick(cs)
        tr, te = pick(cs, "train"), pick(cs, "test")
        rep[sname] = {"n_full": Counter(r["label"] for r in full), "n_test": Counter(r["label"] for r in te)}
        for fname, f in feats.items():
            def fit(rs):
                c = defaultdict(lambda: [1, 1])  # Laplace: [malware+1, total+2]
                for r in rs:
                    v = c[f(r)]
                    v[0] += r["label"] == "malware"
                    v[1] += 1
                return {k: m / (t + 1) for k, (m, t) in c.items()}
            mf, mt = fit(full), fit(tr)
            rep[sname][fname] = {
                "auroc_full": auroc([r["label"] == "malware" for r in full], [mf[f(r)] for r in full]),
                "auroc_train_to_test": auroc([r["label"] == "malware" for r in te], [mt.get(f(r), 0.5) for r in te]),
                "dist": {lab: dict(Counter(f(r) for r in full if r["label"] == lab).most_common(8))
                         for lab in ("malware", "benign")}}
    return rep


def main():
    rows = list(csv.DictReader(open(P.BUILD / "manifest.csv")))
    rbk = {(r["corpus"], r["id"]): r for r in rows}
    errs = check_sums()
    per = {}
    for p in sorted(P.SPLITS.glob("*.json")):
        sp = load_split(p)
        e = check_split(sp["name"], sp, rbk)
        per[sp["name"]] = {"errors": len(e), "leaky": bool(sp["info"].get("leaky")),
                           "group_relaxed": bool(sp["info"].get("group_relaxed")), "counts": sp["counts"],
                           "dropped": sp["dropped_counts"]}
        errs += e
    srand = load_split(P.SPLITS / "s-rand.json")
    rep = {
        "check1_leakage": {"pass": not errs, "n_errors": len(errs), "errors": errs[:200], "splits": per},
        "check2_labels": labels(rows, srand, rbk),
        "check3_arch_leak": {"status": "todo", "stage": "P1/P2",
                             "hook": "frozen jina on S-rand network texts (noise filtered, arch words masked) -> "
                                     "logreg ISA; pass if accuracy is near the majority rate"},
        "check4_tokens": token_sample(srand, rbk),
        "check5_repro": {"status": "todo", "stage": "P2",
                         "hook": "one config twice with seed 0 -> equal metrics; evaluate.py from raw outputs -> "
                                 "identical metrics.json"},
        "check6_shortcut_probes": probes(rows, srand, rbk),
    }
    json.dump(rep, open(P.BUILD / "h0_report.json", "w"), indent=1, default=int)
    print(json.dumps({"check1_pass": rep["check1_leakage"]["pass"], "errors": errs[:10],
                      "probes": {s: {f: v[f]["auroc_train_to_test"] for f in ("linkage", "libc", "upx", "stripped")}
                                 for s, v in rep["check6_shortcut_probes"].items()},
                      "label_agree": rep["check2_labels"]["avclass_in_vt_threat_label"]["all"],
                      "family_missing_in_test": rep["check2_labels"]["warn_family_missing_in_test"]}, indent=1))
    sys.exit(0 if not errs else 1)


if __name__ == "__main__":
    main()
