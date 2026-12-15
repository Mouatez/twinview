"""E19 U2(c): public YARA family rules on the S-unk test binaries, compared with the kNN family of the S-unk runs.

    nix-shell nix/yara.nix --run 'WORK=$W python -I src/full/study/yara_e19.py \
        --rules $W/data/yara/elastic-<commit> --commit <commit> [--runs xv-f-sunk-jv3] [--seeds 0,1,2]'

Static scan only: the script reads each test binary from the input zip into memory and gives the bytes to
yara-python (rules.match(data=...)). It writes no binary to disk and never executes a sample.
Rules: elastic/protections-artifacts at a pinned commit, yara/rules/Linux_Trojan_{Mirai,Gafgyt,Tsunami}.yar
(Elastic License 2.0; the rule files are not copied into the release, config.json keeps their sha256).
Units: the static paired test units of the S-unk runs (the same set in every seed). VT-known = manifest vt_known.
YARA family of a binary: the family of the rule files that match (mirai, gafgyt, tsunami); two or more = "multi";
none = "none". AVClass family: fam3 of the unit family (VT-known only).
kNN family: the e19_block.py U2 vote (k 10, cosine, labelled train paired binaries, fam3) per seed; conf = top votes / 10.
Metrics (metrics.json):
  coverage       share of test binaries with a YARA family hit, VT-known / VT-unknown
  rules_vs_avclass  VT-known binaries with one YARA family and an AVClass fam3 label: agreement (rule check)
  knn_vs_yara    per seed and mean/sd: agreement of the kNN family with the one-family YARA hit, VT-unknown and
                 VT-known; also at the kNN vote threshold with precision >= 0.95 on VT-known (e19 U2 thr_prec95)
Output: a new dir WORK/runs/<ts>-e19-yara/ (config.json, hits.jsonl, knn.jsonl, metrics.json, log.txt).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402
from full.paper.common import fam3, group, jload, jsonl, manifest  # noqa: E402

FAMS = ("mirai", "gafgyt", "tsunami")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def norm(X):
    return X / np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))


def knn_family(run: Path, k: int = 10) -> dict:
    """unit -> (kNN fam3 vote, conf) for the static paired test units (same rule as e19_block.compute U2)."""
    U = list(jsonl(run / "units.jsonl"))
    S = [u for u in U if u["view"] == "static"]
    ids = jload(run / "ids_static.json")
    X = norm(np.load(run / "emb_static.npy"))
    si = {u: i for i, u in enumerate(ids)}
    test = [u for u in S if u["part"] == "test" and u["corpus"] == "paired" and u["unit"] in si]
    tr = [u for u in S if u["part"] == "train" and u["label"] == 1 and u["unit"] in si and u["corpus"] == "paired"
          and fam3(u["family"]) in FAMS]
    GL = X[[si[u["unit"]] for u in tr]]
    yl = np.array([fam3(u["family"]) for u in tr])
    T = X[[si[u["unit"]] for u in test]]
    top = np.argsort(-(T @ GL.T), axis=1)[:, :k]
    out = {}
    for u, row in zip(test, top):
        f, n = Counter(yl[row]).most_common(1)[0]
        out[u["unit"]] = (str(f), n / k)
    return out


def agree(pairs):
    pairs = [(a, b) for a, b in pairs if a in FAMS and b in FAMS]
    return (float(np.mean([a == b for a, b in pairs])) if pairs else None), len(pairs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", required=True, help="dir with Linux_Trojan_{Mirai,Gafgyt,Tsunami}.yar")
    ap.add_argument("--commit", required=True, help="elastic/protections-artifacts commit of the rule files")
    ap.add_argument("--runs", default="xv-f-sunk-jv3")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--e19-cache", default=None, help="dir with the e19_<run>.json caches (thr_prec95)")
    a = ap.parse_args()
    import yara
    rdir = Path(a.rules)
    files = {f: rdir / f"Linux_Trojan_{f.capitalize()}.yar" for f in FAMS}
    rules = yara.compile(filepaths={f: str(p) for f, p in files.items()})
    runs = group(a.runs, [int(s) for s in a.seeds.split(",")])
    out = P.WORK / "runs" / f"{time.strftime('%Y-%m-%d-%H%M')}-e19-yara"
    out.mkdir(parents=True)
    logf = open(out / "log.txt", "a")

    def log(*x):
        m = time.strftime("%H:%M:%S ") + " ".join(map(str, x))
        print(m, flush=True)
        logf.write(m + "\n")
        logf.flush()
    zp = P.raw(P.ZIP["paired"])
    git = (P.REPO / "GIT_COMMIT").read_text().strip() if (P.REPO / "GIT_COMMIT").exists() else "unknown"
    cfg = {"kind": "e19_yara", "args": vars(a), "git": git, "yara": yara.__version__,
           "rules_repo": "https://github.com/elastic/protections-artifacts", "rules_commit": a.commit,
           "rules_files": {f"yara/rules/{p.name}": sha(p) for p in files.values()}, "rules_license": "Elastic License 2.0",
           "zip": str(zp), "runs": [str(r) for r in runs], "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "note": "static scan of in-memory bytes (rules.match(data=...)); no sample is written or executed"}
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    man = manifest()
    U = [u for u in jsonl(runs[0] / "units.jsonl") if u["view"] == "static" and u["part"] == "test"
         and u["corpus"] == "paired"]
    for r in runs[1:]:  # the S-unk test set is the same in every seed
        V = {u["unit"] for u in jsonl(r / "units.jsonl") if u["view"] == "static" and u["part"] == "test"
             and u["corpus"] == "paired"}
        assert V == {u["unit"] for u in U}, r
    log(f"{len(U)} test binaries, {len(runs)} runs, rules {cfg['rules_files']}")
    hits = {}
    with zipfile.ZipFile(zp) as z, open(out / "hits.jsonl", "w") as fh:
        for i, u in enumerate(U):
            data = z.read(P.PFX["paired"] + u["md5"])
            ms = rules.match(data=data, timeout=60)
            fams = sorted({m.namespace for m in ms})
            yf = fams[0] if len(fams) == 1 else ("multi" if fams else "none")
            vk = man.get(u["md5"], {}).get("vt_known") == "1"
            row = {"unit": u["unit"], "md5": u["md5"], "vt_known": vk, "avclass_fam3": fam3(u["family"]),
                   "yara_family": yf, "yara_rules": sorted(f"{m.namespace}:{m.rule}" for m in ms)}
            hits[u["unit"]] = row
            fh.write(json.dumps(row) + "\n")
            if (i + 1) % 500 == 0:
                log(f"scanned {i + 1}")
    del data
    H = list(hits.values())
    M = {"n_test": len(H), "n_known": sum(h["vt_known"] for h in H), "n_unknown": sum(not h["vt_known"] for h in H)}
    for name, sel in (("known", [h for h in H if h["vt_known"]]), ("unknown", [h for h in H if not h["vt_known"]])):
        c = Counter(h["yara_family"] for h in sel)
        M[f"yara_{name}"] = {"n": len(sel), "counts": dict(c),
                             "coverage": (len(sel) - c.get("none", 0)) / max(1, len(sel)),
                             "single_family": sum(c[f] for f in FAMS) / max(1, len(sel))}
    av, n = agree([(h["yara_family"], h["avclass_fam3"]) for h in H if h["vt_known"]])
    M["rules_vs_avclass"] = {"agreement": av, "n": n,
                             "confusion": dict(Counter(f"{h['avclass_fam3']}->{h['yara_family']}" for h in H
                                                       if h["vt_known"] and h["avclass_fam3"] in FAMS))}
    per = {}
    with open(out / "knn.jsonl", "w") as fh:
        for r in runs:
            kf = knn_family(r)
            for u, (f, c) in kf.items():
                fh.write(json.dumps({"run": r.name, "unit": u, "knn_family": f, "conf": c}) + "\n")
            cache = Path(a.e19_cache) / f"e19_{r.name}.json" if a.e19_cache else None
            thr = jload(cache)["U2"]["thr_prec95"] if cache and cache.exists() else None
            d = {"thr_prec95": thr}
            for name, vk in (("unknown", False), ("known", True)):
                sel = [h for h in H if h["vt_known"] == vk]
                d[f"agree_{name}"], d[f"n_{name}"] = agree([(kf[h["unit"]][0], h["yara_family"]) for h in sel])
                if thr is not None:
                    d[f"agree_{name}_at_thr"], d[f"n_{name}_at_thr"] = agree(
                        [(kf[h["unit"]][0], h["yara_family"]) for h in sel if kf[h["unit"]][1] >= thr - 1e-9])
                d[f"confusion_{name}"] = dict(Counter(f"{h['yara_family']}->{kf[h['unit']][0]}" for h in sel
                                                      if h["yara_family"] in FAMS))
            per[r.name] = d
            log(f"{r.name}: kNN vs YARA unknown {d['agree_unknown']} (n {d['n_unknown']}) known {d['agree_known']}")
    M["knn_vs_yara"] = {"per_run": per}
    for k in ("agree_unknown", "agree_known", "agree_unknown_at_thr", "agree_known_at_thr"):
        v = [d[k] for d in per.values() if d.get(k) is not None]
        if v:
            M["knn_vs_yara"][k] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                                   "n_runs": len(v), "values": v}
    json.dump(M, open(out / "metrics.json", "w"), indent=1, sort_keys=True)
    log("done", json.dumps({k: v for k, v in M.items() if k != "knn_vs_yara"})[:800])
    print(out)


if __name__ == "__main__":
    main()
