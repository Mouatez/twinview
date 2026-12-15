"""E31 problem-space check: the A1 string edits are applied to COPIES of the binaries with objcopy (binutils, no
execution). The static atoms are extracted again from the edited copies with the normal pipeline. The re-extracted
D-ss score must match the atom-level score (the same strings added to the atom dict) within a small tolerance.
Edited copies stay in a restricted sub dir of the run dir; they are never in the public release.

Two steps:
  prep (CPU, nix/cpu.nix: objcopy + pyelftools)
      python -I src/full/adv/problem_space.py prep <run dir> --prep <adv-prep> [--n 200] [--k 16]
      -> <run>/adv-problem/restricted/<md5>.elf (mode 0600) edited copies; cache (real + atom-level atoms);
         units.json (xembed direct list); injected.json (strings found again in the re-extracted S3).
  score (GPU)  source scripts/env.sh; CUDA_VISIBLE_DEVICES=<g> $PY -I src/full/adv/problem_space.py score \
      <run dir> --pr <run>/adv-problem --spec docs/full/spec_v1.json -> metrics.json (|real - atom| score diff).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feas"))
from full import paths as P  # noqa: E402

FAM3 = ("gafgyt", "mirai", "tsunami")


def cmd_prep(a):
    import extract_static as ES
    from full.study import atoms as AT
    from full.study import bridge as BR
    run = Path(a.run).resolve()
    out = Path(a.out or run / "adv-problem")
    restricted = out / "restricted"
    restricted.mkdir(parents=True, exist_ok=True)
    os.chmod(restricted, 0o700)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    targets = json.load(open(Path(a.prep) / "targets.json"))[: a.n]
    cand = json.load(open(Path(a.prep) / "cand_static.json"))
    # Inject the SAME feasible atoms as the A1 attack renders: S3.path strings (--add-section, scanned by the
    # whole-file string extractor) and S4.functions symbols (--add-symbol). S3.other is not in spec_v1, so it is
    # never rendered; using it was the bug behind injected_found_rate 0.0.
    strings = [kv[1] for kv in [tuple(x[:2]) for x in cand.get("S3.path", [])][: a.k]]
    symbols = [kv[1] for kv in [tuple(x[:2]) for x in cand.get("S4.functions", [])][: a.k]]
    # resolve zip/member per md5 from the manifest
    man = {r["md5"]: r for r in csv.DictReader(open(P.BUILD / "manifest.csv")) if r["corpus"] == "paired"}
    rows_out, meta, inj = [], {}, {}
    t0 = time.time()
    n_ok = 0
    for i, tg in enumerate(targets):
        r = man.get(tg["md5"])
        if not r or not r.get("zip") or not r.get("member"):
            continue
        try:
            b0 = BR._read(r["zip"], r["member"])
        except Exception:  # noqa: BLE001
            continue
        copy = restricted / f"{tg['md5']}.elf"
        copy.write_bytes(b0)
        os.chmod(copy, 0o600)
        edited = restricted / f"{tg['md5']}.adv.elf"
        # one printable path per line so the whole-file string scanner recovers each as its own string
        with tempfile.NamedTemporaryFile("w", suffix=".advstr", delete=False) as sf:
            sf.write("\n".join(strings) + "\n")
            sfn = sf.name
        cmd = ["objcopy", "--add-section", f".advstr={sfn}", "--set-section-flags", ".advstr=contents,readonly"]
        for si, nm in enumerate(symbols):  # best-effort feasible symbol add (STT_FUNC in .symtab)
            cmd += ["--add-symbol", f"{nm}=.text:{hex(0x1000 + si * 16)},function,global"]
        cmd += [str(copy), str(edited)]
        rc = subprocess.run(cmd, capture_output=True, text=True)
        os.unlink(sfn)
        if rc.returncode != 0 or not edited.exists():  # retry without symbols (some ELFs reject --add-symbol)
            with tempfile.NamedTemporaryFile("w", suffix=".advstr", delete=False) as sf:
                sf.write("\n".join(strings) + "\n")
                sfn = sf.name
            rc = subprocess.run(["objcopy", "--add-section", f".advstr={sfn}", "--set-section-flags",
                                 ".advstr=contents,readonly", str(copy), str(edited)], capture_output=True, text=True)
            os.unlink(sfn)
            symbols_used = []
        else:
            symbols_used = symbols
        if rc.returncode != 0 or not edited.exists():
            continue
        be = edited.read_bytes()
        try:
            js = ES.extract_bytes(be)
            br = BR.analyse(be, tg["unit"])
            A_real = AT.static_atoms(js, None, None, br, None)
            js0 = ES.extract_bytes(b0)
            br0 = BR.analyse(b0, tg["unit"])
            A_atom = AT.static_atoms(js0, None, None, br0, None)
        except Exception:  # noqa: BLE001
            continue
        # atom-level counterpart: add the same items to the SAME rendered atoms the A1 attack uses, skipping the
        # items the extractor deduplicates (attack.Present: S3 strings across S3 atoms, symbols by name)
        from full.adv.attack import Present
        pres = Present(A_atom)
        A_atom = {k: [list(x) for x in v] for k, v in A_atom.items()}
        for s_ in strings:
            if not pres.has("S3.path", "path", s_):
                A_atom.setdefault("S3.path", []).append(["S3", "path", s_])
                pres.add("S3.path", "path", s_)
        for s_ in symbols_used:
            if not pres.has("S4.functions", "function", s_):
                A_atom.setdefault("S4.functions", []).append(["S4", "function", s_])
                pres.add("S4.functions", "function", s_)
        # how many injected items reappear in the re-extracted atoms (per group)
        got_s = {v for atom, its in A_real.items() if atom.startswith("S3") for _, _, v in its}
        got_f = {v for _, _, v in A_real.get("S4.functions", [])}
        inj[tg["md5"]] = {"str_added": len(strings), "str_found": sum(s in got_s for s in strings),
                          "sym_added": len(symbols_used), "sym_found": sum(s in got_f for s in symbols_used)}
        A_side = dict(A_atom)
        for k_ in ("SB3.shape", "S3.credential"):
            A_side[k_] = [list(x) for x in A_real.get(k_, [])]
        for tag, A in (("real", A_real), ("atom", A_atom), ("side", A_side)):
            unit = f"{tg['md5']}@{tag}"
            rows_out.append(json.dumps({"unit": unit, "corpus": "paired",
                                        "atoms": {k: [list(x) for x in v] for k, v in A.items()}}, ensure_ascii=False))
            meta[unit] = {"md5": tg["md5"], "tag": tag, "family": tg["family"], "isa": tg["isa"]}
        n_ok += 1
        edited.unlink()  # keep only the pristine copy; the edited bytes are reproducible from it + the strings
        if i % 25 == 0:
            print(f"prep {i}/{len(targets)} ok={n_ok} ({time.time() - t0:.0f}s)", flush=True)
    with gzip.open(out / "cache" / "static.jsonl.gz", "wt") as fh:
        fh.write("\n".join(rows_out) + "\n")
    json.dump({"made": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(out / "cache" / "meta.json", "w"))
    json.dump({"static": [json.loads(r)["unit"] for r in rows_out], "meta": meta}, open(out / "units.json", "w"))
    json.dump(inj, open(out / "injected.json", "w"), indent=1)
    json.dump({"kind": "problem-prep", "run": str(run), "n_ok": n_ok, "k_strings": a.k,
               "restricted": str(restricted), "note": "pristine copies only; edited copies removed after extraction"},
              open(out / "config.json", "w"), indent=1)
    print(json.dumps({"n_ok": n_ok, "strings": a.k}))


def cmd_score(a):
    if a.defence != "none":
        return score_defended(a)
    import numpy as np
    from full.adv.score1 import Scorer
    pr = Path(a.pr).resolve()
    sc = Scorer(a.run, a.spec)
    U = json.load(open(pr / "units.json"))
    atoms = {}
    with gzip.open(pr / "cache" / "static.jsonl.gz", "rt") as fh:
        for ln in fh:
            if ln.strip():
                d = json.loads(ln)
                atoms[d["unit"]] = d["atoms"]
    ids = [u for u in U["static"] if u in atoms]
    texts = [sc.text(atoms[u], "static") for u in ids]
    E = sc.embed_texts(texts, "static")
    emb = {u: E[i] for i, u in enumerate(ids)}
    diffs, by_md5 = [], {}
    for u in ids:
        md5, tag = u.rsplit("@", 1)
        by_md5.setdefault(md5, {})[tag] = u
    side, flips = [], []
    for md5, d in by_md5.items():
        if "real" in d and "atom" in d:
            sr = sc.dss_logit(emb[d["real"]])
            sa = sc.dss_logit(emb[d["atom"]])
            cos = float(emb[d["real"]] @ emb[d["atom"]])
            diffs.append((abs(sr - sa), cos))
            flips.append(sc.dss_detected(emb[d["real"]]) == sc.dss_detected(emb[d["atom"]]))
            if "side" in d:
                side.append(abs(sr - sc.dss_logit(emb[d["side"]])))
    inj = json.load(open(pr / "injected.json"))
    ad = [x[0] for x in diffs]
    cs = [x[1] for x in diffs]

    def frate(added_k, found_k):
        v = [d[found_k] / d[added_k] for d in inj.values() if d.get(added_k)]
        return round(float(np.mean(v)), 4) if v else None
    res = {"kind": "problem-space", "run": str(a.run), "n": len(diffs),
           "score_absdiff_mean": round(float(np.mean(ad)), 6) if ad else None,
           "score_absdiff_max": round(float(np.max(ad)), 6) if ad else None,
           "score_absdiff_p95": round(float(np.quantile(ad, 0.95)), 6) if ad else None,
           "embed_cos_min": round(float(np.min(cs)), 6) if cs else None,
           "injected_found_rate": frate("str_added", "str_found"),
           "string_found_rate": frate("str_added", "str_found"),
           "symbol_found_rate": frate("sym_added", "sym_found"),
           "match_within_1e-4": round(float(np.mean([x <= 1e-4 for x in ad])), 4) if ad else None,
           "match_within_1e-2": round(float(np.mean([x <= 1e-2 for x in ad])), 4) if ad else None,
           "detect_decision_agree": round(float(np.mean(flips)), 4) if flips else None,
           "side_effects_note": "atom+side = the atom-level edit with SB3.shape and S3.credential taken from the "
                                "real extraction (side effects of the objcopy bytes that the atom model omits)",
           "match_within_1e-4_atom+side": round(float(np.mean([x <= 1e-4 for x in side])), 4) if side else None,
           "score_absdiff_mean_atom+side": round(float(np.mean(side)), 6) if side else None}
    json.dump(res, open(pr / "metrics.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def score_defended(a):
    """E32: the same check through a defended scorer (adv/defend.py make_scorer): score and decision of the real
    edited copy vs the atom-level edit (and atom + side effects). Writes a NEW dir <run>/adv-e32-problem-<defence>."""
    import numpy as np
    from full.adv.defend import make_scorer, new_dir
    pr = Path(a.pr).resolve()
    sc = make_scorer(a.run, a.spec, a.defence)
    U = json.load(open(pr / "units.json"))
    atoms = {}
    with gzip.open(pr / "cache" / "static.jsonl.gz", "rt") as fh:
        for ln in fh:
            if ln.strip():
                d = json.loads(ln)
                atoms[d["unit"]] = d["atoms"]
    st = {u: sc.state(atoms[u], need_z=False) for u in U["static"] if u in atoms}
    by_md5 = {}
    for u in st:
        md5, tag = u.rsplit("@", 1)
        by_md5.setdefault(md5, {})[tag] = u
    diff, agree, side, side_agree = [], [], [], []
    for d in by_md5.values():
        if "real" in d and "atom" in d:
            r, t = st[d["real"]], st[d["atom"]]
            diff.append(abs(r["logit"] - t["logit"]))
            agree.append(r["detected"] == t["detected"])
            if "side" in d:
                side.append(abs(r["logit"] - st[d["side"]]["logit"]))
                side_agree.append(r["detected"] == st[d["side"]]["detected"])
    res = {"kind": "problem-space-defended", "defence": a.defence, "run": str(a.run), "pr": str(pr), "n": len(diff),
           "score_absdiff_mean": round(float(np.mean(diff)), 6), "score_absdiff_max": round(float(np.max(diff)), 6),
           "match_within_1e-4": round(float(np.mean([x <= 1e-4 for x in diff])), 4),
           "detect_decision_agree": round(float(np.mean(agree)), 4),
           "match_within_1e-4_atom+side": round(float(np.mean([x <= 1e-4 for x in side])), 4) if side else None,
           "detect_decision_agree_atom+side": round(float(np.mean(side_agree)), 4) if side_agree else None,
           "real_detected_rate": round(float(np.mean([st[d["real"]]["detected"] for d in by_md5.values()
                                                       if "real" in d])), 4)}
    out = new_dir(Path(a.run).resolve() / f"adv-e32-problem-{a.defence}")
    json.dump(res, open(out / "metrics.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("run")
    p.add_argument("--prep", required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--out", default=None)
    q = sub.add_parser("score")
    q.add_argument("run")
    q.add_argument("--pr", required=True)
    q.add_argument("--spec", default=str(P.REPO / "docs/full/spec_v1.json"))
    q.add_argument("--defence", default="none", choices=["none", "d1", "d1g", "d2", "d1d2", "dssd1"])
    a = ap.parse_args()
    {"prep": cmd_prep, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
