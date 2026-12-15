"""E23 static evasion: `strip` copies of the test binaries -> static atoms (CPU; file edit only, nothing is run).

    python -I src/full/robust/statvar.py build --views runs/<views dir> [--parts test]
        [--corpora paired,iotmal,msrc,iotfw] [--variants base,strip,strip_rc] [--jobs 32] [--limit N] [--name f-srand]

Units: the static units of a xv_views.py views dir (units.jsonl) in --parts and --corpora. The bytes come from
the raw zip member (manifest zip, member); only the zip member of the analysed sha256 is used.
Variants (binutils `strip` from nix/cpu.nix, all targets; it edits a copy in WORK/tmp/robust and never runs it):
  base      the original bytes (check: must give the atoms of the main cache)
  strip     strip --strip-all  (symbol table and debug sections removed)
  strip_rc  strip --strip-all -R .comment -R .note -R .note.ABI-tag -R .note.gnu.build-id (also toolchain notes)
A file with no section table (strip: "has no sections") keeps its bytes (changed = false).
Features: feas/extract_static.extract_bytes, study/atoms.s9_bytes (S9), study/bridge.analyse (SB1-SB3); atoms:
study/atoms.static_atoms, kept: the static atoms of the views spec.
Packed vs unpacked (iotmalx), OLLVM (mollvm, iotobf): their atoms are in data/full/atoms_full already; see
src/full/robust/lists.py for the unit lists and pairs.

Output (new dir, never reused): WORK/runs/<YYYY-MM-DD-HHMM>-robust-static-<name>/ with
  cache/static.jsonl.gz + cache/meta.json   rows {"unit": "<sha256>@<variant>", "corpus", "atoms"}
  units.json   xembed direct list {"static": [...], "meta": {unit: {sha256, variant, corpus, id, part, label,
               family, isa, linkage, stripped_before, changed, size_before, size_after}}}
  status.csv, config.json (args, git commit, views, unit list sha256), log.txt, done.json (counts, base check)
"""
from __future__ import annotations

import argparse
import csv
import gzip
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402
from full.robust.netvar import git_hash, logger, new_run  # noqa: E402

TMP = P.WORK / "tmp/robust"
STRIP = {"strip": ["--strip-all"],
         "strip_rc": ["--strip-all", "-R", ".comment", "-R", ".note", "-R", ".note.ABI-tag", "-R", ".note.gnu.build-id"]}
_Z: dict = {}
_ATOMS: list = []


def _read(zname: str, member: str) -> bytes:
    if zname not in _Z:
        _Z[zname] = zipfile.ZipFile(P.raw(zname))
    return _Z[zname].read(member)


def strip_copy(d: bytes, args: list, tag: str) -> tuple[bytes | None, str]:
    """Write a copy (mode 0600), `strip <args> -o out in`, read the output, delete both. -> (bytes, message)."""
    TMP.mkdir(parents=True, exist_ok=True)
    src, dst = TMP / f"{os.getpid()}_{tag}.in", TMP / f"{os.getpid()}_{tag}.out"
    try:
        with open(src, "wb") as fh:
            fh.write(d)
        os.chmod(src, 0o600)
        p = subprocess.run(["strip", *args, "-o", str(dst), str(src)], capture_output=True, text=True, timeout=60)
        if p.returncode != 0 or not dst.exists():
            return None, (p.stderr.strip().splitlines() or [f"rc {p.returncode}"])[0][:200]
        return dst.read_bytes(), ""
    finally:
        for f in (src, dst):
            if f.exists():
                f.unlink()


def atoms_of(d: bytes, tag: str) -> dict:
    from feas import extract_static as ES
    from full.study import atoms as AT
    from full.study import bridge as BR
    js = ES.extract_bytes(d)
    try:
        br = BR.analyse(d, tag)
    except Exception as exc:  # noqa: BLE001  (bridge.py _job does the same)
        br = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}
    A = AT.static_atoms(js, AT.s9_bytes(d), None, br)
    return {a: [list(x) for x in A.get(a, [])] for a in _ATOMS if A.get(a)}


def _init(atoms):
    _ATOMS[:] = atoms


def _job(args):
    u, names = args
    out = []
    try:
        d = _read(u["zip"], u["member"])
    except Exception as exc:  # noqa: BLE001
        return [(u, n, "fatal", None, f"read: {exc}"[:200]) for n in names]
    if hashlib.sha256(d).hexdigest() != u["unit"]:
        return [(u, n, "sha_mismatch", None, "member bytes are not the analysed sha256 (upx unit?)") for n in names]
    for n in names:
        t = time.perf_counter()
        try:
            if n == "base":
                d2, msg = d, ""
            else:
                d2, msg = strip_copy(d, STRIP[n], u["unit"][:16])
                if d2 is None and "has no sections" in msg:
                    d2 = d  # no section table (sstrip-like): nothing left to strip, the copy = the original
            if d2 is None:
                out.append((u, n, "strip_fail", None, msg))
                continue
            row = {"unit": f"{u['unit']}@{n}", "corpus": u["corpus"], "atoms": atoms_of(d2, u["unit"][:12])}
            info = {"changed": d2 != d, "size_before": len(d), "size_after": len(d2),
                    "seconds": round(time.perf_counter() - t, 3)}
            out.append((u, n, "ok", (json.dumps(row, ensure_ascii=False), info), ""))
        except Exception as exc:  # noqa: BLE001
            out.append((u, n, "fatal", None, f"{type(exc).__name__}: {exc}"[:200]))
    return out


def cmd_build(a):
    views = Path(a.views)
    vcfg = json.load(open(views / "config.json"))
    atoms = list(vcfg["spec"]["static"]["atoms"])
    names = a.variants.split(",")
    corp, parts = set(a.corpora.split(",")), set(a.parts.split(","))
    U = [u for u in (json.loads(x) for x in open(views / "units.jsonl"))
         if u["view"] == "static" and u["part"] in parts and u["corpus"] in corp]
    man = {(r["corpus"], r["id"]): r for r in csv.DictReader(open(P.BUILD / "manifest.csv"))}
    for u in U:
        r = man.get((u["corpus"], u["id"]), {})
        u["zip"], u["member"] = r.get("zip", ""), r.get("member", "")
    U = [u for u in U if u["zip"] and u["member"]]
    if a.limit:
        U = [u for c in sorted(corp) for u in [x for x in U if x["corpus"] == c][: a.limit]]
    run = new_run("robust-static", a.name or views.name.split("-xv-views-")[-1])
    log = logger(run)
    (run / "cache").mkdir()
    lst = "\n".join(sorted(u["unit"] for u in U)).encode()
    json.dump({"kind": "robust-static", "args": vars(a), "git": git_hash(), "views": str(views.resolve()),
               "variants": names, "strip_args": STRIP, "atoms": atoms, "n_units": len(U),
               "units_sha256": hashlib.sha256(lst).hexdigest(),
               "strip_version": subprocess.run(["strip", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
               "host": os.uname().nodename, "started": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(run / "config.json", "w"), indent=1)
    log(f"{len(U)} static units x {len(names)} variants -> {run}")
    main_atoms = {}
    if "base" in names:
        want = {u["unit"] for u in U}
        with gzip.open(Path(vcfg["atoms_cache"]) / "static.jsonl.gz", "rt") as fh:
            for ln in fh:
                i = ln.find('"unit": "')
                if ln[i + 9:i + 9 + 64] not in want:
                    continue
                r = json.loads(ln)
                main_atoms[r["unit"]] = {k: v for k, v in r["atoms"].items() if k in atoms and v}
    t0 = time.time()
    st, meta, ids, base_eq = Counter(), {}, [], Counter()
    with gzip.open(run / "cache/static.jsonl.gz", "wt") as fh, open(run / "status.csv", "w", newline="") as sf, \
            ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(atoms,)) as ex:
        w = csv.writer(sf)
        w.writerow(["unit", "corpus", "variant", "status", "changed", "size_before", "size_after", "seconds", "error"])
        for i, res in enumerate(ex.map(_job, [(u, names) for u in U], chunksize=4)):
            for u, n, s, payload, msg in res:
                st[(n, s)] += 1
                if s != "ok":
                    w.writerow([u["unit"], u["corpus"], n, s, "", "", "", "", msg])
                    continue
                line, info = payload
                w.writerow([u["unit"], u["corpus"], n, s, int(info["changed"]), info["size_before"], info["size_after"],
                            info["seconds"], ""])
                fh.write(line + "\n")
                uid = f"{u['unit']}@{n}"
                ids.append(uid)
                meta[uid] = {"sha256": u["unit"], "variant": n, "corpus": u["corpus"], "id": u["id"], "part": u["part"],
                             "half": u.get("half", ""), "label": u["label"], "family": u.get("family", ""),
                             "isa": u["isa"], "linkage": u["linkage"], "stripped_before": u["stripped"],
                             "nd_group": u.get("nd_group", ""), **{k: info[k] for k in ("changed", "size_before", "size_after")}}
                if n == "base" and u["unit"] in main_atoms:
                    base_eq[json.loads(line)["atoms"] == main_atoms[u["unit"]]] += 1
            if i % 500 == 0:
                log(f"{i}/{len(U)} {dict((f'{k[0]}:{k[1]}', v) for k, v in st.items())} {time.time() - t0:.0f}s")
    json.dump({"built": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "robust-static", "static_units": len(ids),
               "atoms": atoms, "variants": names}, open(run / "cache/meta.json", "w"), indent=1)
    json.dump({"static": sorted(ids), "meta": meta}, open(run / "units.json", "w"))
    ch = Counter((m["variant"], m["corpus"], m["changed"]) for m in meta.values())
    done = {"status": {f"{k[0]}:{k[1]}": v for k, v in st.items()}, "units": len(ids),
            "base_equal_main_cache": {str(k): v for k, v in base_eq.items()},
            "changed": {f"{v}|{c}|{int(x)}": n for (v, c, x), n in sorted(ch.items())},
            "seconds": round(time.time() - t0)}
    json.dump(done, open(run / "done.json", "w"), indent=1)
    log(f"done {json.dumps(done)}")
    print(run)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--views", required=True)
    b.add_argument("--parts", default="test")
    b.add_argument("--corpora", default="paired,iotmal,msrc,iotfw")
    b.add_argument("--variants", default="base,strip,strip_rc")
    b.add_argument("--jobs", type=int, default=32)
    b.add_argument("--limit", type=int, default=0, help="debug: first N units per corpus")
    b.add_argument("--name", default=None)
    a = ap.parse_args()
    {"build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
