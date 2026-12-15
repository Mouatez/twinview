"""Pack the experiment outputs (run dirs) into one tar.zst per experiment group, sanitized on the fly.

    python3 -I release/pack_outputs.py --patterns <private pattern file> --release-v2 <dir> --addon <dir> \
        --out <dataset dir> [--jobs 6] [--only <group,...>]

Sources (read-only, never changed):
  --release-v2  the release-v2 bundle: runs/<run>/, logs/
  --addon       the E30-E32 add-on: runs/{e30,e31,e32,checks}/<run>/, logs/, data/e32/
Every member path is relative to the work dir (WORK): runs/<run>/..., logs/..., data/e32/...
Extract all tars into one dir and set WORK=<that dir>. Run dir names are not changed (configs and figure
sidecars refer to them). The add-on parts of a run (adv-*, def-*) go into the E31/E32 tars under the same run dir.

Per file: text and .gz contents are rewritten by release/sanitize.py rules; binary weights are scanned only.
Skipped (with a reason in pack_report.json): byte/packet tensors, files that start with an ELF or pcap magic,
raw VirusTotal reports, Python caches, binary files with a leak-pattern hit.
Absolute symlinks are made relative when the target is in the packed tree; otherwise they are dropped.
Tar headers: uid/gid 0, no user or group names, mode 0644 (files) / 0755 (dirs).

Outputs in --out: experiment-outputs/<group>.tar.zst (split into .part-NN when > 20 GB),
experiment-outputs/<group>.files.tsv (member, size, sha256, action), runs_index.csv, pack_report.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sanitize import Rules, expand, is_text, magic, rewrite  # noqa: E402

RESTRICTED = {"static_hc_bytes.npy", "net_flow_pkt.npy"}
SPLIT_AT = 20 * 10 ** 9
PART = 19 * 10 ** 9
TS = re.compile(r"^\d{4}-\d{2}-\d{2}-\d{4}-")

# (regex on the run name without the time stamp, group, experiments, paper items, description)
CLASSES = [
    (r"^xv-f-srand-jv3-s\d$", "main-models-random-split", "E4-E14,E24,E27-E29",
     "Tab. 4, 5, 11, 12; Figs. 1-9, 11-14, 19", "TwinView main model (LoRA), S-rand split"),
    (r"^xv-f-scamp-jv3-s\d$", "main-models-campaign-split", "E4,E7,E9,E24,E25", "Tab. 4, 11; Fig. 7",
     "TwinView main model (LoRA), S-camp split"),
    (r"^xv-rerun-f-srand-jv3-s\d$", "reproducibility-checks", "F7 rerun", "reproducibility note",
     "end-to-end rerun of the S-rand s0 main model"),
    (r"^xv-f-srand-frac[0-9.]+-jv3-s\d$", "training-size-e18", "E18", "Fig. 16 (training size panel)",
     "main model trained on a fraction of the S-rand training set"),
    (r"^xv-f-srand-x(\d|4a|4b|7hm)-s\d$", "ablations-x0-x8", "E3,E26", "Tab. 6; Figs. 3 (X0), 4 (X0), 13, 14, 19 (X0)",
     "loss/encoder ablation X0-X8 of the main model (codes in the dataset README)"),
    (r"^xv-f-srand-(leaky|m1|nh|np)-s\d$", "ablations-masking-hardneg", "E20,E22", "Tab. 6; Figs. 4 (leaky), 13, 14",
     "view-spec ablation (leaky = no masks, m1 = extra tool mask, nh = network header only, "
     "np = network payload only)"),
    (r"^xv-f-srand-drop-.+-s\d$", "ablations-masking-hardneg", "E26", "Tab. 6",
     "feature-group drop ablation (one atom group removed from the view texts)"),
    (r"^xv-f-lofo-.+-jv3-s\d$", "leave-one-family-out", "E12", "Tab. 12",
     "leave-one-family-out model"),
    (r"^xv-f-loao-.+-jv3-s\d$", "leave-one-arch-out", "E17", "Tab. 12; Fig. 7", "leave-one-ISA-out model"),
    (r"^xv-f-stime-jv3-s\d$", "time-split", "E15", "Tab. 12", "time split model (VT first submission date)"),
    (r"^xv-f-sunk-jv3-s\d$", "vt-unknown", "E14,E19", "Tab. 12; Fig. 11", "model tested on VT-unknown binaries"),
    (r"^xv-f-srunsplit-jv3-s\d$", "run-split-e21", "E21", "supplementary shortcut check, not in the paper",
     "split by sandbox run instead of by binary (shortcut check)"),
    (r"^bl-f-(srand|scamp)-trees-", "baselines-trees", "E24,E25", "Tab. 4; Fig. 13",
     "tree baselines (random forest, XGBoost, LightGBM) on handcrafted features"),
    (r"^bl-f-(srand|scamp)-cca-", "baselines-cca", "E4,E24", "Tab. 4; Figs. 3, 5, 13, 14", "CCA baseline"),
    (r"^bl-f-(srand|scamp)-malconv-", "baselines-malconv", "E24,E25", "Tab. 4; Fig. 13", "MalConv baseline"),
    (r"^bl-f-(srand|scamp)-pktcnn-", "baselines-packet-cnn", "E24,E25", "Tab. 4; Fig. 13", "packet CNN baseline"),
    (r"^xv-views-e30-", "drift-incremental-e30", "E30", "Tab. 7; Fig. 16", "E30 training views of one time cut"),
    (r"^xv-e30-t\d-", "drift-incremental-e30", "E30", "Tab. 7; Fig. 16",
     "E30 drift run (T1 re-embed, T2 fine-tune, T3 retrain) at one time cut"),
    (r"^xv-views-f-srand-mit$", "adaptive-attack-e31", "E31", "Figs. 17, 18", "E31 mitigation training views"),
    (r"^xv-f-srand-mit-jv3-s\d$", "adaptive-attack-e31", "E31", "Figs. 17, 18",
     "E31 mitigation model (adversarial augmentation); also holds its E32 def-* outputs"),
    (r"^xv-e32-d2-", "defences-e32", "E32", "Tab. 8; Figs. 17, 18", "E32 defence D2 run (outputs; the adapter was not kept)"),
    (r"^xv-views-", "training-views", "all", "inputs of the trained runs; Fig. 1 example",
     "training views: unit lists, view texts, split"),
    (r"^robust-", "robustness", "E23", "Fig. 15", "robustness inputs (perturbed texts)"),
    (r"^(xv-agg-|f5-agg-)", "aggregates", "E1-E29", "Tab. 6; Figs. 8, 10, 15, 16", "aggregate over runs"),
    (r"^study-labelnoise$", "label-noise-study", "E1-E4", "label cleaning of the aggregates (Tab. 4, 6)",
     "label-noise study (units with doubtful labels)"),
    (r"^e19-yara$", "yara-e19", "E19", "Tab. 12 and §6.5 text", "YARA family scan of the VT-unknown units"),
    (r"recompute", "reproducibility-checks", "F7,F8 checks", "reproducibility note",
     "metrics computed again from the raw outputs"),
]
ADDON_SUB = {"e31": ("adaptive-attack-e31", "E31", "Figs. 17, 18", "E31 attack outputs (adv-*) of this run"),
             "e32": ("defences-e32", "E32", "Tab. 8; Figs. 17, 18", "E32 defence outputs (def-*, adv-e32-*)"),
             "checks": ("reproducibility-checks", "E30-E32 checks", "reproducibility note",
                        "E30-E32 recompute check")}


def classify(run: str):
    name = TS.sub("", run)
    for rx, g, e, item, d in CLASSES:
        if re.search(rx, name):
            return g, e, item, d
    raise KeyError(f"no group for run {run}")


def split_seed(run: str):
    name = TS.sub("", run)
    m = re.search(r"-s(\d)$", name)
    seed = m.group(1) if m else ""
    sp = ""
    for k, v in (("srand", "S-rand"), ("scamp", "S-camp"), ("stime", "S-time"), ("sunk", "S-unk"),
                 ("srunsplit", "S-runsplit")):
        if f"-{k}" in name:
            sp = v
    m = re.search(r"-lofo-([a-z]+)", name)
    if m:
        sp = f"LOFO {m.group(1)}"
    m = re.search(r"-loao-([a-z0-9_-]+?)-jv3", name) or re.search(r"views-f-loao-(.+)$", name)
    if m:
        sp = f"LOAO {m.group(1)}"
    m = re.search(r"(\d{4}-\d{2}-\d{2})", name)
    if "e30" in name and m:
        sp = f"time cut {m.group(1)}"
    return sp, seed


# ---------------------------------------------------------------- enumerate
def enumerate_sources(r2: Path, ad: Path):
    """Yield (merged path, source path, group, run, part)."""
    for d in sorted((r2 / "runs").iterdir()):
        g = classify(d.name)[0]
        yield from _walk(d, f"runs/{d.name}", g, d.name, "run")
    for sub in ("e30", "e31", "e32", "checks"):
        for d in sorted((ad / "runs" / sub).iterdir()):
            if sub in ADDON_SUB and not (sub == "e32" and "xv-e32-d2" in d.name):
                g = ADDON_SUB[sub][0]
            else:
                g = classify(d.name)[0]
            yield from _walk(d, f"runs/{d.name}", g, d.name, f"addon-{sub}")
    yield from _walk(r2 / "logs", "logs", "logs", "", "logs")
    yield from _walk(ad / "logs", "logs", "logs", "", "addon-logs")
    yield from _walk(ad / "data" / "e32", "data/e32", "defences-e32", "", "addon-data")


def _walk(base: Path, rel: str, g: str, run: str, part: str):
    if not base.exists():
        return
    for dp, dn, fn in os.walk(base):
        dn.sort()
        for f in sorted(fn) + sorted(x for x in dn if os.path.islink(os.path.join(dp, x))):
            p = Path(dp) / f
            yield rel + "/" + str(p.relative_to(base)), p, g, run, part


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------- pack one group
def pack_group(group: str, items: list, all_paths: set, patterns: str, out: Path, level: int, threads: int):
    rules = Rules(patterns)
    ed = out / "experiment-outputs"
    tar_path = ed / f"{group}.tar.zst"
    rep = {"group": group, "skipped": [], "symlinks_fixed": 0, "symlinks_dropped": [], "rewritten": 0,
           "binary_hits": [], "members": 0, "bytes_in": 0}
    z = subprocess.Popen(["zstd", "-q", f"-{level}", f"-T{threads}", "-f", "-o", str(tar_path)],
                         stdin=subprocess.PIPE)
    rows = []
    with tarfile.open(fileobj=z.stdin, mode="w|", format=tarfile.PAX_FORMAT) as tf:
        for mp, src, _g, _run, _part in items:
            name = Path(mp).name
            mp2 = rules.name(mp)
            if mp2 != mp:
                rep["skipped"].append([mp, "member name has a private string (renamed)"])
            ti = tarfile.TarInfo(mp2)
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            st = os.lstat(src)
            ti.mtime = int(st.st_mtime)
            if os.path.islink(src):
                tgt = os.readlink(src)
                t2 = rules.text(tgt)
                if t2.startswith("$WORK/"):
                    tgt_m = t2[len("$WORK/"):]
                    if tgt_m in all_paths:
                        ti.type = tarfile.SYMTYPE
                        ti.linkname = os.path.relpath(tgt_m, os.path.dirname(mp2))
                        ti.mode = 0o777
                        tf.addfile(ti)
                        rep["symlinks_fixed"] += 1
                        rows.append([mp2, 0, "", "symlink->" + ti.linkname])
                        continue
                elif not os.path.isabs(tgt):
                    ti.type = tarfile.SYMTYPE
                    ti.linkname = tgt
                    ti.mode = 0o777
                    tf.addfile(ti)
                    rows.append([mp2, 0, "", "symlink->" + tgt])
                    continue
                rep["symlinks_dropped"].append(mp)
                continue
            if name in RESTRICTED or name.endswith(".pyc") or "__pycache__" in mp:
                rep["skipped"].append([mp, "restricted tensor or python cache"])
                continue
            b = src.read_bytes()
            rep["bytes_in"] += len(b)
            mg = magic(b)
            if mg:
                rep["skipped"].append([mp, f"magic {mg}"])
                continue
            if name.endswith(".json") and b'"last_analysis_results"' in b[:2_000_000]:
                rep["skipped"].append([mp, "raw VirusTotal report"])
                continue
            nb, act = rewrite(rules, name, b)
            if act == "scan-only":
                low = name.lower()
                if low.endswith((".pt", ".pkl", ".joblib", ".safetensors", ".npz")) or len(b) < 50_000_000:
                    pieces = expand(mp, b)
                else:  # large numeric arrays: header and string content only
                    pieces = expand(mp, b[:4096]) if not low.endswith(".npy") else expand(mp, b)
                hits = {}
                for lab, piece in pieces:
                    for k, v in rules.scan_bytes(piece, binary=not is_text(piece)).items():
                        hits[k] = hits.get(k, 0) + v
                if hits:
                    rep["binary_hits"].append([mp, hits])
                    rep["skipped"].append([mp, f"binary file with leak-pattern hits {sorted(hits)}"])
                    continue
            if nb != b:
                rep["rewritten"] += 1
            ti.size = len(nb)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(nb))
            rows.append([mp2, len(nb), sha(nb), act])
            rep["members"] += 1
    z.stdin.close()
    os.chmod(tar_path, 0o644)
    if z.wait() != 0:
        raise RuntimeError(f"zstd failed for {group}")
    size = tar_path.stat().st_size
    rep["tar_bytes"] = size
    rep["tar_files"] = [tar_path.name]
    if size > SPLIT_AT:
        subprocess.run(["split", "-b", str(PART), "-d", "-a", "2", str(tar_path), str(tar_path) + ".part-"],
                       check=True)
        tar_path.unlink()
        rep["tar_files"] = sorted(p.name for p in ed.glob(f"{group}.tar.zst.part-*"))
    with open(ed / f"{group}.files.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["member", "size", "sha256", "action"])
        w.writerows(rows)
    return rep


# Model files are in the model repository (CC BY-NC 4.0 for the adapters), not in the dataset tars:
# the LoRA adapter dir of each run, the baseline models and the hashed-MLP weights (release/stage_models.py).
# release/hf_to_work.sh links them back into the run dirs.
MODEL_MEMBER = re.compile(r"^runs/[^/]+/(adapter/.+|models/[^/]+\.(joblib|pt)|[^/]+\.pt)$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patterns", required=True)
    ap.add_argument("--release-v2", type=Path, required=True)
    ap.add_argument("--addon", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--level", type=int, default=9)
    ap.add_argument("--only", default="")
    ap.add_argument("--override", type=Path, default=None,
                    help="dir with fixed copies of single files at their member path (e.g. re-saved pickles)")
    ap.add_argument("--dry", action="store_true", help="only enumerate, index and report collisions")
    a = ap.parse_args()
    t0 = time.time()
    (a.out / "experiment-outputs").mkdir(parents=True, exist_ok=True)
    seen, groups, coll, moved = {}, {}, [], []
    index = {}
    for mp, src, g, run, part in enumerate_sources(a.release_v2, a.addon):
        if mp in seen:
            s0 = seen[mp]
            same = (os.path.islink(s0) and os.path.islink(src)) or (
                not os.path.islink(s0) and not os.path.islink(src) and os.path.getsize(s0) == os.path.getsize(src)
                and (os.path.samefile(s0, src) or Path(s0).read_bytes() == Path(src).read_bytes()))
            coll.append([mp, str(part), "identical" if same else "DIFFERENT"])
            continue
        if a.override and (a.override / mp).is_file():
            src = a.override / mp
        seen[mp] = src
        if MODEL_MEMBER.match(mp):
            moved.append(mp)
            continue
        groups.setdefault(g, []).append((mp, src, g, run, part))
        if run:
            key = (run, g)
            if key not in index:
                if part.startswith("addon-") and part[6:] in ADDON_SUB and classify(run)[0] != g:
                    _, e, item, d = ADDON_SUB[part[6:]]
                else:
                    _, e, item, d = classify(run)
                sp, seed = split_seed(run)
                index[key] = [run, g, e, item, sp, seed, d]
    with open(a.out / "runs_index.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["run_dir", "group", "experiment", "paper_item", "split", "seed", "description"])
        w.writerows(sorted(index.values(), key=lambda r: (r[1], r[0])))
    all_paths = set(seen)
    summary = {"groups": {g: len(v) for g, v in sorted(groups.items())}, "collisions": coll}
    print(json.dumps({"groups": summary["groups"], "n_collisions": len(coll), "model_files_left_out": len(moved),
                      "different": [c for c in coll if c[2] != "identical"]}, indent=1), flush=True)
    if a.dry:
        return
    todo = [g for g in sorted(groups, key=lambda g: -sum(os.path.getsize(i[1]) for i in groups[g]
                                                          if not os.path.islink(i[1])))
            if not a.only or g in a.only.split(",")]
    reps = []
    threads = max(2, (os.cpu_count() or 8) // a.jobs)
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(pack_group, g, groups[g], all_paths, a.patterns, a.out, a.level, threads): g for g in todo}
        for f in cf.as_completed(futs):
            r = f.result()
            reps.append(r)
            print(f"done {r['group']}: {r['members']} members, {r['tar_bytes'] / 1e9:.2f} GB, "
                  f"skipped {len(r['skipped'])}, links fixed {r['symlinks_fixed']}, "
                  f"dropped {len(r['symlinks_dropped'])}, {time.time() - t0:.0f} s", flush=True)
    rp = a.out / "pack_report.json"
    old = json.loads(rp.read_text()) if rp.exists() and a.only else {"groups": {}}
    old.setdefault("groups", {}).update({r["group"]: r for r in reps})
    old["collisions"] = coll
    rp.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
