"""F7/F8 release bundle on the GPU server: hard links of the run outputs, hash lists, MANIFEST.json, SHA256SUMS, tar parts.

    python -I src/full/release.py build   [--out W/release-v2]   hard-link runs, data lists, logs; copy the docs
    python -I src/full/release.py env     [--out W/release-v2]   env/: package lists of the nix envs, GPU/driver info
    python -I src/full/release.py restricted [--rout W/release-v2-restricted]
                                                                 the restricted part: raw byte / packet tensors
    python -I src/full/release.py manifest [--out W/release-v2]  MANIFEST.json (run -> commit, seed, config, split)
    python -I src/full/release.py scan    [--out W/release-v2]   refuse ELF / pcap / zip members and secret files
    python -I src/full/release.py sums    [--out W/release-v2]   SHA256SUMS over every file (relative paths)
    python -I src/full/release.py tar     [--out W/release-v2] [--tar W/release_tar_v2] [--part-gb 45]
                                                                 tar | zstd | split into parts, SHA256SUMS, checks
    (restricted part: sums --out W/release-v2-restricted; tar --out W/release-v2-restricted --tar W/release_tar_restricted)

Code: put the code at the release commit in OUT/code first (from the local repo):
    git archive --format=tar <commit> | ssh <gpu-server> "mkdir -p W/release/code && tar -x -C W/release/code"
    ssh <gpu-server> "echo <commit> > W/release/code/GIT_COMMIT"

What goes in (nothing is moved; files of 8 MiB or more are hard links, smaller files are copies):
  runs/     every full-phase run dir from 2026-12-05 21:16 on (views, xv-f-*, bl-f-*, robust-*, agg, f5-agg,
            f7-recompute, the F7 rerun), the label-noise study runs that xagg --clean reads; test, smoke and
            dry-run dirs and failed sub dirs (_failed*) are left out
  data/full unit sets and extra lists (hash lists + unit meta), H0 sets, atom caches (text), handcrafted
            feature matrices (no byte or packet tensors: static_hc_bytes.npy and net_flow_pkt.npy hold raw
            sample bytes and are left out)
  data/build splits/ (hash lists), manifest.csv, the CSV / JSON indexes and reports (no .part files)
  data/features  the per-unit feature JSON that the L3 string-match baseline of xeval.py reads: network/ (all runs)
            and static/ of the paired binaries (text features: strings, symbols, header fields; no bytes)
  data/dataset_sha256.txt  sha256 of the input zips (data/raw/SHA256SUMS); the zips are not in the release
  logs/     WORK/logs (text)
  spec/     docs/full/spec*.json of the code commit
  (The texts of the public release, README.md, REPRODUCE.md, LICENSE and NOTICE, are at the root of the code repository;
  this command does not copy them.)
  env/      (env command) package lists of the nix envs (cpu, paper, yara, GPU python), nvidia-smi, torch CUDA build
Restricted part (restricted command; GPU server only, not for the public upload): static_hc_bytes.npy (first 128 KiB of each
binary) and net_flow_pkt.npy (packet payload bytes) with their README and SHA256SUMS: the inputs of the MalConv and
packet-CNN baselines. They hold malware bytes.
Left out always: ELF binaries, pcaps, zip files, key files (.vt, .env, .key*, .secret*; scan fails on any of them).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full import paths as P  # noqa: E402

W = P.WORK
RUNS = W / "runs"
START = "2026-12-05-2116"
EXTRA_RUNS = ("2026-12-03-1730-study-labelnoise", "2026-12-03-1731-study-labelnoise")
SKIP_RUN = re.compile(r"(bl-test-|xv-views-test-|xv-views-smoke-|robust-static-test|robust-net-test|xv-f-srand-dry$)")
SKIP_PART = re.compile(r"(^_failed|\.part$|\.lock$|^\.nfs|__pycache__)")
SECRET = re.compile(r"^\.(vt|env|keys?|secrets?)(\..*)?$")
LINK_MIN = 8 << 20
NO_FILES = ("static_hc_bytes.npy", "net_flow_pkt.npy")
MAGIC = {b"\x7fELF": "ELF", b"\xd4\xc3\xb2\xa1": "pcap", b"\xa1\xb2\xc3\xd4": "pcap", b"\x4d\x3c\xb2\xa1": "pcap",
         b"\xa1\xb2\x3c\x4d": "pcap", b"\x0a\x0d\x0d\x0a": "pcapng", b"PK\x03\x04": "zip"}
# code commit of runs whose config has "HEAD" / "HEAD-dirty" (GPU-server copy without .git): logs/sync_commits.log and
# the stage notes (f0_data.md: b124e9f for F0 and the views; f1_main.md: fb1cdf3 for the first F1 runs)
SYNC = [("2026-12-05-0000", "b124e9f"), ("2026-12-05-2156", "fb1cdf3"), ("2026-12-05-2201", "3986406"),
        ("2026-12-06-0114", "7036478")]


def run_dirs() -> list[Path]:
    out = [RUNS / n for n in EXTRA_RUNS if (RUNS / n).is_dir()]
    for d in sorted(RUNS.iterdir()):
        if d.is_dir() and d.name[:15] >= START and not SKIP_RUN.search(d.name):
            out.append(d)
    return out


def link_tree(src: Path, dst: Path, n: list):
    """Every file of src under dst (same layout): hard link for files >= LINK_MIN bytes (embeddings, texts, weights:
    written once), a copy for the small files (configs, metrics, logs: a later append to a log must not change
    the release). A copy is made again when the source size or mtime changed. Skip SKIP_PART / NO_FILES."""
    if src.is_file():
        if SKIP_PART.search(src.name) or src.name in NO_FILES or SECRET.search(src.name):
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        st = src.stat()
        if dst.exists():
            ds = dst.stat()
            if ds.st_ino == st.st_ino or (ds.st_size == st.st_size and int(ds.st_mtime) == int(st.st_mtime)):
                return
            if st.st_size >= LINK_MIN:  # a stale copy of a file that grew: replace it with a link (atomic)
                tmp = dst.with_name(dst.name + ".relink")
                os.link(src, tmp)
                os.replace(tmp, dst)
                n[0] += 1
                return
        if st.st_size >= LINK_MIN:
            os.link(src, dst)
        else:
            shutil.copy2(src, dst)
        n[0] += 1
        n[1] += src.stat().st_size
        return
    for c in sorted(src.iterdir()):
        if SKIP_PART.search(c.name) or c.is_symlink():
            continue
        link_tree(c, dst / c.name, n)


def build(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    n = [0, 0]
    for d in run_dirs():
        link_tree(d, out / "runs" / d.name, n)
    full = W / "data/full"
    for f in sorted(full.iterdir()):
        if f.is_file() and f.suffix == ".json":
            link_tree(f, out / "data/full" / f.name, n)
    for sub in ("extra", "atoms_full"):
        link_tree(full / sub, out / "data/full" / sub, n)
    for f in ("static_hc.npz", "static_hc.json", "static_hc_bytes_len.npy", "net_flow.npz", "net_flow.json"):
        link_tree(full / "baselines" / f, out / "data/full/baselines" / f, n)
    b = W / "data/build"
    for f in sorted(b.iterdir()):
        if f.is_file() and f.suffix in (".csv", ".json"):
            link_tree(f, out / "data/build" / f.name, n)
    link_tree(b / "splits", out / "data/build/splits", n)
    shutil.copyfile(W / "data/raw/SHA256SUMS", out / "data/dataset_sha256.txt")
    link_tree(W / "logs", out / "logs", n)
    feat = W / "data/features"
    link_tree(feat / "network", out / "data/features/network", n)
    import csv
    with open(b / "manifest.csv") as fh:
        paired = sorted(r["sha256"] for r in csv.DictReader(fh) if r["corpus"] == "paired")  # static unit id
    for u in paired:
        if (feat / "static" / f"{u}.json").exists():
            link_tree(feat / "static" / f"{u}.json", out / "data/features/static" / f"{u}.json", n)
    code = out / "code"
    if (code / "docs/full").is_dir():
        (out / "spec").mkdir(exist_ok=True)
        for f in sorted((code / "docs/full").glob("spec*.json")):
            shutil.copyfile(f, out / "spec" / f.name)
    print(f"linked {n[0]} new files, {n[1] / 1e9:.2f} GB -> {out}")


# ---------------------------------------------------------------- env, restricted part
PKG_LIST = """import importlib.metadata as m, sys
print("python", sys.version.split()[0])
for d in sorted(m.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
    print(f"{d.metadata['Name']}=={d.version}")
"""


def env(out: Path):
    """out/env/: Python package lists of the nix envs (importlib.metadata inside each env), nix pins, GPU info."""
    e = out / "env"
    e.mkdir(parents=True, exist_ok=True)
    code = out / "code"
    lst = e / "pkglist.py"
    lst.write_text(PKG_LIST)

    def sh(c):
        return subprocess.run(["bash", "-c", c], capture_output=True, text=True, cwd=str(code))
    for name, cmd in (("cpu", f"nix-shell nix/cpu.nix --run 'python -I {lst}'"),
                      ("paper", f"nix-shell nix/paper.nix --run 'python -I {lst}'"),
                      ("yara", f"nix-shell nix/yara.nix --run 'python -I {lst}'"),
                      ("gpu", f"export WORK={W}; source scripts/env.sh >/dev/null 2>&1; $PY -I {lst}; $PY -I -c "
                              "'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, "
                              "\"cudnn\", torch.backends.cudnn.version())'")):
        r = sh(cmd)
        (e / f"packages_{name}.txt").write_text(r.stdout + (f"\n# rc {r.returncode}, stderr tail:\n{r.stderr[-2000:]}"
                                                            if r.returncode else ""))
        print(f"env {name}: rc {r.returncode}, {len(r.stdout.splitlines())} lines")
    for name, cmd in (("nvidia-smi.txt", "nvidia-smi; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv"),
                      ("host.txt", "uname -a; nix --version; nproc; grep MemTotal /proc/meminfo"),
                      ("nix_pins.txt", "grep -H -o 'nixpkgs/archive/[0-9a-f]*' nix/*.nix; grep -o 'github:NixOS/nixpkgs/[0-9a-f]*' "
                                       "flake.nix; grep -A6 '\"nixpkgs\": {' flake.lock | head -20")):
        (e / name).write_text(sh(cmd).stdout)
    print(f"env -> {e}")


def restricted(rout: Path):
    """The restricted part: hard links of the raw byte / packet tensors (malware bytes; GPU GPU server only)."""
    rout.mkdir(parents=True, exist_ok=True)
    n = [0, 0]
    base = W / "data/full/baselines"
    for f in NO_FILES:
        if (base / f).exists():
            d = rout / "data/full/baselines" / f
            d.parent.mkdir(parents=True, exist_ok=True)
            if not d.exists():
                os.link(base / f, d) if (base / f).stat().st_size >= LINK_MIN else shutil.copy2(base / f, d)
                n[0] += 1
    (rout / "README.md").write_text(
        "# Restricted part of the release (do not publish)\n\n"
        "These files hold raw malware bytes: `static_hc_bytes.npy` (the first 128 KiB of each binary, rows in the order "
        "of `ids` in the public `data/full/baselines/static_hc.npz`) and `net_flow_pkt.npy` (packet payload bytes, rows "
        "in the order of `ids` in `net_flow.npz`). The MalConv and packet-CNN baselines (`src/full/baselines/cnn.py`) "
        "read them. Keep this part on the work server. Do not execute or extract any sample from these files.\n"
        "Put the files into `<WORK>/data/full/baselines/` next to the public feature files. Check them with "
        "`sha256sum -c SHA256SUMS`.\n")
    print(f"restricted: {n[0]} files -> {rout}")


# ---------------------------------------------------------------- manifest
def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def resolve_git(g, ts: str):
    if isinstance(g, str) and re.fullmatch(r"[0-9a-f]{40}", g):
        return g, "config"
    c = [h for t, h in SYNC if t <= ts]
    return (c[-1] if c else None), "sync log (config git: %s)" % g


def manifest(out: Path):
    sums = {}
    for line in open(out / "data/dataset_sha256.txt"):
        h, f = line.split()
        sums[f] = h
    hf = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub" / "models--jinaai--jina-code-embeddings-0.5b" / "snapshots"
    revs = sorted(p.name for p in hf.iterdir()) if hf.is_dir() else []
    code_commit = (out / "code/GIT_COMMIT").read_text().strip() if (out / "code/GIT_COMMIT").exists() else None
    M = {"made": time.strftime("%Y-%m-%dT%H:%M:%S"), "code_commit": code_commit,
         "dataset": {"paired": "iot_malware_pcap_dataset.zip version 2 (2026-12-02)", "sha256": sums},
         "base_model": {"hf_id": "jinaai/jina-code-embeddings-0.5b", "revision": revs},
         "license": "MIT (code, data files, results; copyright 2026 ElMouatez Billah Karbab); see LICENSE and NOTICE",
         "unit_sets": {}, "runs": {}}
    rs = Path(str(out) + "-restricted") / "SHA256SUMS"
    if rs.exists():
        M["restricted_part"] = {"note": "raw byte / packet tensors (malware bytes), not public; sha256 of its files",
                                "sha256": dict(reversed(x.split("  ", 1)) for x in rs.read_text().splitlines())}
    for f in sorted((out / "data/full").glob("*.json")):
        M["unit_sets"][f.name] = sha_file(f)
    for d in sorted((out / "runs").iterdir()):
        r = {"dir": f"runs/{d.name}"}
        cfgp = d / "config.json"
        if cfgp.exists():
            try:
                c = json.load(open(cfgp))
            except ValueError:
                c = {}
            args = c.get("args")
            if isinstance(args, str):  # views configs keep args as a repr string
                args = {"repr": args}
            r["kind"] = c.get("kind")
            r["config_sha256"] = sha_file(cfgp)
            r["git"], r["git_source"] = resolve_git(c.get("git"), d.name[:15])
            r["seed"] = c.get("seed", (args or {}).get("seed") if isinstance(args, dict) else None)
            r["args"] = args
            for k in ("views", "dsmall", "dsmall_sha256", "spec_path"):
                if k in c:
                    r[k] = c[k]
            if "split_sha256" in c:  # views config: sha256 of the build split file the views read
                r["build_split_sha256"] = c["split_sha256"]
            if isinstance(c.get("spec"), dict):
                r["spec_version"] = c["spec"].get("version")
        if (d / "split.json").exists():
            r["split_sha256"] = sha_file(d / "split.json")
        v = r.get("views") or ((r.get("args") or {}).get("views") if isinstance(r.get("args"), dict) else None)
        if v and (Path(v) / "split.json").exists():
            r["views_split_sha256"] = sha_file(Path(v) / "split.json")
            vc = Path(v) / "config.json"
            if vc.exists():
                try:
                    vcj = json.load(open(vc))
                    r["unit_set"] = vcj.get("dsmall")
                    r["unit_set_sha256"] = vcj.get("dsmall_sha256")
                except ValueError:
                    pass
        r["sub_dirs"] = sorted(x.name for x in d.iterdir() if x.is_dir())
        M["runs"][d.name] = r
    json.dump(M, open(out / "MANIFEST.json", "w"), indent=1, sort_keys=True)
    print(f"MANIFEST.json: {len(M['runs'])} runs, {len(M['unit_sets'])} unit set files")


# ---------------------------------------------------------------- checks and sums
def files(out: Path):
    for root, dirs, fs in os.walk(out):
        dirs.sort()
        for f in sorted(fs):
            yield Path(root) / f


def scan(out: Path):
    bad = []
    n = 0
    for p in files(out):
        n += 1
        if SECRET.search(p.name):
            bad.append((str(p), "secret file name"))
            continue
        with open(p, "rb") as fh:
            head = fh.read(4)
        if head == b"PK\x03\x04" and p.suffix in (".npz", ".pt"):  # numpy / torch containers: check the members
            import zipfile
            with zipfile.ZipFile(p) as z:
                for m in z.namelist():
                    with z.open(m) as fh:
                        mh = fh.read(4)
                    if mh in MAGIC:
                        bad.append((f"{p}:{m}", MAGIC[mh]))
        elif head in MAGIC:
            bad.append((str(p), MAGIC[head]))
        if p.suffix in (".pcap", ".pcapng", ".elf", ".zip") or p.name in NO_FILES:
            bad.append((str(p), "name"))
    print(json.dumps({"files": n, "bad": bad[:50], "n_bad": len(bad)}))
    if bad:
        sys.exit(1)


def _sha(p):
    return sha_file(Path(p)), p


def sums(out: Path, jobs: int = 16):
    ps = [str(p) for p in files(out) if p != out / "SHA256SUMS"]  # nested SHA256SUMS files are listed
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(_sha, ps, chunksize=16))
    with open(out / "SHA256SUMS", "w") as fh:
        for h, p in sorted(res, key=lambda x: x[1]):
            fh.write(f"{h}  {os.path.relpath(p, out)}\n")
    print(f"SHA256SUMS: {len(res)} files")


def tar(out: Path, tdir: Path, part_gb: int):
    tdir.mkdir(parents=True, exist_ok=True)
    stem = tdir / f"{out.name}.tar.zst.part-"
    if list(tdir.glob(f"{out.name}.tar.zst.part-*")):
        raise SystemExit(f"parts exist in {tdir}; use a new --tar dir")
    cmd = (f"set -o pipefail; tar -C {out.parent} -cf - {out.name} | zstd -T16 -9 -q -c "
           f"| split -b {part_gb}G -d -a 2 - {stem}")
    t0 = time.time()
    subprocess.run(["bash", "-c", cmd], check=True)
    parts = sorted(tdir.glob(f"{out.name}.tar.zst.part-*"))
    subprocess.run(["bash", "-c", f"cd {tdir} && sha256sum {' '.join(p.name for p in parts)} > SHA256SUMS"],
                   check=True)
    chk = subprocess.run(["bash", "-c", f"cd {tdir} && sha256sum -c SHA256SUMS"], capture_output=True, text=True)
    ls = subprocess.run(["bash", "-c", f"set -o pipefail; cat {' '.join(map(str, parts))} | zstd -dc -q "
                         f"| tar -tf - | grep -v '/$' | wc -l"], capture_output=True, text=True)
    nf = sum(1 for _ in files(out))
    rep = {"parts": {p.name: p.stat().st_size for p in parts}, "total_bytes": sum(p.stat().st_size for p in parts),
           "release_bytes": sum(p.stat().st_size for p in files(out)), "sha256_check": chk.stdout.strip(),
           "sha256_rc": chk.returncode, "tar_files": int(ls.stdout.strip() or -1), "release_files": nf,
           "seconds": round(time.time() - t0)}
    json.dump(rep, open(tdir / "tar_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("build", "env", "restricted", "manifest", "scan", "sums", "tar"))
    ap.add_argument("--out", default=str(W / "release-v2"))
    ap.add_argument("--tar", default=str(W / "release_tar_v2"))
    ap.add_argument("--rout", default=str(W / "release-v2-restricted"))
    ap.add_argument("--part-gb", type=int, default=45)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    if a.cmd == "build":
        build(out)
    elif a.cmd == "env":
        env(out)
    elif a.cmd == "restricted":
        restricted(Path(a.rout))
    elif a.cmd == "manifest":
        manifest(out)
    elif a.cmd == "scan":
        scan(out)
    elif a.cmd == "sums":
        sums(out, a.jobs)
    else:
        tar(out, Path(a.tar), a.part_gb)


if __name__ == "__main__":
    main()
