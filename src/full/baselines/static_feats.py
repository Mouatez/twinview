"""F4 handcrafted static ELF features (E24 static baselines) -> one npz cache; optional raw-byte cache for MalConv.

    nix-shell nix/cpu.nix --run 'python -I src/full/baselines/static_feats.py \
        --views runs/<views f-srand> runs/<views f-scamp> --jobs 40 [--limit N] [--bytes 131072] [--out name]'

Static analysis only: the binary bytes are read from the raw zip member (manifest zip + member) and parsed;
nothing is executed. Parsed fields come from the P1 feature JSON of the same sha256
(data/features/static/<sha256>.json: pyelftools header and sections, capstone disassembly S5).
Feature groups (column name prefix):
  hdr.*   ELF header: class, endian, machine, type, osabi one-hot, entry (log2), n_phdr, n_shdr; tool fields
          hdr.tool.* (linkage, interp, stripped, has_shdr, log2 size) -- the P0 shortcut fields
  sec.*   section / segment counts, size and entropy quantiles, hashed section names (128, count + mean
          entropy), segment type counts
  sym.*   n_functions, n_objects, n_needed (sym.tool.needed.*: hashed DT_NEEDED, 32)
  byte.*  256-bin byte histogram, 16x16 byte-entropy histogram (EMBER style: 2048-byte windows, step 1024),
          entropy, zero / printable / high-byte fractions (first 4 MiB)
  str.*   strings (len >= 5) from the bytes: count, length histogram, counts per regex (IP, URL, domain, path,
          user agent, shell words), hashed string tokens (1024, log counts)
  op.*    capstone mnemonic 1-grams (hashed 512) and 2-grams (hashed 1024) of the S5 normalized lines
  pk.*    S6/S7 packer fields (window entropy quantiles, UPX magic and heuristic)
Output: WORK/data/full/baselines/<out>.npz with ids (static unit = sha256), X (float32), names; <out>.json
(args, git, unit counts, failures, seconds). --bytes N: also <out>_bytes.npy (uint8 [n, N], first N bytes,
0-padded) + <out>_bytes_len.npy, row order = ids (MalConv input).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402

FEAT = P.WORK / "data/features/static"
OUT = P.WORK / "data/full/baselines"
MAX_BYTES = 4 << 20
MACHINES = ["arm", "mips", "ppc", "x86", "x86_64", "m68k", "sh", "aarch64", "sparc", "other"]
H_SEC, H_NEED, H_STR, H_OP1, H_OP2 = 128, 32, 1024, 512, 1024
RE_STR = re.compile(rb"[\x20-\x7e]{5,}")
RE_IP = re.compile(rb"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
RE_URL = re.compile(rb"(?i)\b(?:https?|ftp|tftp)://")
RE_DOM = re.compile(rb"(?i)\b(?:[a-z0-9-]{1,63}\.)+(?:com|net|org|ru|cn|xyz|top|info|io|cc|pw|tk)\b")
RE_PATH = re.compile(rb"(?:^|\s)/(?:[\w.+-]+/)+[\w.+-]*")
RE_UA = re.compile(rb"(?i)mozilla/\d|user-agent|wget/|curl/")
SHELL = (b"busybox", b"wget ", b"chmod ", b"/bin/sh", b"rm -rf", b"cd /tmp", b"killall", b"iptables", b"tftp ",
         b"/dev/watchdog", b"/proc/")
STR_LEN_BINS = [5, 8, 12, 16, 24, 32, 64, 128, 1 << 30]


def names() -> list[str]:
    n = ["hdr.class64", "hdr.big_endian"] + [f"hdr.machine.{m}" for m in MACHINES]
    n += [f"hdr.type.{t}" for t in ("EXEC", "DYN", "REL", "other")] + [f"hdr.osabi.{o}" for o in ("sysv", "linux", "other")]
    n += ["hdr.entry_log2", "hdr.n_phdr", "hdr.n_shdr",
          "hdr.tool.static", "hdr.tool.interp", "hdr.tool.stripped", "hdr.tool.has_shdr", "hdr.tool.size_log2"]
    n += ["sec.n_sections", "sec.n_segments"] + [f"sec.size_q{q}" for q in (0, 50, 90, 100)] + \
         [f"sec.ent_q{q}" for q in (0, 50, 90, 100)] + [f"sec.name.{i}" for i in range(H_SEC)] + \
         [f"sec.name_ent.{i}" for i in range(H_SEC)] + [f"sec.seg.{t}" for t in ("load", "dynamic", "interp", "note",
                                                                                   "gnu_stack", "tls", "other")]
    n += ["sym.n_functions", "sym.n_objects", "sym.n_needed"] + [f"sym.tool.needed.{i}" for i in range(H_NEED)]
    n += [f"byte.hist.{i}" for i in range(256)] + [f"byte.ent.{i}_{j}" for i in range(16) for j in range(16)]
    n += ["byte.entropy", "byte.frac_zero", "byte.frac_print", "byte.frac_high", "byte.size_log2"]
    n += ["str.n_log", "str.mean_len"] + [f"str.len.{b}" for b in STR_LEN_BINS[:-1]] + \
         ["str.n_ip", "str.n_url", "str.n_domain", "str.n_path", "str.n_ua"] + [f"str.shell.{i}" for i in range(len(SHELL))] + \
         [f"str.tok.{i}" for i in range(H_STR)]
    n += ["op.n_insn"] + [f"op.1g.{i}" for i in range(H_OP1)] + [f"op.2g.{i}" for i in range(H_OP2)]
    n += [f"pk.win_ent_q{i}" for i in range(5)] + ["pk.frac_win_gt7", "pk.upx_magic", "pk.upx", "pk.packed_heuristic",
                                                    "pk.mem_file_ratio"]
    return n


NAMES = names()
COL = {n: i for i, n in enumerate(NAMES)}


def h(s: str, n: int) -> int:
    return zlib.crc32(s.encode("utf-8", "replace")) % n


def ent_of(c: np.ndarray) -> float:
    t = c.sum()
    if t == 0:
        return 0.0
    p = c[c > 0] / t
    return float(-(p * np.log2(p)).sum())


def byte_feats(d: bytes, x: np.ndarray):
    a = np.frombuffer(d[:MAX_BYTES], np.uint8)
    if not len(a):
        return
    c = np.bincount(a, minlength=256).astype(np.float64)
    x[COL["byte.hist.0"]:COL["byte.hist.0"] + 256] = c / len(a)
    # EMBER byte-entropy histogram: window 2048, step 1024; entropy bin (16) x high nibble (16)
    W, S = 2048, 1024
    H = np.zeros((16, 16))
    if len(a) < W:
        wins = [a]
    else:
        n = 1 + (len(a) - W) // S
        idx = np.arange(n)[:, None] * S + np.arange(W)[None, :]
        wins = a[idx] if n <= 4096 else a[idx[np.linspace(0, n - 1, 4096).astype(int)]]
    for w in wins:
        nib = np.bincount(w >> 4, minlength=16).astype(np.float64)
        p = nib[nib > 0] / len(w)
        e = -(p * np.log2(p)).sum() * 2  # 0..8
        H[min(15, int(e * 2)), :] += nib
    H /= max(1.0, H.sum())
    x[COL["byte.ent.0_0"]:COL["byte.ent.0_0"] + 256] = H.ravel()
    x[COL["byte.entropy"]] = ent_of(c)
    x[COL["byte.frac_zero"]] = c[0] / len(a)
    x[COL["byte.frac_print"]] = c[0x20:0x7f].sum() / len(a)
    x[COL["byte.frac_high"]] = c[0x80:].sum() / len(a)
    x[COL["byte.size_log2"]] = math.log2(1 + len(d))
    strs = RE_STR.findall(d[:MAX_BYTES])
    x[COL["str.n_log"]] = math.log1p(len(strs))
    if strs:
        L = np.array([len(s) for s in strs])
        x[COL["str.mean_len"]] = L.mean()
        hb = np.histogram(L, bins=STR_LEN_BINS)[0]
        x[COL["str.len.5"]:COL["str.len.5"] + len(hb)] = hb / len(L)
    blob = d[:MAX_BYTES]
    for k, rx in (("ip", RE_IP), ("url", RE_URL), ("domain", RE_DOM), ("path", RE_PATH), ("ua", RE_UA)):
        x[COL[f"str.n_{k}"]] = math.log1p(len(rx.findall(blob)))
    for i, w in enumerate(SHELL):
        x[COL[f"str.shell.{i}"]] = math.log1p(blob.count(w))
    tc = Counter(h(s.decode("ascii"), H_STR) for s in strs)
    b0 = COL["str.tok.0"]
    for k, v in tc.items():
        x[b0 + k] = math.log1p(v)


def json_feats(js: dict, x: np.ndarray):
    s1 = js.get("S1") or {}
    x[COL["hdr.class64"]] = s1.get("class") == "ELF64"
    x[COL["hdr.big_endian"]] = s1.get("endian") == "big"
    m = s1.get("machine", "")
    m = "sh" if str(m).startswith("sh") else m
    x[COL[f"hdr.machine.{m if m in MACHINES else 'other'}"]] = 1
    t = str(s1.get("type", "")).replace("ET_", "")
    x[COL[f"hdr.type.{t if t in ('EXEC', 'DYN', 'REL') else 'other'}"]] = 1
    o = str(s1.get("osabi", "")).replace("ELFOSABI_", "").lower()
    x[COL[f"hdr.osabi.{o if o in ('sysv', 'linux') else 'other'}"]] = 1
    try:
        x[COL["hdr.entry_log2"]] = math.log2(1 + int(str(s1.get("entry", "0")), 16))
    except ValueError:
        pass
    x[COL["hdr.n_phdr"]] = s1.get("n_phdr") or 0
    x[COL["hdr.n_shdr"]] = s1.get("n_shdr") or 0
    x[COL["hdr.tool.static"]] = s1.get("linkage") == "static"
    x[COL["hdr.tool.interp"]] = bool(s1.get("interp"))
    x[COL["hdr.tool.stripped"]] = bool(s1.get("stripped"))
    x[COL["hdr.tool.has_shdr"]] = bool(s1.get("has_shdr"))
    x[COL["hdr.tool.size_log2"]] = math.log2(1 + (s1.get("size") or 0))
    s2 = js.get("S2") or {}
    secs, segs = s2.get("sections") or [], s2.get("segments") or []
    x[COL["sec.n_sections"]] = len(secs)
    x[COL["sec.n_segments"]] = len(segs)
    if secs:
        sz = np.log2(1 + np.array([c.get("size") or 0 for c in secs], float))
        en = np.array([c.get("entropy") or 0 for c in secs], float)
        for q in (0, 50, 90, 100):
            x[COL[f"sec.size_q{q}"]] = np.percentile(sz, q)
            x[COL[f"sec.ent_q{q}"]] = np.percentile(en, q)
        cnt = Counter()
        es = Counter()
        for c in secs:
            k = h(c.get("name") or "-", H_SEC)
            cnt[k] += 1
            es[k] += c.get("entropy") or 0
        for k, v in cnt.items():
            x[COL["sec.name.0"] + k] = v
            x[COL["sec.name_ent.0"] + k] = es[k] / v
    for c in segs:
        t = str(c.get("type", "")).replace("PT_", "").lower()
        x[COL[f"sec.seg.{t if t in ('load', 'dynamic', 'interp', 'note', 'gnu_stack', 'tls') else 'other'}"]] += 1
    s4 = js.get("S4") or {}
    x[COL["sym.n_functions"]] = math.log1p(s4.get("n_functions") or 0)
    x[COL["sym.n_objects"]] = math.log1p(s4.get("n_objects") or 0)
    x[COL["sym.n_needed"]] = len(s4.get("needed") or [])
    for n in s4.get("needed") or []:
        x[COL["sym.tool.needed.0"] + h(n, H_NEED)] = 1
    s5 = js.get("S5") or {}
    mn = [ln.split(" ", 1)[0] for f in s5.get("functions") or [] for ln in f.get("insns") or []]
    x[COL["op.n_insn"]] = math.log1p(len(mn))
    if mn:
        c1 = Counter(h(a, H_OP1) for a in mn)
        c2 = Counter(h(a + " " + b, H_OP2) for a, b in zip(mn, mn[1:]))
        for k, v in c1.items():
            x[COL["op.1g.0"] + k] = v / len(mn)
        for k, v in c2.items():
            x[COL["op.2g.0"] + k] = v / max(1, len(mn) - 1)
    s6, s7 = js.get("S6") or {}, js.get("S7") or {}
    for i, v in enumerate((s6.get("win_entropy_q") or [])[:5]):
        x[COL[f"pk.win_ent_q{i}"]] = v
    x[COL["pk.frac_win_gt7"]] = s6.get("frac_win_gt7") or 0
    x[COL["pk.upx_magic"]] = bool(s7.get("upx_magic"))
    x[COL["pk.upx"]] = bool(s7.get("upx"))
    x[COL["pk.packed_heuristic"]] = bool(s7.get("packed_heuristic"))
    x[COL["pk.mem_file_ratio"]] = min(100.0, s7.get("max_mem_file_ratio") or 0)


_Z: dict = {}


def read_member(zname: str, member: str) -> bytes:
    if zname not in _Z:
        _Z[zname] = zipfile.ZipFile(P.raw(zname))
    return _Z[zname].read(member)


def _job(args):
    unit, zname, member, nbytes = args
    x = np.zeros(len(NAMES), np.float32)
    err = []
    try:
        js = json.load(open(FEAT / f"{unit}.json"))
        json_feats(js, x)
    except (OSError, ValueError) as e:
        err.append(f"json:{type(e).__name__}")
    raw = None
    try:
        d = read_member(zname, member)
        byte_feats(d, x)
        if nbytes:
            raw = np.zeros(nbytes, np.uint8)
            b = np.frombuffer(d[:nbytes], np.uint8)
            raw[: len(b)] = b
            raw = (raw, len(d))
    except (OSError, KeyError, zipfile.BadZipFile) as e:
        err.append(f"bytes:{type(e).__name__}")
    return unit, x, raw, err


def units_of(views: list) -> list[tuple]:
    """(sha256 unit, zip, member) of the static units of the views dirs (manifest rows)."""
    want = {}
    for v in views:
        for ln in open(Path(v) / "units.jsonl"):
            u = json.loads(ln)
            if u["view"] == "static":
                want[(u["corpus"], u["id"])] = u["unit"]
    out = {}
    for r in csv.DictReader(open(P.BUILD / "manifest.csv")):
        k = (r["corpus"], r["id"])
        if k in want and r["zip"] and r["member"]:
            out[want[k]] = (want[k], r["zip"], r["member"])
    return [out[k] for k in sorted(out)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--views", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bytes", type=int, default=0, help="also cache the first N raw bytes (MalConv)")
    ap.add_argument("--out", default="static_hc")
    a = ap.parse_args()
    t0 = time.time()
    jobs = units_of(a.views)
    if a.limit:
        jobs = jobs[:: max(1, len(jobs) // a.limit)][: a.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    ids, X, errs = [], np.zeros((len(jobs), len(NAMES)), np.float32), Counter()
    B = np.lib.format.open_memmap(OUT / f"{a.out}_bytes.npy.part", "w+", np.uint8, (len(jobs), a.bytes)) if a.bytes else None
    blen = np.zeros(len(jobs), np.int64)
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (u, x, raw, err) in enumerate(ex.map(_job, [(u, z, m, a.bytes) for u, z, m in jobs], chunksize=8)):
            ids.append(u)
            X[i] = x
            for e in err:
                errs[e] += 1
            if B is not None and raw is not None:
                B[i] = raw[0]
                blen[i] = raw[1]
            if i % 5000 == 0:
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(OUT / f"{a.out}.npz", ids=np.array(ids), X=X, names=np.array(NAMES))
    if B is not None:
        B.flush()
        del B
        os.replace(OUT / f"{a.out}_bytes.npy.part", OUT / f"{a.out}_bytes.npy")
        np.save(OUT / f"{a.out}_bytes_len.npy", blen)
    from full.baselines.common import git_hash
    rep = {"args": vars(a), "git": git_hash(), "n": len(ids), "n_features": len(NAMES), "errors": dict(errs),
           "seconds": round(time.time() - t0), "views": [str(Path(v).resolve()) for v in a.views]}
    json.dump(rep, open(OUT / f"{a.out}.json", "w"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
