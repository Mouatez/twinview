"""P0 build: one manifest row per sample of all corpora, one row per pcap run, near-duplicate groups.

Steps (each writes into BUILD = $WORK/data/build; run them in this order, `all` runs 1-4):
    python -I src/full/build.py scan     --jobs 90   # 1. noise.py filter on every pcap -> runs.csv
    python -I src/full/build.py census   --jobs 90   # 2. ELF census + TLSH (paired, iotmal) -> census.csv
    python -I src/full/build.py neardup  --jobs 90   # 3. TLSH edges <= 30 (paired x paired, paired x iotmal)
    python -I src/full/build.py manifest             # 4. manifest.csv + build_report.json
    python -I src/full/build.py campaigns            # after P1 only (needs the network feature JSON)

Rules:
- Paired (pcap set v2): id = md5. ISA: powerpc -> ppc, mips little endian -> mipsel. Family = AVClass2
  (`vt.avclass_family`), 5 classes gafgyt, mirai, tsunami, hajime, other; NULL/SINGLETON -> ''.
  A run is active when it keeps >= ACTIVE_MIN (10) packets after the noise filter. A binary is
  `active` (one active run), `low` (max kept 1-9) or `noise` (all runs keep 0; this includes empty captures).
- pcaponly: the source-repo traces whose md5 is not in v2 (the binary does not hash to its name).
  id = md5; no binary, so no ISA (the `debian-<arch>` host name would leak it; we do not use it).
- iotmal: family = family_norm ('unlabelled' -> ''). The one sha256 that is also in the paired set is left out.
- msrc: group = source variant. mollvm: one row per distinct sha256 (first row by pass, family, tree,
  binary, isa, opt). iotobf: class malware only, without the 795 sha256 that are also in mollvm.
- iotmalx: packed pairs = group packed, outcome dumped, dumped_raw 0. `iotmalx_packed` = the original
  (member of iot_malware.zip), `iotmalx_unpacked` = the `upx -d` copy (made in P1; sha256 from iotmalx).
- iotfw: kind exec in the paired ISAs (the E11 pool, fw_pool = 1). image_group = samples."group"
  (= min over its images of vendor/model_family = the group of its first image, sorted). fw_sources,
  fw_vendors, owrt_series list all images of the ELF. The capped training selection is made per split
  in splits.py (select_fw).
- Near-duplicate groups (nd_group): union-find over (a) TLSH distance <= 30 between paired binaries and
  between a paired binary and an iotmal sample of the same ISA (TLSH computed here from the bytes, with
  py-tlsh; VT `tlsh` exists for only about half of the known binaries and for no unknown one) and
  (b) the iotmal TLSH clusters (`cluster`, T = 30 over C u D). msrc: `msrc:<source_variant>`;
  mollvm/iotobf: own variant keys; iotfw: `fw:<image_group>`; iotmalx: `x:<original sha256>`.
- Census (paired; the iotmal/iotfw DBs carry the same columns): linkage, stripped, libc, upx exactly as
  in the iot-dataset census tool (README of bg59k): linkage dynamic = PT_INTERP; static-pie -> static.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feas import noise  # noqa: E402
from full import paths as P  # noqa: E402

ACTIVE_MIN = 10
TLSH_T = 30
ISA6 = ["arm", "mips", "mipsel", "x86", "ppc", "x86_64"]
FAM5 = {"gafgyt", "mirai", "tsunami", "hajime"}

COLS = ["id", "corpus", "label", "sha256", "md5", "isa", "size", "linkage", "upx", "stripped", "libc",
        "family", "family5", "family_raw", "family_source", "vt_known", "first_submission_date", "vt_malicious",
        "vt_threat_label", "vt_threat_family", "pool", "scan_year", "tlsh_cluster", "nd_group", "image_group",
        "fw_pool", "fw_source", "fw_vendor", "openwrt_version", "fw_sources", "fw_vendors", "owrt_series",
        "fw_n_images", "variant", "opt", "obf_pass", "pair", "activity", "n_runs", "n_runs_empty", "n_active",
        "max_kept", "runs", "zip", "member"]


def family5(f: str) -> str:
    if not f or f in ("unlabelled", "benign") or f.startswith("SINGLETON"):
        return ""
    return f if f in FAM5 else "other"


# ---------------------------------------------------------------- 1. noise scan
_Z: dict = {}


def _scan_one(args):
    src, ref = args  # src: zip path or "" (ref = file path)
    if src:
        if src not in _Z:
            _Z[src] = zipfile.ZipFile(src)
        data = _Z[src].read(ref)
    else:
        data = open(ref, "rb").read()
    name = ref.rsplit("/", 1)[-1]
    md5, run = name[:-5].split("_", 1)
    out = {"filename": name, "md5": md5, "run_id": run, "pcap_sha256": hashlib.sha256(data).hexdigest()}
    try:
        out.update(noise.summarize(noise.tshark_rows(data, noise.FIELDS)))
        out["error"] = ""
    except Exception as exc:  # noqa: BLE001  (one bad pcap must not stop the scan)
        out["error"] = type(exc).__name__[:60]
    return out


def pcaponly_files() -> list[Path]:
    v2 = {r[0] for r in P.ro(P.pcap_sqlite()).execute("SELECT filename FROM pcaps")}
    d = P.raw("pcaponly/pcaps")
    return sorted(d / f for f in os.listdir(d) if f.endswith(".pcap") and f not in v2)


def cmd_scan(a):
    zp = str(P.raw("iot_malware_pcap_dataset.zip"))
    with zipfile.ZipFile(zp) as z:
        members = sorted(m for m in z.namelist() if m.startswith(P.PFX["pcap"]) and m.endswith(".pcap"))
    jobs = [(zp, m) for m in members] + [("", str(f)) for f in pcaponly_files()]
    corpus = {m.rsplit("/", 1)[-1]: "paired" for m in members}
    if a.limit:
        jobs = jobs[: a.limit] + jobs[-min(a.limit, 20):]
    cols = ["filename", "md5", "run_id", "corpus", "packets", "noise", "kept", "kept_out", "kept_dns", "kept_tcp_syn",
            "kept_hosts", "active", "pcap_sha256", "error"]
    out = P.BUILD / "runs.csv"
    P.BUILD.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, r in enumerate(ex.map(_scan_one, jobs, chunksize=4)):
            r["corpus"] = corpus.get(r["filename"], "pcaponly")
            r["active"] = int(not r["error"] and int(r.get("kept", 0)) >= ACTIVE_MIN)
            rows.append(r)
            if i % 1000 == 0:
                print(f"scan {i}/{len(jobs)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    rows.sort(key=lambda r: r["filename"])
    with open(str(out) + ".part", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(str(out) + ".part", out)
    print(json.dumps({"pcaps": len(rows), "errors": sum(bool(r["error"]) for r in rows),
                      "by_corpus": Counter(r["corpus"] for r in rows), "active": sum(r["active"] for r in rows),
                      "seconds": round(time.time() - t0)}))


# ---------------------------------------------------------------- 2. census + TLSH
def census_bytes(d: bytes) -> dict:
    """linkage / stripped / libc / upx with the rules of the iot-dataset census tool (no execution)."""
    import io

    from elftools.elf.elffile import ELFFile
    out = {"upx": int(b"UPX!" in d), "linkage": "", "linkage_full": "", "stripped": "", "nsyms": 0, "libc": "",
           "interp": "", "error": ""}
    try:
        e = ELFFile(io.BytesIO(d))
        interp, has_dyn = "", False
        for seg in e.iter_segments():
            t = seg["p_type"]
            if t == "PT_INTERP":
                interp = d[seg["p_offset"]: seg["p_offset"] + seg["p_filesz"]].split(b"\0")[0].decode("latin1")
            elif t == "PT_DYNAMIC":
                has_dyn = True
        out["interp"] = interp
        if interp:
            lf = "dynamic"
        elif has_dyn and e["e_type"] == "ET_DYN":
            lf = "static-pie"
        else:
            lf = "static"
        out["linkage_full"], out["linkage"] = lf, "dynamic" if lf == "dynamic" else "static"
        if e["e_shoff"] == 0 or e["e_shnum"] == 0:
            out["stripped"] = "sstripped"
        else:
            st = None
            try:
                st = next((s for s in e.iter_sections() if s["sh_type"] == "SHT_SYMTAB"), None)
            except Exception:  # noqa: BLE001  (broken section table)
                pass
            out["stripped"] = "none" if st is not None else "stripped"
            if st is not None and st["sh_entsize"]:
                out["nsyms"] = st["sh_size"] // st["sh_entsize"]
    except Exception as exc:  # noqa: BLE001
        out["error"] = type(exc).__name__[:60]
        interp, has_dyn = "", False
    if out["upx"]:
        out["libc"] = "packed"
    elif interp:
        b = interp.rsplit("/", 1)[-1]
        out["libc"] = ("musl" if b.startswith("ld-musl") else "glibc" if b.startswith(("ld-linux", "ld.so", "ld64.so"))
                       else "uclibc" if b.startswith("ld-uClibc") else "unknown")
    else:
        fam = set()
        if b"/lib/ld-musl" in d or b"musl libc" in d:
            fam.add("musl")
        if b"__uClibc" in d or b"uClibc" in d:
            fam.add("uclibc")
        if b"dietlibc" in d:
            fam.add("dietlibc")
        if b"GLIBC_2." in d or (b"__libc_start_main" in d and b"GNU C Library" in d):
            fam.add("glibc")
        out["libc"] = fam.pop() if len(fam) == 1 else "unknown" if fam or has_dyn else "none"
    return out


def _census_one(args):
    import tlsh
    zp, member, corpus, hid = args
    if zp not in _Z:
        _Z[zp] = zipfile.ZipFile(zp)
    d = _Z[zp].read(member)
    r = {"corpus": corpus, "id": hid, "sha256": hashlib.sha256(d).hexdigest(), "md5": hashlib.md5(d).hexdigest(),
         "size": len(d), "tlsh": tlsh.hash(d) if len(d) >= 50 else "TNULL"}
    r.update(census_bytes(d))
    return r


def cmd_census(a):
    jobs = []
    zp = str(P.raw("iot_malware_pcap_dataset.zip"))
    for (md5,) in P.ro(P.pcap_sqlite()).execute("SELECT md5 FROM meta ORDER BY md5"):
        jobs.append((zp, P.PFX["paired"] + md5, "paired", md5))
    zm = str(P.raw("iotmal.zip"))
    for (sha,) in P.ro(P.raw("iotmal.meta.db")).execute("SELECT sha256 FROM samples ORDER BY sha256"):
        jobs.append((zm, P.PFX["iotmal"] + sha, "iotmal", sha))
    if a.limit:
        jobs = jobs[: a.limit] + jobs[-a.limit:]
    cols = ["corpus", "id", "sha256", "md5", "size", "tlsh", "linkage", "linkage_full", "stripped", "nsyms", "libc",
            "interp", "upx", "error"]
    out = P.BUILD / "census.csv"
    P.BUILD.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bad = 0
    with open(str(out) + ".part", "w", newline="") as fh, ProcessPoolExecutor(a.jobs) as ex:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        for i, r in enumerate(ex.map(_census_one, jobs, chunksize=16)):
            want = r["md5"] if r["corpus"] == "paired" else r["sha256"]
            if want != r["id"]:
                bad += 1
                r["error"] = (r["error"] + " hash_mismatch").strip()
            w.writerow(r)
            if i % 5000 == 0:
                print(f"census {i}/{len(jobs)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    os.replace(str(out) + ".part", out)
    print(json.dumps({"rows": len(jobs), "hash_mismatch": bad, "seconds": round(time.time() - t0)}))
    if bad:
        sys.exit(1)


# ---------------------------------------------------------------- 3. TLSH near-duplicate edges
_ND: dict = {}


def _nd_init(pq, allq):
    _ND["paired"], _ND["all"] = pq, allq


def _nd_chunk(args):
    import tlsh
    isa, lo, hi = args
    q = _ND["paired"][isa]
    g = _ND["all"][isa]  # paired first (same order as q), then iotmal
    out = []
    for i in range(lo, hi):
        a_id, a_h = q[i]
        for j in range(i + 1, len(g)):  # paired x paired once (j > i), paired x iotmal all
            b_id, b_h = g[j]
            dist = tlsh.diff(a_h, b_h)
            if dist <= TLSH_T:
                out.append((a_id, b_id, dist))
    return out


def cmd_neardup(a):
    isa_of = paired_isa()
    isa_of.update({s: i for s, i in P.ro(P.raw("iotmal.meta.db")).execute("SELECT sha256, isa FROM samples")})
    pq, mq = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(P.BUILD / "census.csv")):
        if r["tlsh"] in ("", "TNULL") or r["id"] not in isa_of:
            continue
        (pq if r["corpus"] == "paired" else mq)[isa_of[r["id"]]].append((f"{r['corpus']}:{r['id']}", r["tlsh"]))
    for d in (pq, mq):
        for v in d.values():
            v.sort()
    allq = {isa: pq[isa] + mq.get(isa, []) for isa in pq}
    tasks = []
    for isa, q in pq.items():
        step = max(1, len(q) // (4 * a.jobs) + 1)
        tasks += [(isa, lo, min(lo + step, len(q))) for lo in range(0, len(q), step)]
    t0 = time.time()
    edges = []
    with ProcessPoolExecutor(a.jobs, initializer=_nd_init, initargs=(dict(pq), allq)) as ex:
        for part in ex.map(_nd_chunk, tasks):
            edges += part
    edges.sort()
    with open(P.BUILD / "neardup_edges.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["a", "b", "tlsh_dist"])
        w.writerows(edges)
    print(json.dumps({"paired_with_tlsh": sum(map(len, pq.values())), "iotmal_with_tlsh": sum(map(len, mq.values())),
                      "edges": len(edges), "paired_paired": sum(e[1].startswith("paired:") for e in edges),
                      "threshold": TLSH_T, "seconds": round(time.time() - t0)}))


# ---------------------------------------------------------------- 4. manifest
class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def paired_isa() -> dict:
    out = {}
    for md5, arch, endian in P.ro(P.pcap_sqlite()).execute("SELECT md5, arch, endian FROM meta"):
        out[md5] = {"powerpc": "ppc", "mips": "mips" if endian == "big" else "mipsel"}.get(arch, arch)
    return out


def load_runs() -> dict:
    by = defaultdict(list)
    p = P.BUILD / "runs.csv"
    if not p.exists():
        print("manifest: runs.csv missing; activity columns stay empty (run `scan` first)", file=sys.stderr)
        return by
    for r in csv.DictReader(open(p)):
        by[(r["corpus"], r["md5"])].append(r)
    return by


def activity(runs: list[dict]) -> dict:
    if not runs:
        return {"activity": "", "n_runs": 0, "n_runs_empty": 0, "n_active": 0, "max_kept": "", "runs": ""}
    kept = [int(r["kept"] or 0) for r in runs if not r["error"]]
    mk = max(kept, default=0)
    return {"activity": "active" if mk >= ACTIVE_MIN else "low" if mk > 0 else "noise",
            "n_runs": len(runs), "n_runs_empty": sum(r["packets"] in ("", "0") for r in runs),
            "n_active": sum(int(r["active"]) for r in runs), "max_kept": mk,
            "runs": ";".join(sorted(r["run_id"] for r in runs))}


def iotmal_alias() -> dict:
    b = dict(P.ro(P.raw("iotmal.meta.db")).execute("SELECT key, value FROM build"))
    return json.loads(b.get("family_alias", "{}"))


def rows_paired(runs, census) -> list[dict]:
    isa = paired_isa()
    out = []
    q = """SELECT md5, sha256, size, vt_known, first_submission_date, malicious, vt_threat_label, vt_threat_family,
                  avclass_family FROM meta_vt ORDER BY md5"""
    for md5, sha, size, known, fsd, mal, tl, tf, av in P.ro(P.pcap_sqlite()).execute(q):
        c = census.get(("paired", md5), {})
        av = av or ""
        out.append({"id": md5, "corpus": "paired", "label": "malware", "sha256": sha, "md5": md5, "isa": isa[md5],
                    "size": size, "linkage": c.get("linkage", ""), "upx": c.get("upx", ""),
                    "stripped": c.get("stripped", ""), "libc": c.get("libc", ""),
                    "family": family5(av), "family5": family5(av), "family_raw": av,
                    "family_source": "avclass2", "vt_known": known, "first_submission_date": fsd or "",
                    "vt_malicious": "" if mal is None else mal, "vt_threat_label": tl or "",
                    "vt_threat_family": tf or "", "zip": P.ZIP["paired"], "member": P.PFX["paired"] + md5,
                    **activity(runs.get(("paired", md5), []))})
    return out


def rows_pcaponly(runs) -> list[dict]:
    md5s = sorted({m for (c, m) in runs if c == "pcaponly"})
    return [{"id": m, "corpus": "pcaponly", "label": "malware", "md5": m, "nd_group": f"pcaponly:{m}",
             "family_source": "", **activity(runs[("pcaponly", m)])} for m in md5s]


def rows_iotmal(exclude_sha: set, census) -> list[dict]:
    out = []
    q = """SELECT sha256, md5, size, isa, linkage, upx, stripped, libc, family, family_norm, pool, scan_date,
                  positives, cluster FROM samples ORDER BY sha256"""
    for sha, md5, size, isa, link, upx, strp, libc, fam, fn, pool, sd, pos, cl in P.ro(P.raw("iotmal.meta.db")).execute(q):
        if sha in exclude_sha:
            continue
        f = "" if fn == "unlabelled" else fn
        out.append({"id": sha, "corpus": "iotmal", "label": "malware", "sha256": sha, "md5": md5 or "", "isa": isa,
                    "size": size, "linkage": link, "upx": upx, "stripped": strp, "libc": libc, "family": f,
                    "family5": family5(f), "family_raw": fam if fam is not None else "", "family_source": "iotmal_norm",
                    "vt_malicious": "" if pos is None else pos, "pool": pool, "scan_year": (sd or "")[:4],
                    "tlsh_cluster": cl, "zip": P.ZIP["iotmal"], "member": P.PFX["iotmal"] + sha})
    return out


def rows_msrc() -> list[dict]:
    out = []
    q = """SELECT sha256, family, source_variant, isa, opt_level, static, stripped, size_bytes, libc FROM samples
           WHERE build_status = 'ok' AND accept_pass = 1 ORDER BY sha256"""
    for sha, fam, var, isa, opt, st, strp, size, libc in P.ro(P.raw("msrc.meta.db")).execute(q):
        out.append({"id": sha, "corpus": "msrc", "label": "malware", "sha256": sha, "isa": isa, "size": size,
                    "linkage": "static" if st else "dynamic", "upx": 0, "stripped": "stripped" if strp else "none",
                    "libc": libc, "family": fam, "family5": family5(fam), "family_raw": fam, "family_source": "msrc",
                    "variant": var, "opt": opt, "nd_group": f"msrc:{var}", "zip": P.ZIP["msrc"],
                    "member": P.PFX["msrc"] + sha})
    return out


def rows_mollvm() -> list[dict]:
    seen, out = set(), []
    q = """SELECT sha256, family, variant, isa, opt_level, pass, size_bytes FROM samples
           ORDER BY sha256, pass, family, tree, binary, isa, opt_level"""
    for sha, fam, var, isa, opt, ps, size in P.ro(P.raw("mollvm.meta.db")).execute(q):
        if sha in seen:
            continue
        seen.add(sha)
        out.append({"id": sha, "corpus": "mollvm", "label": "malware", "sha256": sha, "isa": isa, "size": size,
                    "family": fam, "family5": family5(fam), "family_raw": fam, "family_source": "msrc",
                    "variant": var, "opt": opt, "obf_pass": f"ollvm:{ps}", "nd_group": f"mollvm:{var}",
                    "zip": P.ZIP["mollvm"], "member": P.PFX["mollvm"] + sha})
    return out


def rows_iotobf(exclude_sha: set) -> list[dict]:
    out = []
    q = """SELECT sha256, family, project, variant, isa, opt, backend, pass, size_bytes FROM samples
           WHERE class = 'malware' ORDER BY sha256"""
    for sha, fam, proj, var, isa, opt, be, ps, size in P.ro(P.raw("iotobf.meta.db")).execute(q):
        if sha in exclude_sha:
            continue
        out.append({"id": sha, "corpus": "iotobf", "label": "malware", "sha256": sha, "isa": isa, "size": size,
                    "family": fam, "family5": family5(fam), "family_raw": fam, "family_source": "iotobf",
                    "variant": f"{proj}/{var}", "opt": opt, "obf_pass": f"{be}:{ps}",
                    "nd_group": f"iotobf:{proj}/{var}", "zip": P.ZIP["iotobf"], "member": P.PFX["iotobf"] + sha})
    return out


def rows_iotmalx(alias: dict) -> list[dict]:
    out = []
    q = """SELECT s.sha256, s.orig_sha256, s.isa, s.pool, s.family, s.positives, s.scan_date, m.member
           FROM samples s JOIN map m ON m.orig_sha256 = s.orig_sha256 AND m."group" = s."group"
           WHERE s."group" = 'packed' AND s.outcome = 'dumped' AND s.dumped_raw = '0' AND m.outcome = 'dumped'
           ORDER BY s.orig_sha256"""
    for dump, orig, isa, pool, fam, pos, sd, member in P.ro(P.raw("iotmalx.meta.db")).execute(q):
        f = alias.get(fam or "", fam or "")
        f = "" if (f == "unlabelled" or f.startswith("SINGLETON")) else f
        base = {"label": "malware", "isa": isa, "family": f, "family5": family5(f), "family_raw": fam or "",
                "family_source": "iotmalx", "vt_malicious": pos or "", "pool": pool, "scan_year": (sd or "")[:4],
                "nd_group": f"x:{orig}"}
        out.append({**base, "id": orig, "corpus": "iotmalx_packed", "sha256": orig, "upx": 1, "pair": dump,
                    "zip": P.ZIP["iotmalx_packed"], "member": member})
        out.append({**base, "id": dump, "corpus": "iotmalx_unpacked", "sha256": dump, "upx": 0, "pair": orig,
                    "zip": "", "member": ""})  # bytes made by `upx -d` in P1
    return out


def owrt_series(v: str) -> str:
    return ".".join((v or "").split(".")[:2])


def rows_iotfw() -> list[dict]:
    db = P.ro(P.raw("iotfw.meta.db"))
    isa_in = ",".join(f"'{i}'" for i in ISA6)
    samples = db.execute(f"""SELECT sha256, isa, size, linkage, upx, stripped, libc, "group", n_images FROM samples
                             WHERE kind = 'exec' AND isa IN ({isa_in}) ORDER BY sha256""").fetchall()
    want = {s[0] for s in samples}
    imgs = defaultdict(list)
    for elf, img, src, ven, mf, ver in db.execute("""SELECT DISTINCT p.elf_sha256, i.image_sha256, i.source, i.vendor,
            i.model_family, i.version FROM provenance p JOIN images i USING (image_sha256) WHERE p.in_release = 1"""):
        if elf in want:
            imgs[elf].append((f"{ven}/{mf}", img, src, ven, ver or ""))
    out = []
    for sha, isa, size, link, upx, strp, libc, grp, nimg in samples:
        im = sorted(imgs[sha])
        first = im[0] if im else ("", "", "", "", "")
        out.append({"id": sha, "corpus": "iotfw", "label": "benign", "sha256": sha, "isa": isa, "size": size,
                    "linkage": link, "upx": upx, "stripped": strp, "libc": libc, "family": "benign",
                    "family_source": "iotfw", "image_group": grp, "nd_group": f"fw:{grp}", "fw_pool": 1,
                    "fw_source": first[2], "fw_vendor": first[3],
                    "openwrt_version": first[4] if first[2] == "openwrt" else "",
                    "fw_sources": ";".join(sorted({x[2] for x in im})), "fw_vendors": ";".join(sorted({x[3] for x in im})),
                    "owrt_series": ";".join(sorted({owrt_series(x[4]) for x in im if x[2] == "openwrt"})),
                    "fw_n_images": nimg, "zip": P.ZIP["iotfw"], "member": P.PFX["iotfw"] + sha,
                    "_first_group": first[0]})
    return out


def nd_groups(rows: list[dict]) -> dict:
    """Union-find over TLSH edges and iotmal clusters -> nd_group per 'corpus:id' (paired, iotmal)."""
    uf = UF()
    for r in rows:
        if r["corpus"] in ("paired", "iotmal"):
            k = f"{r['corpus']}:{r['id']}"
            uf.find(k)
            if r["corpus"] == "iotmal" and r.get("tlsh_cluster"):
                uf.union(k, f"cl:{r['tlsh_cluster']}")
    p = P.BUILD / "neardup_edges.csv"
    n_edges = 0
    if p.exists():
        for e in csv.DictReader(open(p)):
            if e["a"] in uf.p and e["b"] in uf.p:
                uf.union(e["a"], e["b"])
                n_edges += 1
    else:
        print("manifest: neardup_edges.csv missing; paired groups are singletons (run `neardup` first)", file=sys.stderr)
    comp = defaultdict(list)
    for k in list(uf.p):
        if not k.startswith("cl:"):
            comp[uf.find(k)].append(k)
    out = {}
    for ks in comp.values():
        rep = min(ks, key=lambda k: (not k.startswith("paired:"), k))  # a paired member names the group if any
        for k in ks:
            out[k] = "nd:" + rep
    return out, n_edges


def cmd_manifest(a):
    t0 = time.time()
    runs = load_runs()
    census = {}
    cp = P.BUILD / "census.csv"
    if cp.exists():
        census = {(r["corpus"], r["id"]): r for r in csv.DictReader(open(cp))}
    else:
        print("manifest: census.csv missing; paired linkage/libc/upx/stripped stay empty", file=sys.stderr)
    pair = rows_paired(runs, census)
    pair_sha = {r["sha256"] for r in pair}
    mal = rows_iotmal(pair_sha, census)
    moll = rows_mollvm()
    rows = (pair + rows_pcaponly(runs) + mal + rows_msrc() + moll + rows_iotobf({r["sha256"] for r in moll})
            + rows_iotmalx(iotmal_alias()) + rows_iotfw())
    nd, n_edges = nd_groups(rows)
    grp_mismatch = 0
    for r in rows:
        if r["corpus"] in ("paired", "iotmal"):
            r["nd_group"] = nd[f"{r['corpus']}:{r['id']}"]
        if r["corpus"] == "iotfw":
            grp_mismatch += r.pop("_first_group") != r["image_group"]
    # uniqueness: (corpus, id) and sha256 over the corpora that train or test as one population
    ids = Counter((r["corpus"], r["id"]) for r in rows)
    assert max(ids.values()) == 1, [k for k, v in ids.items() if v > 1][:5]
    shas = Counter(r["sha256"] for r in rows if r.get("sha256") and r["corpus"] not in ("iotmalx_packed",
                                                                                         "iotmalx_unpacked"))
    dup_sha = [s for s, n in shas.items() if n > 1]
    P.BUILD.mkdir(parents=True, exist_ok=True)
    out = P.BUILD / "manifest.csv"
    with open(str(out) + ".part", "w", newline="") as fh:
        w = csv.DictWriter(fh, COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(str(out) + ".part", out)
    rep = report(rows, runs)
    rep.update({"neardup_edges_used": n_edges, "iotfw_group_vs_first_image_mismatch": grp_mismatch,
                "dup_sha256_across_corpora": len(dup_sha), "seconds": round(time.time() - t0, 1)})
    json.dump(rep, open(P.BUILD / "build_report.json", "w"), indent=1, default=int)
    print(json.dumps({k: rep[k] for k in ("rows", "dup_sha256_across_corpora", "neardup_edges_used")}, default=int))


def report(rows, runs) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["corpus"]].append(r)
    pr = by["paired"]
    known = [r for r in pr if str(r["vt_known"]) == "1"]
    unk = [r for r in pr if str(r["vt_known"]) == "0"]
    nd_sizes = Counter(Counter(r["nd_group"] for r in pr + by["iotmal"]).values())
    fw = by["iotfw"]
    return {
        "rows": Counter(r["corpus"] for r in rows),
        "paired": {
            "isa": Counter(r["isa"] for r in pr), "activity": Counter(r["activity"] for r in pr),
            "runs": sum(len(v) for (c, _), v in runs.items() if c == "paired"),
            "binaries_2plus_active_runs": sum(int(r["n_active"] or 0) >= 2 for r in pr),
            "vt_known": len(known), "vt_unknown": len(unk),
            "vt_unknown_active_by_isa": Counter(r["isa"] for r in unk if r["activity"] == "active"),
            "family_known": Counter(r["family"] or "none" for r in known),
            "family_raw_other": Counter(r["family_raw"] for r in pr if r["family"] == "other"),
            "low_detection_lt5": sum(1 for r in known if r["vt_malicious"] != "" and int(r["vt_malicious"]) < 5),
            "first_submission_peaks": Counter(r["first_submission_date"][:7] for r in known).most_common(5),
            "first_submission_years": Counter(r["first_submission_date"][:4] for r in known),
            "time_cut_2017_12_01": {"train": sum(r["first_submission_date"] < "2017-12-01" for r in known),
                                    "train_active": sum(r["first_submission_date"] < "2017-12-01"
                                                        and r["activity"] == "active" for r in known),
                                    "test": sum(r["first_submission_date"] >= "2017-12-01" for r in known),
                                    "test_active": sum(r["first_submission_date"] >= "2017-12-01"
                                                       and r["activity"] == "active" for r in known)},
            "linkage": Counter(r["linkage"] for r in pr), "upx": Counter(str(r["upx"]) for r in pr),
            "stripped": Counter(r["stripped"] for r in pr), "libc": Counter(r["libc"] for r in pr),
        },
        "pcaponly": {"md5": len(by["pcaponly"]), "runs": sum(int(r["n_runs"]) for r in by["pcaponly"]),
                     "activity": Counter(r["activity"] for r in by["pcaponly"])},
        "iotmal": {"pool": Counter(r["pool"] for r in by["iotmal"]),
                   "family_seen": Counter(r["family"] or "unlabelled" for r in by["iotmal"] if r["pool"] == "seen"),
                   "isa": Counter(r["isa"] for r in by["iotmal"]), "linkage": Counter(r["linkage"] for r in by["iotmal"]),
                   "seen_years": Counter(r["scan_year"] for r in by["iotmal"] if r["pool"] == "seen")},
        "neardup_group_sizes_paired_iotmal": dict(sorted(nd_sizes.items())),
        "msrc": {"family": Counter(r["family"] for r in by["msrc"]), "isa": Counter(r["isa"] for r in by["msrc"]),
                 "variants": len({r["variant"] for r in by["msrc"]})},
        "mollvm": {"pass": Counter(r["obf_pass"] for r in by["mollvm"])},
        "iotobf": {"n": len(by["iotobf"]), "family": Counter(r["family"] for r in by["iotobf"]).most_common(8)},
        "iotmalx_pairs": len(by["iotmalx_packed"]),
        "iotfw": {"isa": Counter(r["isa"] for r in fw), "linkage": Counter(r["linkage"] for r in fw),
                  "image_groups": len({r["image_group"] for r in fw}),
                  "multi_source_elf": sum(";" in r["fw_sources"] for r in fw),
                  "by_first_source": Counter(r["fw_source"] for r in fw)},
    }


# ---------------------------------------------------------------- 5. campaigns (after P1)
def cmd_campaigns(a):
    """C2 campaigns over all paired binaries with src/feas/campaigns.py. Needs P1 network JSON per run."""
    feat = Path(a.features)
    if not feat.is_dir() or not any(feat.iterdir()):
        sys.exit(f"campaigns: no network features in {feat}. Run this step after P1 (network extraction).")
    tmp = P.BUILD / "campaigns_input.csv"
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["hash", "corpus", "split", "activity", "runs"])
        for r in csv.DictReader(open(P.BUILD / "manifest.csv")):
            if r["corpus"] == "paired":
                w.writerow([r["id"], "paired", "", r["activity"], r["runs"]])
    import subprocess
    subprocess.run([sys.executable, "-I", str(P.REPO / "src/feas/campaigns.py"), "--manifest", str(tmp),
                    "--features", str(feat), "--out", str(P.BUILD / "campaigns.csv")], check=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("scan", "census", "neardup", "all"):
        s = sub.add_parser(name)
        s.add_argument("--jobs", type=int, default=90)
        s.add_argument("--limit", type=int, default=0, help="smoke test: first/last N items only")
    sub.add_parser("manifest")
    c = sub.add_parser("campaigns")
    c.add_argument("--features", default=str(P.WORK / "data/features/network"))
    a = ap.parse_args()
    if a.cmd == "all":
        for f in (cmd_scan, cmd_census, cmd_neardup, cmd_manifest):
            f(a)
    else:
        {"scan": cmd_scan, "census": cmd_census, "neardup": cmd_neardup, "manifest": cmd_manifest,
         "campaigns": cmd_campaigns}[a.cmd](a)


if __name__ == "__main__":
    main()
