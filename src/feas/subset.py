"""Stage 0: feasibility subset (paired 2 000, static-only set C 2 000, benign 2 000) and 70/15/15 split.

    python -I src/feas/subset.py build      # -> data/subset/{manifest.csv, split.json, subset_report.json}
    python -I src/feas/subset.py tar --corpus paired --kind bin | ssh <gpu-server> 'tar -x -C <data>/'

Rules (seed 0):
- Paired (pcap set): arch groups arm, mips (big + little endian), x86, powerpc, x86_64; quota proportional to
  the pcap set with a minimum of 200 per group. Per group 75 % traffic-active and 25 % noise-only.
  Activity comes from noise.py (`pcap_activity.csv`): a binary is *active* when one of its runs has
  >= ACTIVE_MIN (10) non-noise packets, *noise-only* when every run has 0 non-noise packets and at
  least one run has packets. Binaries with 1-9 non-noise packets (0.6 % of pcaps) and binaries whose
  pcaps are all empty are left out. All non-empty runs of a selected binary are kept.
- Static-only (set C, docs/seed.md §3): family not NULL / '-' / SINGLETON, an ELF of the paired ISAs,
  sha256 not in the pcap set. All families other than mirai and gafgyt; gafgyt capped at GAFGYT_CAP
  (arch-balanced); mirai fills the rest (arch-balanced). UPX (magic, or a scrubbed magic per iotmal
  census) is flagged, not removed.
- Benign: per ISA the same count as the paired set. x86_64 from iotfw only; other ISAs one third
  each from bg14k, iotben, iotfw (iotfw: executables first). Round-robin over packages / projects /
  firmware groups, so one package does not fill a quota.
- Split by hash: within each stratum the hashes are shuffled and labelled with a repeating shuffled
  block of 20 labels (14 train, 3 val, 3 test). Strata: paired (arch group, activity); static
  (family, arch group); benign (source, ISA).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sqlite3
import sys
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RD = Path(os.environ.get("RD", REPO / "data/raw"))  # dir of the input dataset zips
ZIP = {"paired": RD / "iot_malware_pcap_dataset.zip", "static": RD / "iot_malware.zip",
       "bg14k": RD / "iot-dataset/samples/bg14k.zip", "iotben": RD / "iot-dataset/releases/iotben.zip",
       "iotfw": RD / "iot-dataset/releases/iotfw.zip"}
PFX = {"paired": "iot_malware_pcap_dataset/files/", "static": "iot_malware/cfiles/", "bg14k": "bg14k/files/",
       "iotben": "iotben/files/", "iotfw": "iotfw/files/"}
PCAP_PFX = "iot_malware_pcap_dataset/pcaps/"
META = {"pcap": REPO / "data/meta/iot_malware_pcap_meta.sqlite",
        "c": RD / "iot-dataset/releases/iot_malware/datasetc_meta.db",
        "iotmal": RD / "iot-dataset/releases/iotmal.meta.db",
        "bg14k": RD / "iot-dataset/samples/bg14k.meta.db", "iotben": RD / "iot-dataset/releases/iotben.meta.db",
        "iotfw": RD / "iot-dataset/releases/iotfw.meta.db"}
OUT = REPO / "data/subset"
SEED = 0
N_PER = 2000
MIN_ARCH = 200
ACTIVE_FRAC = 0.75
ACTIVE_MIN = 10
GAFGYT_CAP = 600
ISA_OK = ["arm", "mips", "mipsel", "x86", "ppc", "x86_64"]
GROUP = {"arm": "arm", "mips": "mips", "mipsel": "mips", "x86": "x86", "ppc": "ppc", "x86_64": "x86_64"}
COLS = ["hash", "corpus", "sha256", "md5", "isa", "arch_group", "label", "family", "family_norm", "source",
        "group", "upx", "activity", "runs", "runs_kept", "n_runs_empty", "size", "split"]


def ro(p):
    assert Path(p).exists(), p  # sqlite would create a missing file
    return sqlite3.connect(f"file:{p}?mode=ro", uri=True)


def quotas(avail: dict, total: int, minimum: int = 0) -> dict:
    """Proportional quotas with a floor, capped by availability (largest remainder)."""
    keys = list(avail)
    q = {k: 0 for k in keys}
    fixed = {}
    while True:
        free = [k for k in keys if k not in fixed]
        rest = total - sum(fixed.values())
        tot = sum(avail[k] for k in free) or 1
        raw = {k: rest * avail[k] / tot for k in free}
        low = [k for k in free if raw[k] < minimum and k not in fixed]
        if not low:
            break
        for k in low:
            fixed[k] = min(minimum, avail[k])
    base = {k: int(raw[k]) for k in free}
    left = rest - sum(base.values())
    for k in sorted(free, key=lambda k: -(raw[k] - base[k]))[:left]:
        base[k] += 1
    q.update(fixed)
    q.update(base)
    return q


def balanced(avail: dict, total: int) -> dict:
    """Equal shares capped by availability; leftover goes to groups that still have items."""
    q = {k: 0 for k in avail}
    left = total
    while left > 0:
        open_ = [k for k in avail if q[k] < avail[k]]
        if not open_:
            break
        share = max(1, left // len(open_))
        for k in open_:
            add = min(share, avail[k] - q[k], left)
            q[k] += add
            left -= add
            if left == 0:
                break
    return q


def round_robin(items: list[dict], n: int, rng: random.Random) -> list[dict]:
    by = defaultdict(list)
    for it in items:
        by[it["group"]].append(it)
    gs = list(by)
    rng.shuffle(gs)
    for g in gs:
        rng.shuffle(by[g])
    out = []
    while len(out) < n and any(by[g] for g in gs):
        for g in gs:
            if by[g] and len(out) < n:
                out.append(by[g].pop())
    return out


# ---------- corpora ----------
def paired(rng):
    act = defaultdict(list)
    for r in csv.DictReader(open(OUT / "pcap_activity.csv")):
        act[r["md5"]].append((r["filename"][:-5].split("_", 1)[1], int(r["packets"]), int(r["kept"])))
    db = ro(META["pcap"])
    pool = defaultdict(lambda: defaultdict(list))
    for md5, sha, arch, endian, size, fam in db.execute("SELECT md5, sha256, arch, endian, size, family FROM meta"):
        runs = sorted(act.get(md5, []))
        good = [x for x in runs if x[1] > 0]
        mk = max((k for _, _, k in runs), default=0)
        cls = "active" if mk >= ACTIVE_MIN else "noise" if (mk == 0 and good) else None
        if cls is None:
            continue
        isa = {"powerpc": "ppc", "mips": "mips" if endian == "big" else "mipsel"}.get(arch, arch)
        pool[GROUP[isa]][cls].append({
            "hash": md5, "corpus": "paired", "sha256": sha, "md5": md5, "isa": isa, "arch_group": GROUP[isa],
            "label": "malware", "family": fam or "", "family_norm": "", "source": "pcapset", "group": "",
            "activity": cls, "runs": ";".join(r for r, _, _ in good), "runs_kept": ";".join(str(k) for _, _, k in good),
            "n_runs_empty": len(runs) - len(good), "size": size})
    full = dict(db.execute("SELECT CASE arch WHEN 'powerpc' THEN 'ppc' ELSE arch END, COUNT(*) FROM meta GROUP BY 1"))
    q = quotas(full, N_PER, MIN_ARCH)
    sel = []
    for g, n in q.items():
        na = round(n * ACTIVE_FRAC)
        for cls, k in (("active", na), ("noise", n - na)):
            items = sorted(pool[g][cls], key=lambda x: x["hash"])
            assert len(items) >= k, (g, cls, len(items), k)
            sel += rng.sample(items, k)
    return sel, q


def static_c(rng, exclude_sha: set):
    db = ro(META["iotmal"])
    db.execute(f"ATTACH 'file:{META['c']}?mode=ro' AS c")
    rows = db.execute("""
        WITH u AS (SELECT sha256, isa, upx, 'kept' AS reason, cluster, size FROM samples WHERE in_c = 1
                   UNION ALL SELECT sha256, isa, upx, reason, '', size FROM dropped WHERE in_c = 1)
        SELECT u.sha256, u.isa, u.upx, u.reason, u.cluster, u.size, s.family FROM u JOIN c.samples s USING (sha256)
        WHERE s.family IS NOT NULL AND s.family NOT IN ('', '-') AND s.family NOT LIKE 'SINGLETON:%'
          AND u.reason NOT IN ('size0', 'error', 'not_elf', 'e_type')""").fetchall()
    pool = []
    for sha, isa, upx, reason, cl, size, fam in rows:
        if isa not in ISA_OK or sha in exclude_sha:
            continue
        pool.append({"hash": sha, "corpus": "static", "sha256": sha, "md5": "", "isa": isa, "arch_group": GROUP[isa],
                     "label": "malware", "family": fam, "family_norm": "gafgyt" if fam == "bash" else fam,
                     "source": "setC", "group": cl, "activity": "", "runs": "", "runs_kept": "", "n_runs_empty": 0,
                     "size": size, "upx_meta": int(upx > 0 or reason == "packed_scrubbed")})
    pool.sort(key=lambda x: x["hash"])
    small = [p for p in pool if p["family_norm"] not in ("mirai", "gafgyt")]
    sel = list(small)
    for fam, cap in (("gafgyt", GAFGYT_CAP), ("mirai", N_PER - len(small) - GAFGYT_CAP)):
        by = defaultdict(list)
        for p in pool:
            if p["family_norm"] == fam:
                by[p["arch_group"]].append(p)
        q = balanced({k: len(v) for k, v in sorted(by.items())}, cap)
        for g, n in q.items():
            sel += rng.sample(by[g], n)
    return sel, Counter(p["family_norm"] for p in pool)


def benign(rng, isa_counts: dict, exclude_sha: set):
    pools = defaultdict(lambda: defaultdict(list))
    for sha, isa, pkg, size in ro(META["bg14k"]).execute("SELECT sha256, isa, package, size FROM samples"):
        pools["bg14k"][isa].append({"hash": sha, "group": pkg, "size": size, "pref": 0})
    for sha, isa, grp, size in ro(META["iotben"]).execute("SELECT sha256, isa, project_group, size FROM samples"):
        pools["iotben"][isa].append({"hash": sha, "group": grp, "size": size, "pref": 0})
    for sha, isa, grp, size, kind in ro(META["iotfw"]).execute(
            'SELECT sha256, isa, "group", size, kind FROM samples WHERE elf = 1 OR elf IS NULL'):
        pools["iotfw"][isa].append({"hash": sha, "group": grp, "size": size, "pref": 0 if kind == "exec" else 1})
    sel = []
    taken = set(exclude_sha)
    for isa, n in sorted(isa_counts.items()):
        srcs = ["iotfw"] if isa == "x86_64" else ["bg14k", "iotben", "iotfw"]
        q = {s: n // len(srcs) for s in srcs}
        for s in srcs[: n - sum(q.values())]:
            q[s] += 1
        for s in srcs:
            items = sorted((x for x in pools[s][isa] if x["hash"] not in taken), key=lambda x: x["hash"])
            # executables first (iotfw); shared objects only if the executables run out
            ex = [x for x in items if x["pref"] == 0]
            got = round_robin(ex, q[s], rng)
            if len(got) < q[s]:
                got += round_robin([x for x in items if x["pref"] == 1], q[s] - len(got), rng)
            assert len(got) == q[s], (isa, s, len(got), q[s])
            for x in got:
                taken.add(x["hash"])
                sel.append({"hash": x["hash"], "corpus": "benign", "sha256": x["hash"], "md5": "", "isa": isa,
                            "arch_group": GROUP[isa], "label": "benign", "family": "benign", "family_norm": "benign",
                            "source": s, "group": x["group"], "activity": "", "runs": "", "runs_kept": "",
                            "n_runs_empty": 0, "size": x["size"]})
    return sel


# ---------- split ----------
def split(rows: list[dict], key, rng: random.Random):
    strata = defaultdict(list)
    for r in rows:
        strata[key(r)].append(r)
    block = ["train"] * 14 + ["val"] * 3 + ["test"] * 3
    labels = []
    for k in sorted(strata):
        items = sorted(strata[k], key=lambda r: r["hash"])
        rng.shuffle(items)
        for i, r in enumerate(items):
            if i % 20 == 0:
                cur = block[:]
                rng.shuffle(cur)
                labels = cur
            r["split"] = labels[i % 20]


# ---------- member bytes ----------
class Members:
    def __init__(self):
        self.z = {}

    def read(self, src: str, name: str) -> bytes:
        if src not in self.z:
            self.z[src] = zipfile.ZipFile(ZIP[src])
        return self.z[src].read(name)


def member_of(r) -> tuple[str, str]:
    src = r["corpus"] if r["corpus"] in ("paired", "static") else r["source"]
    return src, PFX[src] + r["hash"]


def cmd_build(a):
    rng = random.Random(SEED)
    t0 = time.time()
    pair, q = paired(rng)
    pcap_sha = {s for (s,) in ro(META["pcap"]).execute("SELECT sha256 FROM meta")}
    stat, fam_pool = static_c(rng, pcap_sha)
    isa_counts = Counter(r["isa"] for r in pair)
    ben = benign(rng, isa_counts, pcap_sha | {r["sha256"] for r in stat})
    rows = pair + stat + ben
    # content check: sha256 of every member, UPX flag from the bytes
    m = Members()
    for r in rows:
        src, name = member_of(r)
        d = m.read(src, name)
        r["sha256_bytes"] = hashlib.sha256(d).hexdigest()
        if r["corpus"] != "paired":
            assert r["sha256_bytes"] == r["hash"], (src, name)
        else:
            assert r["sha256_bytes"] == r["sha256"], name
            assert hashlib.md5(d).hexdigest() == r["hash"], name
        r["upx"] = int(b"UPX!" in d or bool(r.pop("upx_meta", 0)))
    shas = Counter(r["sha256"] for r in rows)
    assert max(shas.values()) == 1, "duplicate sha256 across corpora"
    split(pair, lambda r: (r["arch_group"], r["activity"]), rng)
    split(stat, lambda r: (r["family_norm"] if r["family_norm"] in ("mirai", "gafgyt", "tsunami") else "small",
                           r["arch_group"]), rng)
    split(ben, lambda r: (r["source"], r["isa"]), rng)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, COLS + ["sha256_bytes"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    sp = {"seed": SEED, "rule": "by binary hash; all runs of a binary in its split", "active_min": ACTIVE_MIN}
    for s in ("train", "val", "test"):
        sp[s] = {c: sorted(r["hash"] for r in rows if r["corpus"] == c and r["split"] == s)
                 for c in ("paired", "static", "benign")}
    json.dump(sp, open(OUT / "split.json", "w"), indent=1)
    rep = {
        "paired_quota": q,
        "paired": Counter(f"{r['arch_group']}/{r['activity']}" for r in pair),
        "paired_isa": Counter(r["isa"] for r in pair),
        "paired_runs": sum(len(r["runs"].split(";")) for r in pair),
        "paired_runs_empty_dropped": sum(int(r["n_runs_empty"]) for r in pair),
        "static_family": Counter(r["family_norm"] for r in stat), "static_isa": Counter(r["isa"] for r in stat),
        "static_pool_family": fam_pool,
        "benign": Counter(f"{r['source']}/{r['isa']}" for r in ben),
        "benign_groups": {s: len({r["group"] for r in ben if r["source"] == s}) for s in ("bg14k", "iotben", "iotfw")},
        "upx": Counter(f"{r['corpus']}/{r['upx']}" for r in rows),
        "split": Counter(f"{r['corpus']}/{r['split']}" for r in rows),
        "seconds": round(time.time() - t0, 1),
    }
    json.dump(rep, open(OUT / "subset_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def cmd_tar(a):
    """Stream subset members as a tar to stdout: bin/<corpus>/<hash> or pcap/<md5>_<run>.pcap."""
    rows = [r for r in csv.DictReader(open(a.manifest)) if a.corpus in ("all", r["corpus"])]
    m = Members()
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tf:
        for r in rows:
            names = []
            if a.kind == "bin":
                src, name = member_of(r)
                names.append((src, name, f"bin/{r['corpus']}/{r['hash']}"))
            elif r["runs"]:
                for run in r["runs"].split(";"):
                    names.append(("paired", f"{PCAP_PFX}{r['hash']}_{run}.pcap", f"pcap/{r['hash']}_{run}.pcap"))
            for src, name, arc in names:
                d = m.read(src, name)
                ti = tarfile.TarInfo(arc)
                ti.size = len(d)
                ti.mode = 0o444  # read-only, never executable
                ti.mtime = 0
                tf.addfile(ti, BytesIO(d))


def cmd_sums(a):
    """sha256 list of every member the tar command sends (for `sha256sum -c` on the GPU server)."""
    rows = list(csv.DictReader(open(a.manifest)))
    m = Members()
    for r in rows:
        print(f"{r['sha256_bytes']}  bin/{r['corpus']}/{r['hash']}")
        for run in filter(None, r["runs"].split(";")):
            d = m.read("paired", f"{PCAP_PFX}{r['hash']}_{run}.pcap")
            print(f"{hashlib.sha256(d).hexdigest()}  pcap/{r['hash']}_{run}.pcap")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    t = sub.add_parser("tar")
    t.add_argument("--manifest", default=str(OUT / "manifest.csv"))
    t.add_argument("--corpus", default="all")
    t.add_argument("--kind", choices=["bin", "pcap"], default="bin")
    s = sub.add_parser("sums")
    s.add_argument("--manifest", default=str(OUT / "manifest.csv"))
    a = ap.parse_args()
    {"build": cmd_build, "tar": cmd_tar, "sums": cmd_sums}[a.cmd](a)


if __name__ == "__main__":
    main()
