"""L2 source artifacts on D-small: per-atom probes (hashed bag-of-tokens + logistic regression).

    python -I src/full/study/leak.py --jobs 80 [--seeds 5] [--limit N] [--atoms S1,S1.linkage,...]

Atoms (local helper `static_atoms`, `net_atoms`; one atom = one ablation unit with a token list):
  static groups S1..S7, S3dec (xor-decoded strings), S9 (toolchain strings, a new mask candidate),
  S5mode (the S5 mode: symbols | sweep | unsupported; P1 review: a source and ISA marker);
  field level: S1.<field>, S3.<category>.
  network groups N1..N6, N7 (behaviour tags), N8 (size and direction of the first 32 kept packets);
  field level N2.raw, N2.masked, N2.scan; sandbox artifacts A.localip, A.noisedns, A.date (from the noise
  rows of the row store and the pcap header; never in the kept JSON features).
Tasks (5 CV seeds, StratifiedGroupKFold(5) grouped by nd_group over study-train + study-val):
  corpus_id   paired vs iotmal vs msrc (malware only), macro one-vs-rest AUROC, and the pairwise
              paired-vs-iotmal AUROC;
  det_all     malware (paired, iotmal, msrc) vs iotfw, AUROC;
  det_matched the same on a subset matched 1:1 per stratum ISA x linkage x stripped x size bin (seed 0);
  det_paired  paired vs iotfw (P0 sanity: S1.linkage alone ~ 0.98);
  isa_net     ISA from the network view (paired, one run per binary: the first active run), macro OvR AUROC;
              on active runs (N atoms and artifacts) and on all runs (artifacts only).
Leakage score of a static atom = max(corpus_id AUROC - 0.5, det_all - det_matched), written to
WORK/data/study/leak_scores.csv and to the run dir. sh4 rows are kept; the S5 atoms of sh4 are empty
("not available"), and the S5 rows give the AUROC also without sh4 (det_*_nosh4).
AUROC = mean of the per-fold AUROC (see `auroc`), then mean and sd over the 5 seeds.
Outputs: oof.npz (out-of-fold scores and fold ids per task, atom, seed), ids_<task>.csv, results.csv, metrics.json,
artifacts.json, leak_scores.csv.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import ipaddress
import json
import math
import os
import re
import struct
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per probe worker (many workers)
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402
from full.study import leakutil as U  # noqa: E402

NF = 2 ** 18
THRESH = 0.15
S1F = ["machine", "endian", "class", "type", "osabi", "flags", "entry", "interp", "linkage", "stripped", "has_shdr",
       "size", "n_phdr", "n_shdr"]
S3C = ["ip", "domain", "url", "user_agent", "shell", "path", "credential", "other"]
TOOL_RE = re.compile(r"(GCC:|GNU |gcc|uClibc|uclibc|glibc|GLIBC_|musl|clang|LLVM|buildroot|crosstool|toolchain|"
                     r"Linaro|OpenWrt|openwrt|/home/|/usr/src|/opt/|\.c$|\.cpp$|\.h$|\.S$|_build|ld-linux|ld-uClibc|"
                     r"ld-musl|libc\.so)")
WORD = re.compile(r"[A-Za-z0-9_\-\./:%]{2,40}")


def words(s, pre):
    return [f"{pre}:{w.lower()}" for w in WORD.findall(s)[:20]]


def fbin(x, step=0.5):
    try:
        return str(round(float(x) / step) * step)
    except (TypeError, ValueError):
        return "na"


# ---------------------------------------------------------------- static atoms
def static_atoms(js: dict) -> dict:
    A = defaultdict(list)
    s1 = js.get("S1") or {}
    for f in S1F:
        v = s1.get(f)
        if f == "size":
            v = U.sizebin(v)
        elif f == "entry":
            try:
                v = hex(int(str(v), 16) >> 12)
            except ValueError:
                v = str(v)
        elif f in ("n_phdr", "n_shdr"):
            v = U.numbin(v)
        t = f"{f}={v}"
        A[f"S1.{f}"].append(t)
        A["S1"].append(t)
    s2 = js.get("S2") or {}
    for s in s2.get("sections") or []:
        A["S2"] += [f"sec:{s.get('name')}", f"sec:{s.get('name')}:{U.numbin(s.get('size'))}",
                    f"sec:{s.get('name')}:H{fbin(s.get('entropy'))}"]
    for s in s2.get("segments") or []:
        A["S2"] += [f"seg:{s.get('type')}:{s.get('flags')}", f"seg:{s.get('type')}:{U.numbin(s.get('filesz'))}",
                    f"seg:{s.get('type')}:H{fbin(s.get('entropy'))}"]
    s3 = js.get("S3") or {}
    for c in S3C:
        for x in (s3.get("cats") or {}).get(c) or []:
            t = words(x, c)
            A[f"S3.{c}"] += t
            A["S3"] += t
            if TOOL_RE.search(x):
                A["S9"] += words(x, "tool")
    A["S3"].append(f"n_strings={U.numbin(s3.get('n_strings'))}")
    for c, v in ((s3.get("decoded") or {}).get("cats") or {}).items():
        for x in v:
            A["S3dec"] += words(x, c)
    for c, n in ((s3.get("decoded") or {}).get("counts") or {}).items():
        A["S3dec"].append(f"n_{c}={U.numbin(n)}")
    s4 = js.get("S4") or {}
    A["S4"] += [f"fn:{x}" for x in (s4.get("functions") or [])[:400]]
    A["S4"] += [f"obj:{x}" for x in (s4.get("objects") or [])[:200]]
    A["S4"] += [f"needed:{x}" for x in s4.get("needed") or []]
    A["S4"] += [f"n_fn={U.numbin(s4.get('n_functions'))}", f"n_obj={U.numbin(s4.get('n_objects'))}"]
    for x in (s4.get("functions") or []) + (s4.get("objects") or []) + (s4.get("needed") or []):
        if TOOL_RE.search(x) or x.startswith(("__uClibc", "__libc", "__glibc", "_dl_")):
            A["S9"].append(f"sym:{x}")
    s5 = js.get("S5") or {}
    mode = s5.get("mode", "")
    A["S5mode"].append(f"mode={mode}")
    if mode != "unsupported":
        for op, n in (s5.get("histogram") or {}).items():
            A["S5"] += [f"op:{op}", f"op:{op}:{U.numbin(n)}"]
        for f in s5.get("functions") or []:
            ins = f.get("insns") or []
            A["S5"] += [f"i:{x}" for x in ins[:160]]
            mn = [x.split(" ")[0] for x in ins[:160]]
            A["S5"] += [f"g:{a}_{b}_{c}" for a, b, c in zip(mn, mn[1:], mn[2:])]
    s6 = js.get("S6") or {}
    for k, v in s6.items():
        if isinstance(v, list):
            A["S6"] += [f"{k}{i}={fbin(x)}" for i, x in enumerate(v)]
        else:
            A["S6"].append(f"{k}={fbin(v, 0.25 if 'entropy' in k else 0.05)}")
    for k, v in (js.get("S7") or {}).items():
        A["S7"].append(f"{k}={fbin(v) if isinstance(v, float) else v}")
    for sec in (s2.get("sections") or []):
        if sec.get("name") in (".comment", ".note.ABI-tag", ".gnu.version", ".gnu.hash", ".note.gnu.build-id"):
            A["S9"].append(f"sec:{sec.get('name')}")
    return dict(A)


STATIC_ATOMS = (["S1", "S2", "S3", "S3dec", "S4", "S5", "S5mode", "S6", "S7", "S9"] + [f"S1.{f}" for f in S1F]
                + [f"S3.{c}" for c in S3C])


# ---------------------------------------------------------------- network atoms
def _priv(ip):
    try:
        return ipaddress.ip_address(ip).is_private
    except ValueError:
        return False


def net_atoms(js: dict, beh: dict | None, rows_path: Path | None) -> dict:
    A = defaultdict(list)
    if js:
        n1 = js.get("N1") or {}
        for q in n1.get("queries") or []:
            name = q[0] if isinstance(q, list) else str(q)
            A["N1"] += [f"q:{name.lower()}", f"tld:{name.lower().rsplit('.', 1)[-1]}"]
            if isinstance(q, list) and len(q) > 1:
                A["N1"].append(f"qn:{U.numbin(q[1])}")
        A["N1"].append(f"n_names={U.numbin(n1.get('n_names'))}")
        n2 = js.get("N2") or {}
        for e in n2.get("raw") or []:
            t = [f"ip:{e.get('ip')}", f"ep:{e.get('ip')}:{e.get('port')}/{e.get('proto')}", f"type:{e.get('type')}",
                 f"est:{e.get('est')}"]
            A["N2.raw"] += t
            A["N2"] += t
        for e in n2.get("masked") or []:
            t = [f"net:{e.get('net')}", f"mep:{e.get('net')}:{e.get('port')}/{e.get('proto')}"]
            A["N2.masked"] += t
            A["N2"] += t
        for e in n2.get("scan") or []:
            t = [f"scan:{e.get('proto')}/{e.get('port')}", f"scan:{e.get('proto')}/{e.get('port')}:{U.numbin(e.get('n_ips'))}"]
            A["N2.scan"] += t
            A["N2"] += t
        A["N2"] += [f"n_ep={U.numbin(n2.get('n_endpoints'))}", f"n_in={U.numbin(n2.get('n_inbound_flows'))}"]
        n3 = js.get("N3") or {}
        for k in ("protocols", "ports"):
            for p_, v in (n3.get(k) or {}).items():
                A["N3"] += [f"{k}:{p_}", f"{k}:{p_}:{fbin(v, 0.1)}"]
        for k, v in (js.get("N4") or {}).items():
            if isinstance(v, list):
                A["N4"] += [f"{k}{i}={U.numbin(x)}" for i, x in enumerate(v)]
            else:
                A["N4"].append(f"{k}={U.numbin(v)}")
        for k, v in (js.get("N5") or {}).items():
            for x in v or []:
                A["N5"] += words(x if isinstance(x, str) else json.dumps(x), k)
        for k, v in (js.get("N6") or {}).items():
            if isinstance(v, list):
                A["N6"] += [f"{k}{i}={U.numbin(x)}" for i, x in enumerate(v)]
            else:
                A["N6"].append(f"{k}={U.numbin(v)}")
    if beh:
        for k in ("scan", "telnet_bf", "c2_attempt", "c2", "ddos", "dns_only", "idle"):
            A["N7"].append(f"{k}={beh.get(k)}")
        A["N7"] += [f"port:{p}" for p in (beh.get("scan_ports") or "").split(";") if p]
    if rows_path is not None and rows_path.exists():
        seq, loc, ndns = [], Counter(), set()
        with gzip.open(rows_path, "rt", errors="replace") as fh:
            hdr = None
            for line in fh:
                if line.startswith("#"):
                    hdr = line[1:].rstrip("\n").split("\t")[1:]  # "#rows-v1 _noise frame.time_relative ..."
                    continue
                f = line.rstrip("\n").split("\t")
                r = dict(zip(hdr, f))
                src, dst = r.get("ip.src", ""), r.get("ip.dst", "")
                if src and _priv(src):
                    loc[src] += 1
                if r.get("_noise") == "1":
                    q = r.get("dns.qry.name", "")
                    if q:
                        ndns.add(q.lower())
                    continue
                if len(seq) < 32:
                    d = "o" if src and _priv(src) else "i"
                    seq.append(f"{d}{int(r.get('frame.len') or 0) // 16 * 16}")
        A["N8"] = [f"p{i}:{x}" for i, x in enumerate(seq)] + [f"b:{a}_{b}" for a, b in zip(seq, seq[1:])]
        A["A.localip"] = [f"lip:{ip}" for ip, _ in loc.most_common(3)]
        A["A.noisedns"] = [f"nd:{q}" for q in sorted(ndns)]
    return dict(A)


NET_ATOMS = ["N1", "N2", "N2.raw", "N2.masked", "N2.scan", "N3", "N4", "N5", "N6", "N7", "N8"]
ART_ATOMS = ["A.localip", "A.noisedns", "A.date"]


def pcap_date(zf: zipfile.ZipFile, member: str) -> str:
    """Capture date (YYYY-MM) from the first record header of the pcap (offline read of 40 bytes)."""
    try:
        with zf.open(member) as fh:
            b = fh.read(40)
        magic = b[:4]
        end = "<" if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
        ts = struct.unpack(end + "I", b[24:28])[0]
        import time as _t
        return _t.strftime("%Y-%m", _t.gmtime(ts))
    except Exception:  # noqa: BLE001
        return "na"


# ---------------------------------------------------------------- loading
def _load_static(args):
    key, sha = args
    js = U.load_static(sha)
    return key, (static_atoms(js) if js else {})


def _load_net(args):
    key, stem, beh = args
    return key, net_atoms(U.load_net(stem), beh, U.NROWS / f"{stem}.tsv.gz")


# ---------------------------------------------------------------- probes
_M: dict = {}


def _init(mats):
    _M.update(mats)


def hashed(token_lists):
    from sklearn.feature_extraction import FeatureHasher
    h = FeatureHasher(n_features=NF, input_type="string", alternate_sign=False)
    X = h.transform([t if t else ["__empty__"] for t in token_lists]).tocsr()
    X.data = np.ones_like(X.data)
    X = X[:, np.unique(X.indices)]  # keep only the used hash columns (fast LR)
    from sklearn.preprocessing import normalize
    return normalize(X).tocsr()


def _probe(job):
    """One (task, atom, seed): out-of-fold scores. Binary: P(class 1); multiclass: probability matrix."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    task, atom, seed = job
    X = _M[(task, atom)]
    y, g = _M[(task, "y")], _M[(task, "g")]
    k = len(set(y))
    oof = np.zeros((len(y), k), np.float32)
    fold = np.zeros(len(y), np.int8)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for f, (tr, te) in enumerate(cv.split(X, y, g)):
        fold[te] = f
        if len(set(y[tr])) < k:
            oof[te] = 1.0 / k
            continue
        m = LogisticRegression(C=1.0, solver="liblinear", max_iter=1000)
        if k > 2:
            from sklearn.multiclass import OneVsRestClassifier
            m = OneVsRestClassifier(m)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])
    return job, (oof, fold)


def auroc(y, p, k, fold=None):
    """AUROC per CV fold, then the mean over folds (pooled out-of-fold scores mix the fold intercepts: with
    big near-dup groups the class priors of train and test folds move in opposite directions, and a pooled
    AUROC of a no-signal atom falls below 0.5). Multiclass: macro one-vs-rest over the classes with
    positives and negatives in the fold."""
    from sklearn.metrics import roc_auc_score
    fold = np.zeros(len(y), int) if fold is None else fold
    out = []
    for f in np.unique(fold):
        m = fold == f
        yy, pp = y[m], p[m]
        cols = [1] if k == 2 else range(k)
        v = [roc_auc_score(yy == c, pp[:, c]) for c in cols if 0 < (yy == c).sum() < len(yy)]
        if v:
            out.append(float(np.mean(v)))
    return float(np.mean(out)) if out else float("nan")


def matched(rows, seed=0):
    rng = np.random.default_rng(seed)
    st = defaultdict(lambda: ([], []))
    for i, r in enumerate(rows):
        st[(r["isa"], r["linkage"], r["stripped"], U.sizebin(r["size"]))][r["corpus"] == "iotfw"].append(i)
    keep = []
    for (m, b) in st.values():
        n = min(len(m), len(b))
        if n:
            keep += list(rng.choice(m, n, replace=False)) + list(rng.choice(b, n, replace=False))
    return sorted(int(i) for i in keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=80)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="first N D-small rows per corpus (smoke test)")
    ap.add_argument("--atoms", default="", help="comma list (default: all)")
    a = ap.parse_args()
    run = U.Run("leak", vars(a))
    man = {(r["corpus"], r["id"]): r for r in U.manifest()}
    ds = json.load(open(U.STUDY / "dsmall.json"))
    drows = []
    per = Counter()
    for r in ds["rows"]:
        if a.limit and per[r["corpus"]] >= a.limit:
            continue
        per[r["corpus"]] += 1
        m = man[(r["corpus"], r["id"])]
        drows.append({**m, "part": r["part"], "nd_group": r.get("nd_group") or m["nd_group"]})
    run.log(f"D-small rows {dict(per)}")
    run.write_csv("ids_dsmall.csv", drows, ["corpus", "id", "sha256", "part", "nd_group", "isa", "linkage", "stripped",
                                            "size", "family5", "activity"])
    sidx = {(r["corpus"], r["id"]): r["sha256"] for r in csv.DictReader(open(P.BUILD / "static_index.csv"))}
    with ProcessPoolExecutor(a.jobs) as ex:
        SA = dict(ex.map(_load_static, [((r["corpus"], r["id"]), sidx.get((r["corpus"], r["id"]), r["sha256"]))
                                        for r in drows], chunksize=16))
    run.log("static atoms loaded")

    # network: paired D-small, one run per binary (first active run, else the first run)
    runs = {(r["md5"], r["run_id"]): r for r in csv.DictReader(open(P.BUILD / "runs.csv"))}
    beh = {r["stem"]: r for r in csv.DictReader(open(P.BUILD / "behaviour.csv"))}
    nrows = []
    for r in drows:
        if r["corpus"] != "paired":
            continue
        rids = [x for x in r["runs"].split(";") if x]
        act = [x for x in rids if runs.get((r["id"], x), {}).get("active") == "1"]
        rid = (act or rids or [""])[0]
        if rid:
            nrows.append({**r, "run_id": rid, "stem": f"{r['id']}_{rid}", "active_run": int(bool(act))})
    with ProcessPoolExecutor(a.jobs) as ex:
        NA = dict(ex.map(_load_net, [(n["stem"], n["stem"], beh.get(n["stem"])) for n in nrows], chunksize=4))
    zp = zipfile.ZipFile(P.raw("iot_malware_pcap_dataset.zip"))
    for n in nrows:
        d = pcap_date(zp, P.PFX["pcap"] + n["stem"] + ".pcap")
        n["date"] = d
        NA[n["stem"]]["A.date"] = [f"month:{d}", f"year:{d[:4]}"]
    run.log(f"network atoms loaded: {len(nrows)} runs, active {sum(n['active_run'] for n in nrows)}")
    run.write_csv("ids_network.csv", nrows, ["id", "run_id", "stem", "isa", "part", "nd_group", "active_run", "date"])

    # artifact report: do the artifact values leak into the kept network JSON?
    lip_in_json = dns_in_json = n_lip = 0
    for n in nrows:
        js = U.load_net(n["stem"]) or {}
        txt = json.dumps({k: v for k, v in js.items() if k.startswith("N")})
        lips = [t[4:] for t in NA[n["stem"]].get("A.localip", [])]
        nd = [t[3:] for t in NA[n["stem"]].get("A.noisedns", [])]
        n_lip += bool(lips)
        lip_in_json += any(ip in txt for ip in lips)
        dns_in_json += any(q in txt for q in nd)
    art = {"runs": len(nrows), "runs_with_local_ip": n_lip, "local_ip_in_kept_json": lip_in_json,
           "noise_dns_in_kept_json": dns_in_json,
           "local_ips": dict(Counter(t for n in nrows for t in NA[n["stem"]].get("A.localip", [])[:1]).most_common(15)),
           "noise_dns_top": dict(Counter(t for n in nrows for t in NA[n["stem"]].get("A.noisedns", [])).most_common(25)),
           "dates": dict(sorted(Counter(n["date"] for n in nrows).items())),
           "isa_x_localip": {f"{k[0]}|{k[1]}": v for k, v in Counter(
               (n["isa"], (NA[n["stem"]].get("A.localip") or ["none"])[0]) for n in nrows).most_common(30)}}
    run.write_json("artifacts.json", art)

    # tasks
    want = set(a.atoms.split(",")) if a.atoms else None
    sat = [x for x in STATIC_ATOMS if not want or x in want]
    nat = [x for x in NET_ATOMS + ART_ATOMS if not want or x in want]
    mats, tasks = {}, {}

    def add(task, idx, rows, y, atoms, getter):
        y = np.asarray(y)
        g = np.asarray([rows[i]["nd_group"] or f"{rows[i]['corpus']}:{rows[i]['id']}" for i in idx])
        mats[(task, "y")], mats[(task, "g")] = y, g
        for at in atoms:
            mats[(task, at)] = hashed([getter(rows[i]).get(at, []) for i in idx])
        tasks[task] = {"idx": idx, "rows": rows, "atoms": atoms}

    def sget(r):
        return SA.get((r["corpus"], r["id"]), {})

    cls = {"paired": 0, "iotmal": 1, "msrc": 2}
    idx = [i for i, r in enumerate(drows) if r["corpus"] in cls]
    add("corpus_id", idx, drows, [cls[drows[i]["corpus"]] for i in idx], sat, sget)
    det = [i for i, r in enumerate(drows) if r["corpus"] in cls or r["corpus"] == "iotfw"]
    add("det_all", det, drows, [int(drows[i]["corpus"] != "iotfw") for i in det], sat, sget)
    sub = [drows[i] for i in det]
    mi = [det[j] for j in matched(sub)]
    add("det_matched", mi, drows, [int(drows[i]["corpus"] != "iotfw") for i in mi], sat, sget)
    dp = [i for i, r in enumerate(drows) if r["corpus"] in ("paired", "iotfw")]
    add("det_paired", dp, drows, [int(drows[i]["corpus"] == "paired") for i in dp], sat, sget)
    ns = [i for i in det if drows[i]["isa"] != "sh4"]
    add("det_all_nosh4", ns, drows, [int(drows[i]["corpus"] != "iotfw") for i in ns],
        [x for x in sat if x.startswith("S5")], sget)
    ns = [i for i in mi if drows[i]["isa"] != "sh4"]
    add("det_matched_nosh4", ns, drows, [int(drows[i]["corpus"] != "iotfw") for i in ns],
        [x for x in sat if x.startswith("S5")], sget)
    isas = sorted({n["isa"] for n in nrows})
    act = [i for i, n in enumerate(nrows) if n["active_run"]]
    add("isa_net_active", act, nrows, [isas.index(nrows[i]["isa"]) for i in act], nat, lambda n: NA.get(n["stem"], {}))
    alln = list(range(len(nrows)))
    add("isa_net_all", alln, nrows, [isas.index(nrows[i]["isa"]) for i in alln], [x for x in nat if x.startswith("A.")],
        lambda n: NA.get(n["stem"], {}))
    for t, v in tasks.items():
        rws = v["rows"]
        run.write_csv(f"ids_{t}.csv", ({"corpus": rws[i].get("corpus"), "id": rws[i].get("id"),
                                        "stem": rws[i].get("stem", ""), "y": int(mats[(t, 'y')][k])}
                                       for k, i in enumerate(v["idx"])), ["corpus", "id", "stem", "y"])
    jobs = [(t, at, s) for t, v in tasks.items() for at in v["atoms"] for s in range(a.seeds)]
    run.log(f"probes: {len(jobs)} fits x 5 folds; tasks { {t: len(v['idx']) for t, v in tasks.items()} }")
    oof = {}
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(mats,)) as ex:
        for k, (job, o) in enumerate(ex.map(_probe, jobs)):
            oof[job] = o
            if k % 100 == 0:
                run.log(f"probe {k}/{len(jobs)}")
    np.savez_compressed(run.dir / "oof.npz", **{f"{t}|{at}|{s}": o for (t, at, s), (o, _) in oof.items()},
                        **{f"fold|{t}|{at}|{s}": f for (t, at, s), (_, f) in oof.items()})

    res = []
    for t, v in tasks.items():
        y = mats[(t, "y")]
        k = len(set(y))
        for at in v["atoms"]:
            vals = [auroc(y, oof[(t, at, s)][0], k, oof[(t, at, s)][1])
                    for s in range(a.seeds)]
            row = {"task": t, "atom": at, "n": len(y), "auroc_mean": round(float(np.nanmean(vals)), 4),
                   "auroc_sd": round(float(np.nanstd(vals)), 4), "auroc_seeds": ";".join(f"{x:.4f}" for x in vals),
                   "nonempty": round(float(np.mean(np.asarray(mats[(t, at)].getnnz(axis=1)) > 0)), 4)}
            if t == "corpus_id":
                pm = (y == 0) | (y == 1)
                pv = []
                for s in range(a.seeds):
                    o, fo = oof[(t, at, s)][0][pm], oof[(t, at, s)][1][pm]
                    sc = o[:, 1] / np.maximum(o[:, 0] + o[:, 1], 1e-9)
                    pv.append(auroc(y[pm], np.stack([1 - sc, sc], 1), 2, fo))
                row["paired_vs_iotmal"] = round(float(np.nanmean(pv)), 4)
            res.append(row)
    run.write_csv("results.csv", res, ["task", "atom", "n", "auroc_mean", "auroc_sd", "auroc_seeds", "nonempty",
                                       "paired_vs_iotmal"])
    R = {(r["task"], r["atom"]): r["auroc_mean"] for r in res}
    scores = []
    for at in sat + nat:
        cid, da, dm = R.get(("corpus_id", at)), R.get(("det_all", at)), R.get(("det_matched", at))
        gap = round(da - dm, 4) if da is not None and dm is not None else None
        parts = [x for x in (None if cid is None else round(cid - 0.5, 4), gap) if x is not None]
        sc = max(parts) if parts else None
        scores.append({"atom": at, "view": "static" if at.startswith("S") else "network",
                       "corpus_id_auroc": cid, "det_all": da, "det_matched": dm, "det_gap": gap,
                       "det_paired": R.get(("det_paired", at)), "isa_net_active": R.get(("isa_net_active", at)),
                       "isa_net_all": R.get(("isa_net_all", at)), "leak_score": sc,
                       "leak": "" if sc is None else int(sc >= THRESH)})
    cols = ["atom", "view", "corpus_id_auroc", "det_all", "det_matched", "det_gap", "det_paired", "isa_net_active",
            "isa_net_all", "leak_score", "leak"]
    run.write_csv("leak_scores.csv", scores, cols)
    if not a.limit and not a.atoms:
        U.STUDY.mkdir(parents=True, exist_ok=True)
        with open(U.STUDY / "leak_scores.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, cols + ["run"], extrasaction="ignore")
            w.writeheader()
            for s in scores:
                w.writerow({**s, "run": run.dir.name})
    sanity = R.get(("det_paired", "S1.linkage"))
    run.write_json("metrics.json", {"tasks": {t: {"n": len(v["idx"]), "classes": dict(Counter(mats[(t, 'y')].tolist()))}
                                              for t, v in tasks.items()},
                                    "sanity_linkage_det_paired": sanity, "threshold": THRESH,
                                    "matched_strata_n": len(mi), "isas_net": isas, "scores": scores})
    run.log(f"sanity S1.linkage det_paired AUROC {sanity}")
    run.log("done")


if __name__ == "__main__":
    main()
