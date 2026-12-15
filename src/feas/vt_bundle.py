#!/usr/bin/env python3
"""Bundle the VirusTotal reports and labels into iot_malware_pcap_dataset.zip.

Run inside the CPU shell (it gives zip, unzip, sha256sum):
    nix-shell nix/cpu.nix --run 'python -I src/feas/vt_bundle.py avclass'   # AVClass2 on data/vt/*.json
    ... vt_bundle.py table     # stage dir: meta sqlite + vt table, vt csv, README, vt/<md5>.json
    ... vt_bundle.py zip       # copy the old zip to <name>.new.zip and add/replace the staged members
    ... vt_bundle.py verify    # check the new zip against the old zip and data/vt
    ... vt_bundle.py install   # old zip -> <name>.v1.zip, new zip -> <name>.zip, write <name>.zip.sha256

Work dir: data/vt_bundle/ (AVClass output, stage dir, report.json, verify.json). The old zip is only read
until `install` renames it.
"""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RD = Path(os.environ.get("RD", REPO / "data/raw"))  # dir of the input dataset zips
NAME = "iot_malware_pcap_dataset"
ZIP_OLD = RD / f"{NAME}.zip"
ZIP_NEW = RD / f"{NAME}.new.zip"
ZIP_V1 = RD / f"{NAME}.v1.zip"
PFX = f"{NAME}/"
META = "iot_malware_pcap_meta.sqlite"
VT_DIR = REPO / "data/vt"
WORK = REPO / "data/vt_bundle"
STAGE = WORK / "stage"
AVCLASS_NIX = REPO / "nix/avclass.nix"
AVCLASS_VERSION = "2.8.10 (malicialab/avclass 35b0c1548f1f3307286993d5edf959e113f7ea6e)"
FETCH_PERIOD = "2026-11-25 to 2026-12-01"
N_OLD_MEMBERS = 25643

VT_COLUMNS = [
    ("md5", "TEXT PRIMARY KEY"), ("sha256", "TEXT"), ("vt_known", "INT"), ("vt_fetched_at", "TEXT"),
    ("first_submission_date", "TEXT"), ("last_submission_date", "TEXT"), ("last_analysis_date", "TEXT"),
    ("first_seen_itw_date", "TEXT"), ("times_submitted", "INT"), ("unique_sources", "INT"),
    ("malicious", "INT"), ("suspicious", "INT"), ("undetected", "INT"), ("harmless", "INT"),
    ("type_unsupported", "INT"), ("engines", "INT"), ("type_tag", "TEXT"), ("tags", "TEXT"), ("names", "TEXT"),
    ("vt_threat_label", "TEXT"), ("vt_threat_category", "TEXT"), ("vt_threat_family", "TEXT"),
    ("avclass_family", "TEXT"), ("avclass_family_votes", "INT"), ("avclass_is_pup", "INT"), ("avclass_tags", "TEXT"),
]


def log(msg):
    print(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} {msg}", flush=True)


def iso(ts):
    if ts in (None, ""):
        return None
    return dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def meta_rows(zpath=ZIP_OLD):
    """(md5, sha256) for every binary, read from the meta sqlite inside the zip."""
    with zipfile.ZipFile(zpath) as z, tempfile.TemporaryDirectory() as td:
        p = Path(td) / META
        p.write_bytes(z.read(PFX + META))
        con = sqlite3.connect(p)
        rows = con.execute("select md5, sha256 from meta order by md5").fetchall()
        con.close()
    return rows


# ---------------------------------------------------------------- avclass
def cmd_avclass(a):
    WORK.mkdir(parents=True, exist_ok=True)
    jsonl = WORK / "vt3.jsonl"
    reports = sorted(VT_DIR.glob("*.json"))
    with jsonl.open("w") as out:
        for f in reports:
            out.write(json.dumps(json.loads(f.read_text())) + "\n")
    log(f"wrote {len(reports)} reports to {jsonl}")
    exe = a.avclass or (subprocess.check_output(["nix-build", "--no-out-link", str(AVCLASS_NIX)], text=True)
                        .strip() + "/bin/avclass")
    for extra, out in ((["-pup"], "avclass_family.tsv"), (["-t"], "avclass_tags.tsv")):
        subprocess.run([exe, "-f", str(jsonl), "-hash", "md5", "-o", str(WORK / out), *extra], check=True,
                       stderr=open(WORK / f"{out}.log", "w"))
        log(f"AVClass {' '.join(extra)} -> {WORK / out}")
    (WORK / "avclass_version.txt").write_text(AVCLASS_VERSION + "\n")


def read_avclass():
    fam = {}
    for line in (WORK / "avclass_family.tsv").read_text().splitlines():
        md5, f, pup = line.split("\t")[:3]
        if f == "-":  # AVClass found no AV label tag at all (output "<md5>\t-\t[]")
            fam[md5] = (None, None)
            continue
        fam[md5] = (None if f.startswith("SINGLETON:") else f, int(pup))
    tags = {}
    for line in (WORK / "avclass_tags.tsv").read_text().splitlines():
        parts = line.split("\t")
        tags[parts[0]] = parts[2] if len(parts) > 2 else ""
    return fam, tags


def family_votes(family, tag_str):
    if not family:
        return None
    for item in tag_str.split(","):
        if "|" not in item:
            continue
        t, n = item.rsplit("|", 1)
        if t.split(":")[-1] == family:
            return int(n)
    return None


# ---------------------------------------------------------------- table
def vt_row(md5, sha256, fam, tags):
    js, nf = VT_DIR / f"{sha256}.json", VT_DIR / f"{sha256}.404"
    row = dict.fromkeys(c for c, _ in VT_COLUMNS)
    row.update(md5=md5, sha256=sha256)
    if nf.exists():
        row.update(vt_known=0, vt_fetched_at=iso(nf.stat().st_mtime))
        return row, None
    if not js.exists():
        sys.exit(f"no VT result for {sha256}")
    at = json.loads(js.read_text())["data"]["attributes"]
    if at.get("md5") != md5 or at.get("sha256") != sha256:
        sys.exit(f"hash mismatch in report {js.name}")
    st = at.get("last_analysis_stats", {})
    ptc = at.get("popular_threat_classification") or {}
    top = lambda k: (ptc.get(k) or [{}])[0].get("value")  # noqa: E731
    f, pup = fam.get(md5, (None, None))
    tag_str = tags.get(md5)
    row.update(
        vt_known=1, vt_fetched_at=iso(js.stat().st_mtime),
        first_submission_date=iso(at.get("first_submission_date")),
        last_submission_date=iso(at.get("last_submission_date")),
        last_analysis_date=iso(at.get("last_analysis_date")),
        first_seen_itw_date=iso(at.get("first_seen_itw_date")),
        times_submitted=at.get("times_submitted"), unique_sources=at.get("unique_sources"),
        malicious=st.get("malicious"), suspicious=st.get("suspicious"), undetected=st.get("undetected"),
        harmless=st.get("harmless"), type_unsupported=st.get("type-unsupported"),
        engines=sum(st.get(k, 0) for k in ("malicious", "suspicious", "undetected", "harmless")),
        type_tag=at.get("type_tag"), tags=json.dumps(at.get("tags", [])), names=json.dumps(at.get("names", [])[:20]),
        vt_threat_label=ptc.get("suggested_threat_label"), vt_threat_category=top("popular_threat_category"),
        vt_threat_family=top("popular_threat_name"),
        avclass_family=f, avclass_family_votes=family_votes(f, tag_str or ""), avclass_is_pup=pup,
        avclass_tags=tag_str,
    )
    return row, js


README_ADD = """
## VirusTotal (added in version 2)
- `vt/<md5>.json`: raw VirusTotal API v3 file reports (`GET /files/<sha256>`), one for each binary that VirusTotal knows ({known} of {total}). Hash lookup only; no file was uploaded. Fetch period: {period}.
- `iot_malware_pcap_meta.sqlite`: new table `vt` (one row for each binary) and view `meta_vt` (`meta` LEFT JOIN `vt` on `md5`).
- `iot_malware_pcap_vt.csv`: export of the `vt` table.

### Schema
- `vt(md5, sha256, vt_known, vt_fetched_at, first_submission_date, last_submission_date, last_analysis_date, first_seen_itw_date, times_submitted, unique_sources, malicious, suspicious, undetected, harmless, type_unsupported, engines, type_tag, tags, names, vt_threat_label, vt_threat_category, vt_threat_family, avclass_family, avclass_family_votes, avclass_is_pup, avclass_tags)`
  - `vt_known` is 1 when VirusTotal has a report, 0 when it returned "not found" ({unknown} binaries). For `vt_known = 0`, only `md5`, `sha256`, `vt_known` and `vt_fetched_at` have a value.
  - Dates are ISO 8601 UTC. `vt_fetched_at` is the time of the lookup. The report fields show the state at that time.
  - `malicious` ... `type_unsupported` come from `last_analysis_stats`. `engines` is the number of engines with a verdict (malicious + suspicious + undetected + harmless).
  - `tags` and `names` are JSON lists (`names`: first 20).
  - `vt_threat_label`, `vt_threat_category`, `vt_threat_family` come from the VirusTotal `popular_threat_classification` (top entry). It exists for {ptc} binaries.
  - `avclass_family` is the AVClass2 family from the AV labels in `last_analysis_results` ({avc} binaries; NULL when AVClass finds no family). `avclass_family_votes` is the number of AV engines that support it. `avclass_is_pup` is the AVClass PUP flag. `avclass_tags` is the full AVClass2 tag string (`TAG|votes`, comma separated). AVClass version: {avclass}.
- The `family` column of `meta` is not changed (source: `iot_malware.zip`).
"""


def cmd_table(a):
    fam, tags = read_avclass()
    rows = meta_rows()
    out = STAGE / NAME
    if STAGE.exists():
        shutil.rmtree(STAGE)
    (out / "vt").mkdir(parents=True)
    with zipfile.ZipFile(ZIP_OLD) as z:
        (out / META).write_bytes(z.read(PFX + META))
        readme = z.read(PFX + "README.md").decode()
    data, n_json = [], 0
    for md5, sha256 in rows:
        row, js = vt_row(md5, sha256, fam, tags)
        data.append(row)
        if js:
            dst = out / "vt" / f"{md5}.json"
            try:
                os.link(js, dst)
            except OSError:
                shutil.copy2(js, dst)
            n_json += 1
    cols = [c for c, _ in VT_COLUMNS]
    con = sqlite3.connect(out / META)
    con.execute(f"create table vt({', '.join(f'{c} {t}' for c, t in VT_COLUMNS)})")
    con.executemany(f"insert into vt values ({','.join('?' * len(cols))})", [[r[c] for c in cols] for r in data])
    con.execute("create index vt_sha256 on vt(sha256)")
    meta_cols = [r[1] for r in con.execute("pragma table_info(meta)")]
    con.execute("create view meta_vt as select " + ", ".join(f"m.{c}" for c in meta_cols) + ", "
                + ", ".join(f"v.{c}" for c in cols if c not in ("md5", "sha256")) + " from meta m left join vt v using(md5)")
    con.commit()
    con.close()
    with open(out / "iot_malware_pcap_vt.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows([r[c] for c in cols] for r in data)

    known = [r for r in data if r["vt_known"]]
    n_avc = sum(1 for r in known if r["avclass_family"])
    n_ptc = sum(1 for r in known if r["vt_threat_label"])
    readme = readme.replace(
        "- `iot_malware_pcap_meta.csv`: export of the `meta` table.\n",
        "- `iot_malware_pcap_meta.csv`: export of the `meta` table.\n"
        "- `vt/<md5>.json`, `iot_malware_pcap_vt.csv`, table `vt`: VirusTotal reports and labels (see below).\n")
    readme = readme.rstrip("\n") + "\n" + README_ADD.format(
        known=len(known), total=len(data), unknown=len(data) - len(known), period=FETCH_PERIOD,
        ptc=n_ptc, avc=n_avc, avclass=AVCLASS_VERSION)
    (out / "README.md").write_text(readme)

    years = collections.Counter((r["first_submission_date"] or "")[:4] for r in known)
    rep = {
        "binaries": len(data), "vt_known": len(known), "vt_unknown": len(data) - len(known), "vt_json_staged": n_json,
        "avclass_family": n_avc, "avclass_singleton": len(known) - n_avc, "vt_threat_label": n_ptc,
        "malicious_0": sum(1 for r in known if not r["malicious"]),
        "avclass_top": collections.Counter(r["avclass_family"] for r in known if r["avclass_family"]).most_common(25),
        "vt_family_top": collections.Counter(r["vt_threat_family"] for r in known if r["vt_threat_family"]).most_common(15),
        "first_submission_year": dict(sorted(years.items())),
    }
    (WORK / "report.json").write_text(json.dumps(rep, indent=1))
    log(json.dumps({k: v for k, v in rep.items() if not k.endswith("_top")}))


# ---------------------------------------------------------------- zip / verify / install
def cmd_zip(a):
    if ZIP_NEW.exists():
        sys.exit(f"{ZIP_NEW} exists; remove it first")
    log(f"copy {ZIP_OLD.name} -> {ZIP_NEW.name}")
    shutil.copyfile(ZIP_OLD, ZIP_NEW)
    members = [f"{NAME}/README.md", f"{NAME}/{META}", f"{NAME}/iot_malware_pcap_vt.csv", f"{NAME}/vt"]
    subprocess.run(["zip", "-q", "-r", "-D", "-X", "-9", str(ZIP_NEW), *members], cwd=STAGE, check=True)
    log(f"added {members} -> {ZIP_NEW}")


def cmd_verify(a):
    res = {}
    subprocess.run(["unzip", "-tq", str(ZIP_NEW)], check=True)
    res["unzip_t"] = "ok"
    with zipfile.ZipFile(ZIP_OLD if ZIP_OLD.exists() else ZIP_V1) as zo, zipfile.ZipFile(ZIP_NEW) as zn:
        old = {i.filename: i for i in zo.infolist()}
        new = {i.filename: i for i in zn.infolist()}
        n_vt = sum(1 for n in new if n.startswith(PFX + "vt/") and n.endswith(".json"))
        res.update(old_members=len(old), new_members=len(new), vt_members=n_vt)
        assert len(old) == N_OLD_MEMBERS, len(old)
        assert len(new) == N_OLD_MEMBERS + n_vt + 1, (len(new), n_vt)  # + vt csv
        same = [n for n in old if n.startswith((PFX + "files/", PFX + "pcaps/"))]
        bad = [n for n in same if n not in new or (new[n].CRC, new[n].file_size) != (old[n].CRC, old[n].file_size)]
        assert not bad, bad[:5]
        res["unchanged_members_checked"] = len(same)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / META
            p.write_bytes(zn.read(PFX + META))
            con = sqlite3.connect(p)
            res["vt_rows"] = con.execute("select count(*) from vt").fetchone()[0]
            res["vt_known"] = con.execute("select count(*) from vt where vt_known=1").fetchone()[0]
            res["meta_vt_rows"] = con.execute("select count(*) from meta_vt").fetchone()[0]
            res["meta_rows"] = con.execute("select count(*) from meta").fetchone()[0]
            res["pcaps_rows"] = con.execute("select count(*) from pcaps").fetchone()[0]
            sample = con.execute("select md5, sha256 from vt where vt_known=1").fetchall()
            con.close()
        assert res["vt_rows"] == res["meta_rows"] == res["meta_vt_rows"] == 10668, res
        assert res["vt_known"] == n_vt == len(list(VT_DIR.glob("*.json"))), res
        for md5, sha256 in random.Random(0).sample(sample, 20):
            assert zn.read(f"{PFX}vt/{md5}.json") == (VT_DIR / f"{sha256}.json").read_bytes(), md5
        res["vt_json_spot_check"] = 20
        assert zn.read(PFX + "iot_malware_pcap_meta.csv") == zo.read(PFX + "iot_malware_pcap_meta.csv")
    (WORK / "verify.json").write_text(json.dumps(res, indent=1))
    log(f"verify ok: {res}")


def cmd_install(a):
    if not (WORK / "verify.json").exists():
        sys.exit("run verify first")
    if ZIP_V1.exists():
        sys.exit(f"{ZIP_V1} exists; stop")
    os.rename(ZIP_OLD, ZIP_V1)
    os.rename(ZIP_NEW, ZIP_OLD)
    h = hashlib.sha256()
    with open(ZIP_OLD, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    (RD / f"{NAME}.zip.sha256").write_text(f"{h.hexdigest()}  {NAME}.zip\n")
    log(f"installed; old zip kept as {ZIP_V1.name}; sha256 {h.hexdigest()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["avclass", "table", "zip", "verify", "install"])
    ap.add_argument("--avclass", help="path to the avclass executable (default: nix-build nix/avclass.nix)")
    a = ap.parse_args()
    {"avclass": cmd_avclass, "table": cmd_table, "zip": cmd_zip, "verify": cmd_verify, "install": cmd_install}[a.cmd](a)


if __name__ == "__main__":
    main()
