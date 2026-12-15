"""Paths of the full-phase work dir and of the raw inputs.

WORK comes from the env (set it to the work dir; default: <repo>/work). RAW holds the input zips and metadata DBs
(read-only; default: $WORK/data/raw). Set RAW when the zips are somewhere else.

    WORK=<dir> python -I src/full/build.py ...
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("WORK", REPO / "work"))
RAW = Path(os.environ.get("RAW", WORK / "data/raw"))
BUILD = Path(os.environ.get("BUILD", WORK / "data/build"))
SPLITS = BUILD / "splits"
META = WORK / "data/meta"          # files extracted from the raw zips (v2 sqlite)
LOGS = WORK / "logs"
# zip member prefixes (member = prefix + hash)
PFX = {
    "paired": "iot_malware_pcap_dataset/files/", "pcap": "iot_malware_pcap_dataset/pcaps/",
    "iotmal": "iotmal/files/", "msrc": "msrc/files/", "mollvm": "mollvm/files/", "iotobf": "iotobf/files/",
    "iotfw": "iotfw/files/", "iot_malware_c": "iot_malware/cfiles/", "iot_malware_d": "iot_malware/dfiles/",
}
PCAP_SQLITE_MEMBER = "iot_malware_pcap_dataset/iot_malware_pcap_meta.sqlite"
# corpus -> raw zip of its members
ZIP = {"paired": "iot_malware_pcap_dataset.zip", "iotmal": "iotmal.zip", "msrc": "msrc.zip", "mollvm": "mollvm.zip",
       "iotobf": "iotobf.zip", "iotfw": "iotfw.zip", "iotmalx_packed": "iot_malware.zip"}


def raw(name: str) -> Path:
    p = RAW / name
    if p.exists():
        return p
    raise FileNotFoundError(f"raw input {name}: not in {RAW} (set RAW to the dir of the input zips)")


def pcap_sqlite() -> Path:
    """The v2 metadata sqlite, extracted once from the v2 zip into META (or $PCAP_SQLITE)."""
    if os.environ.get("PCAP_SQLITE"):
        return Path(os.environ["PCAP_SQLITE"])
    out = META / "iot_malware_pcap_meta.sqlite"
    if not out.exists():
        import shutil
        import zipfile
        META.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(raw("iot_malware_pcap_dataset.zip")) as z, z.open(PCAP_SQLITE_MEMBER) as src, \
                open(str(out) + ".part", "wb") as dst:
            shutil.copyfileobj(src, dst)
        os.replace(str(out) + ".part", out)
        out.chmod(0o444)
    return out


def ro(p) -> sqlite3.Connection:
    p = Path(p)
    assert p.exists(), p  # sqlite would create a missing file
    return sqlite3.connect(f"file:{p}?mode=ro&immutable=1", uri=True)
