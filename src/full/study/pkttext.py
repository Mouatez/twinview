"""N8 and N9 packet atoms (study), built from the P1 per-packet row store (src/full/rows.py). No tshark pass.

Only kept packets (noise filter of P1) are used, in capture order.

N9 = one text line per kept packet:
    N9a  header:   `+0.12 out tcp 51234>23 1.2.0.0/16 SYN len=60`
                   relative time (s, since the first kept packet of the run), direction (out = from the guest),
                   protocol (transport, + `/app` for the top dissector, e.g. udp/dns), ports src>dst as on the
                   wire, remote IP (raw | /16 masked | removed), TCP flags, frame length (frame.len)
    N9b  header + ` pay="..."`: printable runs (>= 3 chars) of the payload, <= 64 chars
    N9c  header + ` hex=...`: payload hex, <= 32 bytes
    A payload that the store did not keep (P1 keeps the first 384 bytes per flow direction) shows `pay=<cut>`
    / `hex=<cut>`. In masked modes, IPv4 strings inside the printable payload become `<ip>`.
Selection: `first` = the first K kept packets; `flow` = flows (transport, remote, ports) ranked by kept packet
count (ties: first seen), the first P packets of each (P = per_flow, default 4), flow by flow, up to K lines.
The CLI ranks flows over the first FLOW_CAP = 50 000 kept packets of a run (memory bound for 650 k-packet scans);
its `n_kept` field is capped at FLOW_CAP too.
Payload marker: the store writes "." for a kept payload that it did not keep; load_rows() keeps it as <cut>
(rows.read_store() would turn it into "00"). A real 1-byte zero payload stays hex=00.
N8 = signed frame lengths of the first 32 kept packets (+ out, - in).

API (for the atoms/probes code):
    rows = load_rows(stem)                       # kept row dicts of one run (`<md5>_<run_id>`)
    lines(rows, variant="a", k=64, mode="first", ip="mask16", per_flow=4) -> list[str]
    text(rows, ...) -> str                       # "\n".join(lines(...))
    n8(rows, n=32) -> list[int]
    VARIANTS -> {name: kwargs}, e.g. "n9b_k64_flow_mask16"
CLI:
    python -I src/full/study/pkttext.py build [--jobs 32]   # D-small paired runs -> data/study/n9/<variant>.jsonl, n8.jsonl
    python -I src/full/study/pkttext.py check --n 10        # lines vs an independent tshark read of the pcap
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from feas.noise import GUEST, scrub  # noqa: E402
from full import paths as P  # noqa: E402
from full import rows as R  # noqa: E402

ROWS = P.WORK / "data/features/network_rows"
OUT = P.WORK / "data/study/n9"
PAY_CHARS, HEX_BYTES = 64, 32
KS, MODES, IPS, KINDS = (16, 64, 256), ("first", "flow"), ("raw", "mask16", "none"), ("a", "b", "c")
VARIANTS = {f"n9{v}_k{k}_{m}_{ip}": {"variant": v, "k": k, "mode": m, "ip": ip}
            for v in KINDS for k in KS for m in MODES for ip in IPS}
FLOW_CAP = 50_000
RE_PRINT = re.compile(rb"[\x20-\x7e]{3,}")
RE_IP4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
SKIP_PROTO = {"eth", "ethertype", "sll", "ip", "ipv6", "tcp", "udp", "icmp", "icmpv6", "data", "vlan", "arp"}
CUT = object()


# ---------------------------------------------------------------- rows
def load_rows(stem: str, max_kept: int = 0) -> list[dict]:
    """Kept rows of one run, in capture order. The payload marker "." of the store (= not stored) stays CUT."""
    out = []
    with gzip.open(ROWS / f"{stem}.tsv.gz", "rt", newline="\n") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        assert head[0] == "#rows-v1", stem
        cols = head[1:]
        for i, ln in enumerate(fh):
            v = ln.rstrip("\n").split("\t")
            if v[0] == "1":
                continue
            r = dict(zip(cols, v))
            r["_idx"] = i   # 0-based capture index (frame.number - 1)
            out.append(r)
            if max_kept and len(out) >= max_kept:
                break
    return out


def _payload(r):
    """bytes, CUT, or b''."""
    h = r["tcp.payload"] or r["udp.payload"]
    if h == ".":
        return CUT
    try:
        return bytes.fromhex(h.replace(":", ""))
    except ValueError:
        return b""


def _flow(r):
    try:
        return R.flow_dir(r)
    except ValueError:
        return (("?", r["ip.src"] or r["ipv6.src"], 0, 0), (r["ip.src"] or r["ipv6.src"]) == GUEST)


def _ip(remote: str, ip: str) -> str:
    if ip == "none" or not remote:
        return ""
    if ip == "mask16":
        p = remote.split(".")
        return f"{p[0]}.{p[1]}.0.0/16" if len(p) == 4 else "<ip6>"
    return remote


# ---------------------------------------------------------------- one line
def line(r: dict, t0: float, variant: str = "a", ip: str = "mask16") -> str:
    (tr, remote, _rp, _lp), out = _flow(r)
    protos = r["frame.protocols"].split(":")
    app = next((x for x in reversed(protos) if x not in SKIP_PROTO), "")
    proto = tr + (f"/{app}" if app and app != tr else "")
    sp = r["tcp.srcport"] or r["udp.srcport"]
    dp = r["tcp.dstport"] or r["udp.dstport"]
    try:
        dt = float(r["frame.time_relative"] or 0) - t0
    except ValueError:
        dt = 0.0
    parts = [f"+{dt:.2f}", "out" if out else "in", proto]
    if sp or dp:
        parts.append(f"{sp}>{dp}")
    elif tr == "icmp" and r.get("icmp.type"):
        parts.append(f"type={r['icmp.type']}")
    rip = _ip(remote, ip)
    if rip:
        parts.append(rip)
    if r["tcp.srcport"]:
        fl = [n for k, n in (("tcp.flags.syn", "SYN"), ("tcp.flags.ack", "ACK"), ("tcp.flags.fin", "FIN"),
                             ("tcp.flags.reset", "RST")) if r[k] in ("1", "True")]
        if fl:
            parts.append(",".join(fl))
    parts.append(f"len={r['frame.len']}")
    if variant in ("b", "c"):
        pay = _payload(r)
        if pay is CUT:
            parts.append("pay=<cut>" if variant == "b" else "hex=<cut>")
        elif pay:
            if variant == "b":
                s = scrub(" ".join(m.group().decode() for m in RE_PRINT.finditer(pay)))[:PAY_CHARS]
                if ip != "raw":
                    s = RE_IP4.sub("<ip>", s)
                if s:
                    parts.append("pay=" + json.dumps(s))
            else:
                parts.append("hex=" + pay[:HEX_BYTES].hex())
    return " ".join(parts)


# ---------------------------------------------------------------- selection
def select(rows: list[dict], k: int = 64, mode: str = "first", per_flow: int = 4) -> list[dict]:
    if mode == "first":
        return rows[:k]
    flows: "OrderedDict[tuple, list]" = OrderedDict()
    for r in rows:
        flows.setdefault(_flow(r)[0], []).append(r)
    ranked = sorted(flows.values(), key=lambda v: -len(v))   # stable: ties keep first-seen order
    out = []
    for v in ranked:
        out += v[:per_flow]
        if len(out) >= k:
            break
    return out[:k]


def lines(rows: list[dict], variant: str = "a", k: int = 64, mode: str = "first", ip: str = "mask16",
          per_flow: int = 4) -> list[str]:
    if not rows:
        return []
    t0 = float(rows[0]["frame.time_relative"] or 0)
    return [line(r, t0, variant, ip) for r in select(rows, k, mode, per_flow)]


def text(rows, **kw) -> str:
    return "\n".join(lines(rows, **kw))


def n8(rows: list[dict], n: int = 32) -> list[int]:
    return [int(r["frame.len"] or 0) * (1 if _flow(r)[1] else -1) for r in rows[:n]]


# ---------------------------------------------------------------- CLI: build
def dsmall_runs(path: Path) -> list[dict]:
    js = json.load(open(path))
    md5s = {h for part in js["parts"].values() for h in part.get("paired", [])}
    runs = [r for r in csv.DictReader(open(P.BUILD / "runs.csv")) if r["corpus"] == "paired" and r["md5"] in md5s]
    return sorted(runs, key=lambda r: r["filename"])


def _build_one(stem: str):
    if not (ROWS / f"{stem}.tsv.gz").exists():
        return stem, None
    rows = load_rows(stem, max_kept=FLOW_CAP)
    res = {name: lines(rows, **kw) for name, kw in VARIANTS.items()}
    res["n8"] = n8(rows)
    res["_n_kept"] = len(rows)
    return stem, res


def build(a):
    runs = dsmall_runs(Path(a.dsmall))
    OUT.mkdir(parents=True, exist_ok=True)
    stems = [r["filename"][:-5] for r in runs]
    with open(OUT / "_runs.txt", "w") as fh:
        fh.writelines(s + "\n" for s in stems)
    commit = (P.WORK / "code/GIT_COMMIT").read_text().strip() if (P.WORK / "code/GIT_COMMIT").exists() else ""
    tmp = {n: open(OUT / f"{n}.jsonl.part", "w") for n in [*VARIANTS, "n8"]}
    miss, t = 0, time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for stem, res in ex.map(_build_one, stems, chunksize=4):
            if res is None:
                miss += 1
                continue
            md5, run = stem.split("_", 1)
            base = {"stem": stem, "md5": md5, "run_id": run, "n_kept": res["_n_kept"]}
            for n in VARIANTS:
                tmp[n].write(json.dumps(base | {"n_lines": len(res[n]), "text": "\n".join(res[n])}) + "\n")
            tmp["n8"].write(json.dumps(base | {"seq": res["n8"]}) + "\n")
    for n, fh in tmp.items():
        fh.close()
        os.replace(OUT / f"{n}.jsonl.part", OUT / f"{n}.jsonl")
    meta = {"n_runs": len(stems), "missing_rows": miss, "variants": list(VARIANTS), "per_flow": 4, "flow_cap": FLOW_CAP,
            "pay_chars": PAY_CHARS, "hex_bytes": HEX_BYTES, "git_commit": commit, "dsmall": a.dsmall,
            "wall_s": round(time.time() - t)}
    json.dump(meta, open(OUT / "_meta.json", "w"), indent=1)
    print(json.dumps(meta))


# ---------------------------------------------------------------- CLI: check vs tshark
TS_FIELDS = ["frame.number", "frame.len", "ip.src", "ip.dst", "tcp.srcport", "tcp.dstport", "udp.srcport",
             "udp.dstport", "tcp.flags.syn", "tcp.flags.reset"]
RE_LINE = re.compile(r"^\+\S+ (out|in) (\S+)(?: (\d+)>(\d+))?.*?(?: (SYN\S*|ACK\S*|FIN\S*|RST\S*))? len=(\d+)")


def _tshark(pcap: str) -> list[dict]:
    cmd = ["tshark", "-r", pcap, "-n", "-T", "fields", "-E", "separator=\t", "-E", "occurrence=f"]
    for f in TS_FIELDS:
        cmd += ["-e", f]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout.decode()
    return [dict(zip(TS_FIELDS, ln.split("\t"))) for ln in out.splitlines()]


def check(a):
    runs = [r for r in dsmall_runs(Path(a.dsmall)) if int(r["kept"] or 0) > 0]
    rng = random.Random(a.seed)
    pick = rng.sample(runs, a.n)
    z = zipfile.ZipFile(P.raw("iot_malware_pcap_dataset.zip"))
    res = []
    for r in pick:
        stem = r["filename"][:-5]
        rows = load_rows(stem)
        with tempfile.TemporaryDirectory(dir=P.WORK / "tmp") as td:
            pc = os.path.join(td, r["filename"])
            with z.open(P.PFX["pcap"] + r["filename"]) as s, open(pc, "wb") as d:
                d.write(s.read())
            ts = _tshark(pc)
        errs = []
        for k, mode in ((256, "first"), (10 ** 9, "first")):
            ls = lines(rows, variant="a", k=k, mode=mode, ip="raw")
            sel = select(rows, k, mode)
            want = min(k, len(rows))
            if len(ls) != want:
                errs.append(f"count {len(ls)} != {want}")
            idx = [x["_idx"] for x in sel]
            if idx != sorted(idx):
                errs.append("order")
            for ln, x in zip(ls, sel):
                t = ts[x["_idx"]]
                m = RE_LINE.match(ln)
                sp = t["tcp.srcport"] or t["udp.srcport"]
                dp = t["tcp.dstport"] or t["udp.dstport"]
                out = t["ip.src"] == GUEST
                got = (m.group(1) == "out", m.group(3) or "", m.group(4) or "", m.group(6)) if m else None
                exp = (out, sp, dp, t["frame.len"])
                if got != exp:
                    errs.append(f"pkt {t['frame.number']}: {ln!r} vs {exp}")
                    break
        res.append({"stem": stem, "n_pcap": len(ts), "n_kept": len(rows), "lines_k256": min(256, len(rows)),
                    "ok": not errs, "errors": errs[:3]})
        print(json.dumps(res[-1]), flush=True)
    ok = sum(x["ok"] for x in res)
    rep = {"n": len(res), "ok": ok, "runs": res, "example_n9b": text(load_rows(pick[0]["filename"][:-5]),
                                                                     variant="b", k=16)}
    json.dump(rep, open(OUT / "_check.json", "w"), indent=1)
    print(f"check: {ok}/{len(res)} runs match")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check"])
    ap.add_argument("--dsmall", default=str(P.WORK / "data/study/dsmall.json"))
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    build(a) if a.cmd == "build" else check(a)


if __name__ == "__main__":
    main()
