"""F4 network baseline inputs: per-run flow statistics (npz) and first payload bytes per flow (packet CNN input).

    nix-shell nix/cpu.nix --run 'python -I src/full/baselines/net_feats.py --views runs/<views f-srand> --jobs 32 [--limit N]'

Inputs per run stem (offline data; the pcaps were parsed once by tshark in P1): the P1 network JSON
(data/features/network/<stem>.json, N1-N6) and the per-packet row store (data/features/network_rows/<stem>.tsv.gz,
src/full/rows.py). Only kept packets (noise filter of P1) count, as in the spec v1 texts.
Flow statistics (column prefix):
  js.*    P1 counts: packets, noise, kept, DNS names, endpoints, inbound flows, scan targets, N4 and N6 numbers,
          N5 list sizes, hashed N3 protocol shares (32)
  pkt.*   packets out / in, bytes out / in, length histograms per direction (12 bins), inter-arrival quantiles,
          duration, TCP flag shares (SYN, ACK, RST, FIN), transport shares
  port.*  remote port shares: 23, 2323, 80, 8080, 443, 53, 123, 1900, 5555, 7547, 37215, 52869, 6667, 22, other,
          hashed remote ports (64)
  flow.*  number of flows, distinct remote IPs / ports, quantiles of packets, bytes and duration per flow
  pay.*   byte histogram (256) of the outbound payload bytes, payload packet share
No IP or domain value is a feature (only counts), so the c2 mask of spec v1 has no effect here.
Packet CNN input (uint16 [runs, F=16 flows, L=160]; 256 = pad): per flow in first-seen order: 16 header
bytes (transport, remote port hi/lo, min(255, packets), sizes of the first 12 packets as (len // 8) | 128 for
outbound), then 96 outbound and 48 inbound payload bytes.
Output: WORK/data/full/baselines/<out>.npz (ids = run stems, X, names), <out>_pkt.npy (+ ids in the npz order),
<out>.json (args, git, counts, seconds).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full import paths as P  # noqa: E402

NET = P.WORK / "data/features/network"
ROWS = P.WORK / "data/features/network_rows"
OUT = P.WORK / "data/full/baselines"
PORTS = [23, 2323, 80, 8080, 443, 53, 123, 1900, 5555, 7547, 37215, 52869, 6667, 22]
LEN_BINS = [0, 60, 64, 80, 100, 128, 200, 300, 500, 800, 1200, 1500, 1 << 30]
F, L, HDR, POUT, PIN = 16, 160, 16, 96, 48
QS = (0, 25, 50, 75, 90, 100)


def names() -> list[str]:
    n = ["js.packets", "js.noise", "js.kept", "js.dns_names", "js.endpoints", "js.inbound_flows", "js.scan"]
    n += [f"js.n4.{k}" for k in ("n_flows", "n_tcp", "n_udp", "n_icmp", "n_out", "n_established", "n_syn_only", "n_rst",
                                 "n_remote_ips", "n_remote_ports", "bytes_out", "bytes_in")]
    n += [f"js.n4.pkts_q{i}" for i in range(4)] + [f"js.n4.dur_q{i}" for i in range(4)]
    n += [f"js.n6.{k}" for k in ("active_s", "max_pps", "n_bursts", "retry_period_s")] + [f"js.n6.burst_q{i}" for i in range(4)]
    n += [f"js.n5.{k}" for k in ("http", "telnet", "c2", "udp")] + [f"js.n3.{i}" for i in range(32)]
    n += ["pkt.n_out", "pkt.n_in", "pkt.bytes_out", "pkt.bytes_in", "pkt.duration"]
    n += [f"pkt.len_out.{i}" for i in range(len(LEN_BINS) - 1)] + [f"pkt.len_in.{i}" for i in range(len(LEN_BINS) - 1)]
    n += [f"pkt.iat_q{q}" for q in QS] + ["pkt.syn", "pkt.ack", "pkt.rst", "pkt.fin", "pkt.tcp", "pkt.udp", "pkt.icmp", "pkt.other"]
    n += [f"port.{p}" for p in PORTS] + ["port.other"] + [f"port.h.{i}" for i in range(64)]
    n += ["flow.n", "flow.remote_ips", "flow.remote_ports"] + [f"flow.{k}_q{q}" for k in ("pkts", "bytes", "dur") for q in QS]
    n += [f"pay.hist.{i}" for i in range(256)] + ["pay.share"]
    return n


NAMES = names()
COL = {n: i for i, n in enumerate(NAMES)}


def lg(v) -> float:
    try:
        return math.log1p(max(0.0, float(v or 0)))
    except (TypeError, ValueError):
        return 0.0


def hexbytes(s: str) -> bytes:
    s = (s or "").replace(":", "")
    try:
        return bytes.fromhex(s[: len(s) // 2 * 2])
    except ValueError:
        return b""


def js_feats(js: dict, x: np.ndarray):
    x[COL["js.packets"]] = lg(js.get("n_packets"))
    x[COL["js.noise"]] = lg(js.get("n_noise"))
    x[COL["js.kept"]] = lg(js.get("n_kept"))
    n1, n2 = js.get("N1") or {}, js.get("N2") or {}
    x[COL["js.dns_names"]] = lg(n1.get("n_names"))
    x[COL["js.endpoints"]] = lg(n2.get("n_endpoints"))
    x[COL["js.inbound_flows"]] = lg(n2.get("n_inbound_flows"))
    x[COL["js.scan"]] = lg(len(n2.get("scan") or []))
    n4 = js.get("N4") or {}
    for k in ("n_flows", "n_tcp", "n_udp", "n_icmp", "n_out", "n_established", "n_syn_only", "n_rst", "n_remote_ips",
              "n_remote_ports", "bytes_out", "bytes_in"):
        x[COL[f"js.n4.{k}"]] = lg(n4.get(k))
    for i, v in enumerate((n4.get("pkts_per_flow_q") or [])[:4]):
        x[COL[f"js.n4.pkts_q{i}"]] = lg(v)
    for i, v in enumerate((n4.get("dur_per_flow_q") or [])[:4]):
        x[COL[f"js.n4.dur_q{i}"]] = lg(v)
    n6 = js.get("N6") or {}
    for k in ("active_s", "max_pps", "n_bursts", "retry_period_s"):
        x[COL[f"js.n6.{k}"]] = lg(n6.get(k))
    for i, v in enumerate((n6.get("burst_len_q") or [])[:4]):
        x[COL[f"js.n6.burst_q{i}"]] = lg(v)
    n5 = js.get("N5") or {}
    for k in ("http", "telnet", "c2", "udp"):
        x[COL[f"js.n5.{k}"]] = lg(len(n5.get(k) or []))
    pr = (js.get("N3") or {}).get("protocols") or {}
    t = sum(v for v in pr.values() if isinstance(v, (int, float))) or 1
    for k, v in pr.items():
        if isinstance(v, (int, float)):
            x[COL["js.n3.0"] + zlib.crc32(k.encode()) % 32] += v / t


def row_feats(rows: list, x: np.ndarray, pk: np.ndarray):
    from full import rows as R
    if not rows:
        return
    ts, nout, nin, bout, bin_ = [], 0, 0, 0, 0
    lo, li = [], []
    fl = Counter()
    tr = Counter()
    rp = Counter()
    flows: dict = {}
    order = []
    pay = np.zeros(256)
    npay = 0
    for r in rows:
        try:
            key, out = R.flow_dir(r)
        except (ValueError, KeyError):
            continue
        t = float(r.get("frame.time_relative") or 0)
        n = int(float(r.get("frame.len") or 0))
        ts.append(t)
        (lo if out else li).append(n)
        if out:
            nout, bout = nout + 1, bout + n
        else:
            nin, bin_ = nin + 1, bin_ + n
        for f in ("syn", "ack", "reset", "fin"):
            v = r.get(f"tcp.flags.{f}")
            if v in ("1", "True", "true"):
                fl[f] += 1
        tr[key[0] if key[0] in ("tcp", "udp", "icmp") else "other"] += 1
        rp[key[2]] += 1
        p = hexbytes(r.get("tcp.payload") or r.get("udp.payload") or "")
        if p:
            npay += 1
            if out:
                pay += np.bincount(np.frombuffer(p, np.uint8), minlength=256)
        if key not in flows:
            flows[key] = {"t0": t, "t1": t, "n": 0, "b": 0, "sizes": [], "out": b"", "in": b""}
            order.append(key)
        f = flows[key]
        f["t1"], f["n"], f["b"] = t, f["n"] + 1, f["b"] + n
        if len(f["sizes"]) < 12:
            f["sizes"].append(min(127, n // 8) | (128 if out else 0))
        if p:
            if out and len(f["out"]) < POUT:
                f["out"] += p[: POUT - len(f["out"])]
            elif not out and len(f["in"]) < PIN:
                f["in"] += p[: PIN - len(f["in"])]
    n = len(ts)
    if not n:
        return
    x[COL["pkt.n_out"]], x[COL["pkt.n_in"]] = lg(nout), lg(nin)
    x[COL["pkt.bytes_out"]], x[COL["pkt.bytes_in"]] = lg(bout), lg(bin_)
    ts_a = np.sort(np.array(ts))
    x[COL["pkt.duration"]] = lg(ts_a[-1] - ts_a[0])
    for name, v in (("len_out", lo), ("len_in", li)):
        if v:
            hb = np.histogram(v, bins=LEN_BINS)[0]
            x[COL[f"pkt.{name}.0"]:COL[f"pkt.{name}.0"] + len(hb)] = hb / len(v)
    if n > 1:
        iat = np.diff(ts_a)
        for q in QS:
            x[COL[f"pkt.iat_q{q}"]] = lg(np.percentile(iat, q) * 1000)
    for f, c in (("syn", "syn"), ("ack", "ack"), ("rst", "reset"), ("fin", "fin")):
        x[COL[f"pkt.{f}"]] = fl[c] / n
    for k in ("tcp", "udp", "icmp", "other"):
        x[COL[f"pkt.{k}"]] = tr[k] / n
    for p, c in rp.items():
        x[COL[f"port.{p}" if p in PORTS else "port.other"]] += c / n
        x[COL["port.h.0"] + zlib.crc32(str(p).encode()) % 64] += c / n
    x[COL["flow.n"]] = lg(len(flows))
    x[COL["flow.remote_ips"]] = lg(len({k[1] for k in flows}))
    x[COL["flow.remote_ports"]] = lg(len({k[2] for k in flows}))
    for k, vals in (("pkts", [f["n"] for f in flows.values()]), ("bytes", [f["b"] for f in flows.values()]),
                    ("dur", [f["t1"] - f["t0"] for f in flows.values()])):
        for q in QS:
            x[COL[f"flow.{k}_q{q}"]] = lg(np.percentile(vals, q))
    if pay.sum():
        x[COL["pay.hist.0"]:COL["pay.hist.0"] + 256] = pay / pay.sum()
    x[COL["pay.share"]] = npay / n
    for i, key in enumerate(order[:F]):
        f = flows[key]
        hdr = [{"tcp": 1, "udp": 2, "icmp": 3}.get(key[0], 4), (key[2] >> 8) & 255, key[2] & 255, min(255, f["n"])]
        hdr += f["sizes"]
        pk[i, : len(hdr)] = hdr
        o = np.frombuffer(f["out"], np.uint8)
        pk[i, HDR:HDR + len(o)] = o
        q = np.frombuffer(f["in"], np.uint8)
        pk[i, HDR + POUT:HDR + POUT + len(q)] = q


def _job(stem: str):
    from full import rows as R
    x = np.zeros(len(NAMES), np.float32)
    pk = np.full((F, L), 256, np.uint16)
    err = []
    try:
        js_feats(json.load(open(NET / f"{stem}.json")), x)
    except (OSError, ValueError) as e:
        err.append(f"json:{type(e).__name__}")
    try:
        rows = [r for r in R.read_store(str(ROWS / f"{stem}.tsv.gz")) if not r["_noise"]]
        row_feats(rows, x, pk)
    except (OSError, ValueError, AssertionError, EOFError) as e:
        err.append(f"rows:{type(e).__name__}")
    return stem, x, pk, err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--views", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="net_flow")
    a = ap.parse_args()
    t0 = time.time()
    stems = sorted({json.loads(ln)["unit"] for v in a.views for ln in open(Path(v) / "units.jsonl")
                    if '"view": "network"' in ln})
    if a.limit:
        stems = stems[: a.limit]
    X = np.zeros((len(stems), len(NAMES)), np.float32)
    PK = np.lib.format.open_memmap(OUT / f"{a.out}_pkt.npy", "w+", np.uint16, (len(stems), F, L))
    errs = Counter()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (s, x, pk, err) in enumerate(ex.map(_job, stems, chunksize=16)):
            X[i], PK[i] = x, pk
            for e in err:
                errs[e] += 1
    PK.flush()
    np.savez_compressed(OUT / f"{a.out}.npz", ids=np.array(stems), X=X, names=np.array(NAMES))
    from full.baselines.common import git_hash
    rep = {"args": vars(a), "git": git_hash(), "n": len(stems), "n_features": len(NAMES), "errors": dict(errs),
           "seconds": round(time.time() - t0), "views": [str(Path(v).resolve()) for v in a.views]}
    json.dump(rep, open(OUT / f"{a.out}.json", "w"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
