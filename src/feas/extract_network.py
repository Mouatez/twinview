"""Stage 1: network features of one sandbox pcap per JSON file (offline pcap parsing with tshark).

The sandbox-noise filter (noise.py) runs first; every string that survives goes through noise.scrub(),
so no `debian-<arch>` hostname reaches the output.

Groups (time per group in `_time_ms`; `tshark` = shared decode + per-flow table):
  N1 dns       queried names in first-seen order with counts, answers (name -> A records), rcodes
  N2 dst       remote endpoints of non-scan flows in three variants: `raw` (ip:port/proto),
               `masked` (/16 net:port/proto) and `scan` summaries ("scan: k IPs on port p/proto")
  N3 proto     protocol mix (top protocol of each packet) and transport/port mix, as fractions
  N4 flows     flow statistics (counts, established, SYN-only, RST, bytes/packets/duration quantiles)
  N5 payload   HTTP request lines, telnet strings, first bytes of C2 flows (hex + printable), UDP firsts
  N6 timing    first/last kept packet, active seconds, max pps, bursts, C2 retry period

A port is a scan port when the guest opens TCP (or sends UDP) to >= SCAN_K distinct remote IPs on it.

    python -I src/feas/extract_network.py --manifest data/subset/manifest.csv --pcap-root data/pcap \
        --out data/features/network --jobs 90
Input: <pcap-root>/<md5>_<run>.pcap for every paired row (runs listed in the manifest `runs` column).
Output: <out>/<md5>_<run>.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
from ipaddress import ip_address
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from noise import GUEST, is_noise, scrub  # noqa: E402

AGG = "\x1f"
FIELDS = ["frame.time_relative", "frame.len", "frame.protocols", "ip.src", "ip.dst", "ipv6.src", "ipv6.dst",
          "ip.proto", "tcp.srcport", "tcp.dstport", "udp.srcport", "udp.dstport", "tcp.flags.syn",
          "tcp.flags.ack", "tcp.flags.reset", "tcp.flags.fin", "tcp.len", "tcp.payload", "udp.payload",
          "dns.qry.name", "dns.qry.type", "dns.flags.response", "dns.flags.rcode", "dns.a",
          "http.request.method", "http.request.uri", "http.host", "http.user_agent", "http.response.code",
          "icmp.type"]
MULTI = {"dns.a"}
SCAN_K = 10
PAY_HEX = 768          # keep the first 384 payload bytes per flow direction (concatenated packets)
MAX_DNS, MAX_DST, MAX_STR = 60, 60, 40
RE_PRINT = re.compile(rb"[\x20-\x7e]{3,}")


def first(v: str) -> str:
    return v.split(AGG, 1)[0]


def printable(b: bytes, n: int = 96) -> str:
    return scrub(" ".join(m.group().decode() for m in RE_PRINT.finditer(b[:n]))[:n])


def uri_pattern(u: str) -> str:
    path, _, q = u.partition("?")
    path = re.sub(r"[0-9a-fA-F]{16,}", "<HASH>", path)
    keys = [kv.split("=")[0] for kv in q.split("&") if kv] if q else []
    return scrub(path[:80] + ("?" + "&".join(k[:20] + "=" for k in keys[:8]) if keys else ""))


def net16(ip: str) -> str:
    p = ip.split(".")
    return f"{p[0]}.{p[1]}.0.0/16" if len(p) == 4 else ip


def rtype(ip: str) -> str:
    try:
        a = ip_address(ip)
    except ValueError:
        return "other"
    if a.is_multicast or ip.endswith(".255"):
        return "broadcast"
    return "private" if a.is_private else "public"


def q(xs, ps=(0, 0.5, 0.9, 1.0)):
    if not xs:
        return [0] * len(ps)
    s = sorted(xs)
    return [round(s[min(len(s) - 1, int(p * (len(s) - 1)))], 3) for p in ps]


def tshark_stream(path: str):
    cmd = ["tshark", "-r", path, "-n", "-T", "fields", "-E", "separator=\t", "-E", "occurrence=a",
           "-E", f"aggregator={AGG}", "-E", "quote=n"]
    for f in FIELDS:
        cmd += ["-e", f]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        for raw in p.stdout:
            v = raw.decode("utf-8", "replace").rstrip("\n").split("\t")
            v += [""] * (len(FIELDS) - len(v))
            r = {}
            for k, x in zip(FIELDS, v):
                if k in ("tcp.payload", "udp.payload"):
                    x = first(x)[:PAY_HEX]
                elif k not in MULTI:
                    x = first(x)
                r[k] = x
            yield r
    finally:
        p.stdout.close()
        p.wait()


def parse(path: str, max_packets: int = 0, max_seconds: float = 0) -> dict:
    return parse_rows(tshark_stream(path), max_packets, max_seconds)


def parse_rows(rows, max_packets: int = 0, max_seconds: float = 0) -> dict:
    """Aggregate tshark rows (dicts with the FIELDS keys). A row may carry `_noise` (bool) to override
    the noise filter (stored rows, noise re-add). Early cut: stop after `max_packets` kept packets or
    after `max_seconds` from the first kept packet (0 = no cut)."""
    flows: "OrderedDict[tuple, dict]" = OrderedDict()
    dns_q: "OrderedDict[str, int]" = OrderedDict()
    dns_ans: dict[str, set] = defaultdict(set)
    rcodes = Counter()
    http = []
    proto_mix, port_mix = Counter(), Counter()
    times, out_times = [], []
    n_all = n_noise = 0
    t_cut = None
    for r in rows:
        noisy = r["_noise"] if "_noise" in r else is_noise(r)
        if max_packets and n_all - n_noise >= max_packets and not noisy:
            break
        n_all += 1
        if noisy:
            n_noise += 1
            continue
        try:
            t = float(r["frame.time_relative"] or 0)
            ln = int(r["frame.len"] or 0)
        except ValueError:
            continue
        if max_seconds:
            if t_cut is None:
                t_cut = t + max_seconds
            elif t > t_cut:
                n_all -= 1
                break
        times.append(t)
        protos = r["frame.protocols"].split(":")
        top = protos[-1] if protos else "?"
        proto_mix[top] += 1
        src = r["ip.src"] or r["ipv6.src"]
        dst = r["ip.dst"] or r["ipv6.dst"]
        tr = "tcp" if r["tcp.srcport"] else "udp" if r["udp.srcport"] else ("icmp" if "icmp" in protos else
                                                                           f"ip{r['ip.proto']}")
        sp = int(r["tcp.srcport"] or r["udp.srcport"] or 0)
        dp = int(r["tcp.dstport"] or r["udp.dstport"] or 0)
        out = src == GUEST
        if out:
            out_times.append(t)
        remote, rport, lport = (dst, dp, sp) if out else (src, sp, dp)
        port_mix[f"{tr}/{rport}" if tr in ("tcp", "udp") else tr] += 1
        if r["dns.qry.name"]:
            name = scrub(r["dns.qry.name"].split(AGG)[0].lower().rstrip("."))
            if r["dns.flags.response"] in ("0", "False", "false"):
                dns_q[name] = dns_q.get(name, 0) + 1
            else:
                rcodes[r["dns.flags.rcode"] or "0"] += 1
                for a in r["dns.a"].split(AGG):
                    if a:
                        dns_ans[name].add(a)
        if r["http.request.method"]:
            ua = scrub(r["http.user_agent"])[:100]
            http.append(f"{r['http.request.method']} {scrub(r['http.host'].lower())} {uri_pattern(r['http.request.uri'])}"
                        + (f" ua={ua}" if ua else ""))
        syn = r["tcp.flags.syn"] in ("1", "True")
        ack = r["tcp.flags.ack"] in ("1", "True")
        key = (tr, remote, rport, lport)
        f = flows.get(key)
        if f is None:
            f = flows[key] = {"tr": tr, "remote": remote, "rport": rport, "t0": t, "t1": t, "init_out": out,
                              "pk_out": 0, "pk_in": 0, "by_out": 0, "by_in": 0, "syn": 0, "synack": 0, "rst": 0,
                              "pay_out": "", "pay_in": "", "n_pay": 0, "http": False}
        f["t1"] = t
        if r["http.request.method"]:
            f["http"] = True
        f["pk_out" if out else "pk_in"] += 1
        f["by_out" if out else "by_in"] += ln
        if syn and not ack:
            f["syn"] += 1
        if syn and ack:
            f["synack"] += 1
        if r["tcp.flags.reset"] in ("1", "True"):
            f["rst"] += 1
        pay = r["tcp.payload"] or r["udp.payload"]
        if pay and not (tr == "udp" and rport == 53):
            f["n_pay"] += 1
            k = "pay_out" if out else "pay_in"
            if len(f[k]) < PAY_HEX:
                f[k] = (f[k] + pay.replace(":", ""))[:PAY_HEX]
    return {"flows": list(flows.values()), "dns_q": dns_q, "dns_ans": dns_ans, "rcodes": rcodes, "http": http,
            "proto_mix": proto_mix, "port_mix": port_mix, "times": times, "out_times": out_times,
            "n_all": n_all, "n_noise": n_noise}


def scan_ports(flows) -> dict:
    ips = defaultdict(set)
    for f in flows:
        if f["init_out"] and f["tr"] in ("tcp", "udp"):
            ips[(f["tr"], f["rport"])].add(f["remote"])
    return {k: len(v) for k, v in ips.items() if len(v) >= SCAN_K}


def extract(path: str, max_packets: int = 0, max_seconds: float = 0) -> dict:
    return extract_rows(tshark_stream(path), max_packets, max_seconds)


def extract_rows(rows, max_packets: int = 0, max_seconds: float = 0) -> dict:
    """Features from an iterable of tshark row dicts (see parse_rows); extract() = tshark + this."""
    T = {}
    t = time.perf_counter()
    P = parse_rows(rows, max_packets, max_seconds)
    T["tshark"] = round((time.perf_counter() - t) * 1000, 2)
    out: dict = {"n_packets": P["n_all"], "n_noise": P["n_noise"], "n_kept": P["n_all"] - P["n_noise"]}
    flows = P["flows"]
    scans = scan_ports(flows)
    nonscan = [f for f in flows if (f["tr"], f["rport"]) not in scans]

    def timed(name, fn):
        t0 = time.perf_counter()
        out[name] = fn()
        T[name] = round((time.perf_counter() - t0) * 1000, 2)

    def n1():
        qs = list(P["dns_q"].items())[:MAX_DNS]
        return {"queries": [[n, c] for n, c in qs],
                "answers": {n: sorted(P["dns_ans"][n])[:8] for n, _ in qs if P["dns_ans"].get(n)},
                "rcodes": dict(P["rcodes"]), "n_names": len(P["dns_q"])}

    def n2():
        eps = Counter()
        est = set()
        for f in nonscan:
            if f["tr"] not in ("tcp", "udp") or not f["init_out"]:
                continue
            e = (f["remote"], f["rport"], f["tr"])
            eps[e] += f["pk_out"] + f["pk_in"]
            if f["synack"] or f["n_pay"]:
                est.add(e)
        top = eps.most_common(MAX_DST)
        raw = [{"ip": ip, "port": p, "proto": tr, "pkts": n, "est": (ip, p, tr) in est, "type": rtype(ip)}
               for (ip, p, tr), n in top]
        masked = Counter()
        for (ip, p, tr), n in eps.items():
            masked[(net16(ip), p, tr)] += n
        return {"raw": raw, "masked": [{"net": a, "port": p, "proto": tr, "pkts": n}
                                       for (a, p, tr), n in masked.most_common(MAX_DST)],
                "scan": [{"proto": tr, "port": p, "n_ips": k} for (tr, p), k in sorted(scans.items(), key=lambda x: -x[1])],
                "n_endpoints": len(eps), "n_inbound_flows": sum(not f["init_out"] for f in flows)}

    def n3():
        tot = sum(P["proto_mix"].values()) or 1
        return {"protocols": {k: round(v / tot, 4) for k, v in P["proto_mix"].most_common(12)},
                "ports": {k: round(v / tot, 4) for k, v in P["port_mix"].most_common(12)}}

    def n4():
        tcp = [f for f in flows if f["tr"] == "tcp"]
        return {"n_flows": len(flows), "n_tcp": len(tcp), "n_udp": sum(f["tr"] == "udp" for f in flows),
                "n_icmp": sum(f["tr"] == "icmp" for f in flows), "n_out": sum(f["init_out"] for f in flows),
                "n_established": sum(bool(f["synack"]) for f in tcp),
                "n_syn_only": sum(f["syn"] > 0 and not f["synack"] and not f["n_pay"] for f in tcp),
                "n_rst": sum(f["rst"] > 0 for f in tcp), "n_remote_ips": len({f["remote"] for f in flows}),
                "n_remote_ports": len({f["rport"] for f in flows}),
                "bytes_out": sum(f["by_out"] for f in flows), "bytes_in": sum(f["by_in"] for f in flows),
                "pkts_per_flow_q": q([f["pk_out"] + f["pk_in"] for f in flows]),
                "dur_per_flow_q": q([f["t1"] - f["t0"] for f in flows])}

    def n5():
        tel, c2, udp = [], [], []
        seen_t, seen_c = set(), set()
        for f in flows:
            if f["tr"] == "tcp" and f["rport"] in (23, 2323):
                for k in ("pay_out", "pay_in"):
                    if f[k]:
                        s = printable(bytes.fromhex(f[k]), 384)[:160]
                        if s and s not in seen_t and len(tel) < MAX_STR:
                            seen_t.add(s)
                            tel.append(("out " if k == "pay_out" else "in ") + s)
        for f in nonscan:
            if not (f["pay_out"] or f["pay_in"]) or f["http"] or f["rport"] in (23, 2323, 53):
                continue
            ck = (f["remote"], f["rport"], f["tr"])
            if ck in seen_c:
                continue
            seen_c.add(ck)
            item = {"ep": f"{f['tr']}/{f['rport']}", "ip": f["remote"],
                    "out_hex": f["pay_out"][:64], "out_txt": printable(bytes.fromhex(f["pay_out"])) if f["pay_out"] else "",
                    "in_hex": f["pay_in"][:64], "in_txt": printable(bytes.fromhex(f["pay_in"])) if f["pay_in"] else ""}
            (c2 if f["tr"] == "tcp" else udp).append(item)
        return {"http": list(OrderedDict.fromkeys(P["http"]))[:MAX_STR], "telnet": tel,
                "c2": c2[:20], "udp": udp[:10]}

    def n6():
        ts = P["times"]
        if not ts:
            return {"t_first": None, "t_last": None, "active_s": 0, "max_pps": 0, "n_bursts": 0,
                    "burst_len_q": [0, 0, 0, 0], "retry_period_s": None}
        sec = Counter(int(x) for x in ts)
        active = sorted(sec)
        bursts, cur = [], 0
        prev = None
        for s in active:
            if sec[s] >= 5 and (prev is not None and s == prev + 1 and cur):
                cur += 1
            elif sec[s] >= 5:
                if cur:
                    bursts.append(cur)
                cur = 1
            else:
                if cur:
                    bursts.append(cur)
                cur = 0
            prev = s
        if cur:
            bursts.append(cur)
        # retry period: median gap between SYNs of the busiest non-scan outbound TCP endpoint
        per = None
        cand = [f for f in nonscan if f["tr"] == "tcp" and f["init_out"]]
        if cand:
            ep = Counter((f["remote"], f["rport"]) for f in cand).most_common(1)[0][0]
            t0s = sorted(f["t0"] for f in cand if (f["remote"], f["rport"]) == ep)
            gaps = [b - a for a, b in zip(t0s, t0s[1:])]
            per = q(gaps, (0.5,))[0] if gaps else None
        return {"t_first": round(ts[0], 2), "t_last": round(ts[-1], 2), "active_s": len(active),
                "max_pps": max(sec.values()), "n_bursts": len(bursts), "burst_len_q": q(bursts),
                "iat_out_q": q([b - a for a, b in zip(P["out_times"], P["out_times"][1:])]),
                "retry_period_s": per}

    for name, fn in (("N1", n1), ("N2", n2), ("N3", n3), ("N4", n4), ("N5", n5), ("N6", n6)):
        timed(name, fn)
    out["_time_ms"] = T
    return out


def _job(args):
    stem, src, dst = args
    if os.path.exists(dst):
        return stem, "skip", 0.0
    t = time.perf_counter()
    md5, _, run = stem.partition("_")
    try:
        r = {"hash": md5, "run_id": run, **extract(src)}
    except Exception as exc:  # noqa: BLE001
        r = {"hash": md5, "run_id": run, "_fatal": f"{type(exc).__name__}: {exc}"[:200]}
    tmp = dst + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(r, fh, separators=(",", ":"))
    os.replace(tmp, dst)
    return stem, "fatal" if "_fatal" in r else "ok", time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pcap-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="first N paired binaries (smoke test)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [r for r in csv.DictReader(open(a.manifest)) if r["corpus"] == "paired"]
    if a.limit:
        rows = rows[:a.limit]
    stems = [f"{r['hash']}_{run}" for r in rows for run in r["runs"].split(";") if run]
    # biggest pcaps first, so the long ones do not end up last
    sz = {s: os.path.getsize(os.path.join(a.pcap_root, s + ".pcap")) for s in stems}
    stems.sort(key=lambda s: -sz[s])
    jobs = [(s, os.path.join(a.pcap_root, s + ".pcap"), os.path.join(a.out, s + ".json")) for s in stems]
    st = Counter()
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (s, res, _) in enumerate(ex.map(_job, jobs, chunksize=1)):
            st[res] += 1
            if res == "fatal":
                print("fatal", s, file=sys.stderr)
            if i % 250 == 0:
                print(f"{i}/{len(jobs)} {dict(st)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    print(f"done {len(jobs)} {dict(st)} {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
