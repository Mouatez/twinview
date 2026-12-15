"""Per-packet row store of one sandbox run, and row-level pcap edits (P1, E8, E23, (p,p) augmentation).

Store: `data/features/network_rows/<md5>_<run>.tsv.gz`, one line per packet in capture order, written while
extract_network.py parses the pcap (one tshark pass). Columns: `_noise` (1 = the noise.py filter drops
the packet) + extract_network.FIELDS, the tshark values exactly as extract_network.tshark_stream() gives
them. Only the payload is cut, so the store stays small:
- a kept packet keeps its payload (<= PAY_HEX hex chars) while its flow direction still has room in the
  PAY_HEX buffer of parse_rows(); after that the payload is "." (= "payload present, not stored");
- a noise packet keeps <= NOISE_HEX hex chars.
read_store() turns "." into "00". So extract_rows(read_store(f)) gives the same JSON as extract(pcap),
apart from `_time_ms` (checked by `netx.py check`).

Edits are generators over row dicts (the `_noise` key is a bool). They are deterministic for a given
random.Random. All of them keep the capture order, except jitter, which re-sorts in a bounded window.

    drop(rows, p, rng)             drop each kept packet with probability p
    noise_readd(rows, r, rng)      each noise packet passes the filter with probability r
    pad(rows, max_bytes, rng)      append 1..max_bytes random bytes to each payload packet
    frag(rows, k)                  split each payload packet (>= 16 bytes) into k packets
    jitter(rows, sec, rng)         add U(0, sec) seconds to each kept packet time, re-sort (window)
    dummy(rows, k, rng, t0, t1)    add k fake outbound TCP flows to random public IPs between t0 and t1
    time_crop(rows, a, b)          keep kept packets with t in [a, b] (seconds, relative to the capture)
    flow_subsample(rows, frac, rng) keep each flow (transport, remote, ports) with probability frac
Variant names (netx.py variants): n<N>, t<T> (early cut, no edit), drop<p>, noise<r>, pad<B>, frag<k>,
jitter<s>, dummy<k>.
"""
from __future__ import annotations

import gzip
import heapq
import os
import random
import re
import sys
import zlib
from ipaddress import ip_address
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feas import extract_network as EN  # noqa: E402
from feas.noise import GUEST, is_noise  # noqa: E402

COLS = ["_noise"] + EN.FIELDS
HEADER = "#rows-v1\t" + "\t".join(COLS)
NOISE_HEX = 64
PAY_KEYS = ("tcp.payload", "udp.payload")


# ---------------------------------------------------------------- flow key (same rule as parse_rows)
def flow_dir(r: dict):
    """((transport, remote, rport, lport), outbound) of a row, as in extract_network.parse_rows."""
    protos = r["frame.protocols"].split(":")
    src = r["ip.src"] or r["ipv6.src"]
    dst = r["ip.dst"] or r["ipv6.dst"]
    tr = "tcp" if r["tcp.srcport"] else "udp" if r["udp.srcport"] else ("icmp" if "icmp" in protos else
                                                                       f"ip{r['ip.proto']}")
    sp = int(r["tcp.srcport"] or r["udp.srcport"] or 0)
    dp = int(r["tcp.dstport"] or r["udp.dstport"] or 0)
    out = src == GUEST
    remote, rport, lport = (dst, dp, sp) if out else (src, sp, dp)
    return (tr, remote, rport, lport), out


# ---------------------------------------------------------------- store
def store_tee(rows, path: str):
    """Yield each row (with `_noise` set) and write it to the store at `path` (atomic rename at the end)."""
    tmp = f"{path}.{os.getpid()}.tmp"
    buf: dict = {}
    with gzip.open(tmp, "wt", compresslevel=4, newline="\n") as fh:
        fh.write(HEADER + "\n")
        for r in rows:
            noisy = is_noise(r)
            r["_noise"] = noisy
            vals = dict(r)
            pay_k = "tcp.payload" if r["tcp.payload"] else "udp.payload" if r["udp.payload"] else ""
            if pay_k:
                if noisy:
                    vals[pay_k] = r[pay_k][:NOISE_HEX]
                else:
                    try:
                        key = flow_dir(r)
                    except ValueError:
                        key = None
                    if key is not None:
                        have = buf.get(key, 0)
                        if have >= EN.PAY_HEX:
                            vals[pay_k] = "."
                        else:
                            buf[key] = have + len(r[pay_k].replace(":", ""))
            fh.write(("1" if noisy else "0") + "\t" + "\t".join(vals[k].replace("\t", " ").replace("\n", " ")
                                                                for k in EN.FIELDS) + "\n")
            yield r
    os.replace(tmp, path)


def read_store(path: str, max_kept: int = 0):
    """Row dicts from a store file. max_kept > 0 stops after that many kept packets (train-time cap)."""
    kept = 0
    with gzip.open(path, "rt", newline="\n") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        assert head[0] == "#rows-v1", path
        cols = head[1:]
        for ln in fh:
            v = ln.rstrip("\n").split("\t")
            r = dict(zip(cols, v))
            r["_noise"] = r["_noise"] == "1"
            for k in PAY_KEYS:
                if r.get(k) == ".":
                    r[k] = "00"
            if not r["_noise"]:
                kept += 1
                if max_kept and kept > max_kept:
                    return
            yield r


# ---------------------------------------------------------------- edits
def _t(r) -> float:
    try:
        return float(r["frame.time_relative"] or 0)
    except ValueError:
        return 0.0


def drop(rows, p: float, rng: random.Random):
    for r in rows:
        if not r["_noise"] and rng.random() < p:
            continue
        yield r


def noise_readd(rows, ratio: float, rng: random.Random):
    for r in rows:
        if r["_noise"] and rng.random() < ratio:
            r = dict(r, _noise=False)
        yield r


def _paylen(r) -> int:
    p = r["tcp.payload"] or r["udp.payload"]
    return len(p.replace(":", "")) // 2


def pad(rows, max_bytes: int, rng: random.Random):
    for r in rows:
        k = "tcp.payload" if r["tcp.payload"] else "udp.payload" if r["udp.payload"] else ""
        if r["_noise"] or not k:
            yield r
            continue
        n = rng.randint(1, max_bytes)
        r = dict(r)
        r[k] = (r[k].replace(":", "") + rng.randbytes(n).hex())[:EN.PAY_HEX]
        r["frame.len"] = str(int(r["frame.len"] or 0) + n)
        if r["tcp.len"]:
            r["tcp.len"] = str(int(r["tcp.len"]) + n)
        yield r


def frag(rows, k: int):
    for r in rows:
        key = "tcp.payload" if r["tcp.payload"] else "udp.payload" if r["udp.payload"] else ""
        hexp = r[key].replace(":", "") if key else ""
        if r["_noise"] or not key or len(hexp) < 32:
            yield r
            continue
        nb = len(hexp) // 2
        hdr = max(0, int(r["frame.len"] or 0) - nb)
        cut = [round(i * nb / k) for i in range(k + 1)]
        t = _t(r)
        for i in range(k):
            f = dict(r)
            part = hexp[2 * cut[i]:2 * cut[i + 1]]
            f[key] = part
            f["frame.len"] = str(hdr + len(part) // 2)
            if r["tcp.len"]:
                f["tcp.len"] = str(len(part) // 2)
            f["frame.time_relative"] = f"{t + i * 1e-6:.6f}"
            if i:  # application fields belong to the first fragment only
                for c in ("dns.qry.name", "dns.qry.type", "dns.flags.response", "dns.flags.rcode", "dns.a",
                          "http.request.method", "http.request.uri", "http.host", "http.user_agent",
                          "http.response.code"):
                    f[c] = ""
            yield f


def jitter(rows, sec: float, rng: random.Random, window: int = 4096):
    heap, i = [], 0
    for r in rows:
        if not r["_noise"]:
            r = dict(r)
            r["frame.time_relative"] = f"{_t(r) + rng.uniform(0, sec):.6f}"
        heapq.heappush(heap, (_t(r), i, r))
        i += 1
        if len(heap) > window:
            yield heapq.heappop(heap)[2]
    while heap:
        yield heapq.heappop(heap)[2]


def _public_ip(rng: random.Random) -> str:
    while True:
        a = f"{rng.randint(1, 223)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
        x = ip_address(a)
        if not (x.is_private or x.is_multicast or x.is_reserved or x.is_loopback):
            return a


DUMMY_PORTS = [80, 443, 8080, 8443, 1883, 5555, 6667, 7547, 23, 53]


def _row(**kw) -> dict:
    r = {k: "" for k in EN.FIELDS}
    r.update(kw)
    r["_noise"] = False
    return r


def dummy_flow(rng: random.Random, t: float) -> list[dict]:
    ip = _public_ip(rng)
    port = rng.choice(DUMMY_PORTS) if rng.random() < 0.6 else rng.randint(1024, 65535)
    lport = rng.randint(32768, 60999)
    proto = "eth:ethertype:ip:tcp"

    def pk(dt, out, syn, ack, pay=b"", fin=False):
        src, dst = (GUEST, ip) if out else (ip, GUEST)
        sp, dp = (lport, port) if out else (port, lport)
        return _row(**{"ip.proto": "6", "frame.time_relative": f"{t + dt:.6f}", "frame.len": str(54 + len(pay)),
                              "ip.src": src, "ip.dst": dst, "tcp.srcport": str(sp), "tcp.dstport": str(dp),
                              "tcp.flags.syn": "1" if syn else "0", "tcp.flags.ack": "1" if ack else "0",
                              "tcp.flags.reset": "0", "tcp.flags.fin": "1" if fin else "0",
                              "tcp.len": str(len(pay)), "tcp.payload": pay.hex()[:EN.PAY_HEX],
                              "frame.protocols": proto + (":data" if pay else "")})
    out = [pk(0, True, True, False), pk(0.05, False, True, True), pk(0.06, True, False, True)]
    dt = 0.07
    for _ in range(rng.randint(1, 3)):
        out.append(pk(dt, True, False, True, rng.randbytes(rng.randint(8, 200))))
        out.append(pk(dt + 0.05, False, False, True, rng.randbytes(rng.randint(0, 120))))
        dt += rng.uniform(0.1, 5)
    out.append(pk(dt, True, False, True, fin=True))
    return out


def dummy(rows, k: int, rng: random.Random, t0: float, t1: float):
    fake = []
    for _ in range(k):
        fake += dummy_flow(rng, rng.uniform(t0, max(t0, t1)))
    fake.sort(key=_t)
    return heapq.merge(rows, fake, key=_t)


def time_crop(rows, a: float, b: float):
    for r in rows:
        if not r["_noise"]:
            t = _t(r)
            if t < a:
                continue
            if t > b:
                return
        yield r


def flow_subsample(rows, frac: float, rng: random.Random):
    salt = rng.getrandbits(32)
    keep: dict = {}
    for r in rows:
        if r["_noise"]:
            yield r
            continue
        try:
            key = flow_dir(r)[0]
        except ValueError:
            yield r
            continue
        k = keep.get(key)
        if k is None:
            k = keep[key] = (zlib.crc32(repr((salt,) + key).encode()) / 2**32) < frac
        if k:
            yield r


# ---------------------------------------------------------------- named variants (E8, E23)
VAR_RE = re.compile(r"^(n|t|drop|noise|pad|frag|jitter|dummy)(\d+(?:\.\d+)?)$")
EARLY = ["n1", "n3", "n5", "n10", "n20", "t5", "t10", "t30", "t60"]
EDITS = ["drop0.1", "drop0.3", "drop0.5", "noise0.1", "noise0.5", "noise1", "pad64", "pad256", "pad1024",
         "frag2", "frag4", "jitter0.5", "jitter2", "jitter10", "dummy1", "dummy5", "dummy20"]
VARIANTS = EARLY + EDITS


def variant(rows, name: str, rng: random.Random, t_first: float | None, t_last: float | None):
    """-> (row iterator, extract_rows kwargs) for one variant name."""
    m = VAR_RE.match(name)
    if not m:
        raise ValueError(f"bad variant {name!r}")
    kind, x = m.group(1), float(m.group(2))
    if kind == "n":
        return rows, {"max_packets": int(x)}
    if kind == "t":
        return rows, {"max_seconds": x}
    if kind == "drop":
        return drop(rows, x, rng), {}
    if kind == "noise":
        return noise_readd(rows, x, rng), {}
    if kind == "pad":
        return pad(rows, int(x), rng), {}
    if kind == "frag":
        return frag(rows, int(x)), {}
    if kind == "jitter":
        return jitter(rows, x, rng), {}
    if kind == "dummy":
        t0 = t_first or 0.0
        return dummy(rows, int(x), rng, t0, t_last if t_last is not None else t0 + 60), {}
    raise AssertionError(kind)
