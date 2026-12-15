"""Sandbox-noise filter for the IoT malware pcaps (QEMU user-mode network, "slirp").

The rule set was derived from 300 random pcaps with 1-99 packets (list:
data/subset/noise_derivation_pcaps.txt). After the rules below, 299 of these 300 pcaps have 0 packets left; the last one
has a real DNS query (botnethosts.pw). Every packet that matches one rule is noise:

  R1 arp        ARP (eth type 0x0806). Guest 10.0.2.15 resolves the slirp gateway/DNS MACs.
  R2 v6-local   ICMPv6 (router/neighbour solicitation, MLDv2 report) with a link-local, unspecified
                or multicast address. The sandbox has no IPv6 route.
  R3 dhcp       UDP 67/68 (DHCP discover/offer/request/ack with the slirp DHCP server 10.0.2.2).
  R4 ssh-ctl    TCP between guest 10.0.2.15:22 and host 10.0.2.2 (sandbox control session:
                OpenSSH client on the host side, sshd on the guest).
  R5 dns-self   DNS (UDP/TCP 53) between the guest and a resolver (mostly slirp 10.0.2.3) where the query
                name is the guest hostname `debian-<arch>` (amd64, armel, i386, mips, mipsel, powerpc;
                these names leak the ISA and endianness) or a reverse name of 10.0.2.0/24
                (`<n>.2.0.10.in-addr.arpa`, sshd looks up its peer).
  R6 empty      frames without any IP/IPv6/ARP layer (none seen; kept for robustness).

`HOST_RE` also scrubs `debian-<arch>` from any text that survives the filter (payload snippets).

CLI (reads the pcap zip in place, one member at a time, never extracts it):
    python -I src/feas/noise.py scan --zip <pcap zip> --out data/subset/pcap_activity.csv --jobs 30
writes one row per pcap: filename, md5, packets, noise, kept, kept_out (guest-sent kept packets),
kept_dns, kept_tcp_syn, kept_hosts.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

GUEST, GW, DNS_SRV = "10.0.2.15", "10.0.2.2", "10.0.2.3"
HOST_RE = re.compile(r"debian-(?:amd64|armel|armhf|arm64|i386|mips64el|mipsel|mips|powerpc|ppc64el|[a-z0-9_]+)", re.I)
REV_SLIRP_RE = re.compile(r"^\d+\.2\.0\.10\.in-addr\.arpa\.?$", re.I)
# minimum tshark fields the filter needs; extract_network.py uses a superset
FIELDS = ["frame.protocols", "ip.src", "ip.dst", "ipv6.src", "ipv6.dst", "tcp.srcport", "tcp.dstport",
          "udp.srcport", "udp.dstport", "dns.qry.name", "tcp.flags.syn", "tcp.flags.ack"]
RULES = ["arp", "v6-local", "dhcp", "ssh-ctl", "dns-self", "empty"]


def _v6_local(a: str) -> bool:
    a = a.lower()
    return a in ("", "::") or a.startswith("fe80:") or a.startswith("ff0")


def noise_rule(r: dict) -> str | None:
    """Return the name of the first rule that marks this packet as noise, or None (= kept)."""
    protos = r.get("frame.protocols", "").split(":")
    if "arp" in protos:
        return "arp"
    if "icmpv6" in protos and (_v6_local(r.get("ipv6.src", "")) or _v6_local(r.get("ipv6.dst", ""))):
        return "v6-local"
    if "ip" not in protos and "ipv6" not in protos:
        return "empty"
    sp = r.get("udp.srcport") or r.get("tcp.srcport") or ""
    dp = r.get("udp.dstport") or r.get("tcp.dstport") or ""
    if r.get("udp.srcport") and {sp, dp} & {"67", "68"}:
        return "dhcp"
    ends = {r.get("ip.src", ""), r.get("ip.dst", "")}
    if r.get("tcp.srcport") and ends == {GUEST, GW} and "22" in (sp, dp):
        return "ssh-ctl"
    if "53" in (sp, dp) and GUEST in ends:  # any resolver: a few runs ask 8.8.8.8 for the hostname
        q = (r.get("dns.qry.name") or "").split(",")[0].rstrip(".")
        if q and (HOST_RE.fullmatch(q.split(".")[0]) or REV_SLIRP_RE.match(q)):
            return "dns-self"
    return None


def is_noise(r: dict) -> bool:
    return noise_rule(r) is not None


def scrub(s: str) -> str:
    return HOST_RE.sub("<host>", s)


def tshark_rows(data: bytes, fields: list[str], timeout: int = 900) -> list[dict]:
    """Run tshark on pcap bytes (stdin) and return one dict per packet. First occurrence per field."""
    cmd = ["tshark", "-r", "-", "-n", "-T", "fields", "-E", "separator=\t", "-E", "occurrence=f",
           "-E", "quote=n"]
    for f in fields:
        cmd += ["-e", f]
    p = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout)
    out = p.stdout.decode("utf-8", "replace")
    rows = []
    for ln in out.split("\n"):
        if not ln:
            continue
        v = ln.split("\t")
        rows.append(dict(zip(fields, v + [""] * (len(fields) - len(v)))))
    return rows


def summarize(rows: list[dict]) -> dict:
    kept = [r for r in rows if not is_noise(r)]
    return {
        "packets": len(rows), "noise": len(rows) - len(kept), "kept": len(kept),
        "kept_out": sum(r.get("ip.src") == GUEST for r in kept),
        "kept_dns": sum("dns" in r.get("frame.protocols", "") for r in kept),
        "kept_tcp_syn": sum(r.get("tcp.flags.syn") in ("1", "True") and r.get("tcp.flags.ack") in ("0", "False")
                            for r in kept),
        "kept_hosts": len({r.get("ip.dst") for r in kept if r.get("ip.src") == GUEST}),
    }


_Z: dict = {}


def _scan_one(args):
    zpath, member = args
    if "z" not in _Z:
        _Z["z"] = zipfile.ZipFile(zpath)
    name = member.rsplit("/", 1)[-1]
    md5 = name.split("_", 1)[0]
    try:
        rows = tshark_rows(_Z["z"].read(member), FIELDS)
        return {"filename": name, "md5": md5, **summarize(rows), "error": ""}
    except Exception as exc:  # noqa: BLE001  (one bad pcap must not stop the scan)
        return {"filename": name, "md5": md5, "error": f"{type(exc).__name__}"[:60]}


def cmd_scan(a):
    z = zipfile.ZipFile(a.zip)
    members = [m for m in z.namelist() if "/pcaps/" in m and m.endswith(".pcap")]
    if a.list:
        want = set(open(a.list).read().split())
        members = [m for m in members if m.rsplit("/", 1)[-1] in want]
    cols = ["filename", "md5", "packets", "noise", "kept", "kept_out", "kept_dns", "kept_tcp_syn",
            "kept_hosts", "error"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as fh, ProcessPoolExecutor(a.jobs) as ex:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        for i, row in enumerate(ex.map(_scan_one, [(a.zip, m) for m in members], chunksize=4)):
            w.writerow(row)
            if i % 1000 == 0:
                print(f"{i}/{len(members)}", file=sys.stderr, flush=True)


def cmd_rules(a):
    """Per-rule packet counts for pcaps in a directory (used to derive and check the rule set)."""
    from collections import Counter
    c, left = Counter(), Counter()
    files = sorted(os.listdir(a.dir))
    for f in files:
        rows = tshark_rows(open(os.path.join(a.dir, f), "rb").read(), FIELDS)
        n = 0
        for r in rows:
            k = noise_rule(r)
            c[k or "kept"] += 1
            if k is None:
                n += 1
                left[(r.get("frame.protocols", "").split(":")[-1], r.get("ip.dst", ""), r.get("dns.qry.name", ""))] += 1
        c["pcaps_with_kept"] += n > 0
    print(dict(c), f"pcaps={len(files)}")
    for k, v in left.most_common(a.top):
        print(v, k)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--zip", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--list", help="file with pcap basenames to scan (default: all)")
    s.add_argument("--jobs", type=int, default=16)
    r = sub.add_parser("rules")
    r.add_argument("--dir", required=True)
    r.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    {"scan": cmd_scan, "rules": cmd_rules}[a.cmd](a)


if __name__ == "__main__":
    main()
