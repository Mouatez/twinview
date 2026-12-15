"""Behaviour tags per sandbox run from the P1 network JSON (plan §5e; E5 stage-level colouring).

    python -I src/full/behaviour.py      -> build/behaviour.csv + build/behaviour_report.json

Rules (all on kept packets, after the noise filter; a run can have several tags or none):
  scan        the guest opens TCP (or sends UDP) to >= 10 distinct remote IPs on one port
              (extract_network.SCAN_K; N2 `scan` is not empty). scan_ports lists the ports.
  telnet_bf   telnet brute force: the guest sends payload on a TCP flow to port 23 or 2323
              (N5 `telnet` has an "out" string; a payload needs an established session).
  c2_attempt  the guest opens a non-scan flow to a public IP that is not a public DNS resolver or the
              Mirai decoy 65.222.202.53 (campaigns.STOP_IP), on a port other than 53. A flow to port 23 or
              2323 counts only when the run contacts at most C2_TELNET_MAX_IPS (2) IPs on these ports
              (many Gafgyt C2 servers listen on 23; more IPs = brute-force victims).
  c2          c2_attempt, and the flow is established (SYN-ACK or payload) = C2 contact.
  ddos        flood: max_pps >= DDOS_PPS (100) kept packets in one second, and less than half of the kept
              packets go to scan ports (scan traffic is not a flood), and the run has >= DDOS_MIN (1000)
              kept packets.
  dns_only    the only kept traffic is DNS (protocol mix is dns), no other tag.
  idle        no kept packet.
Columns: stem, md5, run_id, corpus, n_kept, scan, telnet_bf, c2_attempt, c2, ddos, dns_only, idle,
scan_ports, c2_endpoints (<= 5, ip:port/proto), max_pps, scan_share.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feas.campaigns import STOP_IP  # noqa: E402
from full import paths as P  # noqa: E402

NET = P.WORK / "data/features/network"
DDOS_PPS = 100
DDOS_MIN = 1000
C2_TELNET_MAX_IPS = 2
TAGS = ["scan", "telnet_bf", "c2_attempt", "c2", "ddos", "dns_only", "idle"]


def tags(js: dict) -> dict:
    n2, n3, n4, n5, n6 = (js.get(g) or {} for g in ("N2", "N3", "N4", "N5", "N6"))
    kept = js.get("n_kept", 0)
    scan_ports = {f"{s['proto']}/{s['port']}" for s in n2.get("scan", [])}
    scan_share = sum(v for k, v in (n3.get("ports") or {}).items() if k in scan_ports)
    raw = n2.get("raw", [])
    tel_ips = {e["ip"] for e in raw if e["port"] in (23, 2323)}
    c2s = [e for e in raw if e["type"] == "public" and e["port"] != 53 and e["ip"] not in STOP_IP
           and (e["port"] not in (23, 2323) or len(tel_ips) <= C2_TELNET_MAX_IPS)]
    t = {
        "scan": bool(scan_ports),
        "telnet_bf": any(x.startswith("out ") for x in n5.get("telnet", [])),
        "c2_attempt": bool(c2s),
        "c2": any(e["est"] for e in c2s),
        "ddos": (n6.get("max_pps") or 0) >= DDOS_PPS and scan_share < 0.5 and kept >= DDOS_MIN,
        "idle": kept == 0,
    }
    protos = set((n3.get("protocols") or {}))
    t["dns_only"] = kept > 0 and protos <= {"dns"} and not any(t[k] for k in ("scan", "telnet_bf", "c2_attempt", "ddos"))
    return {**{k: int(v) for k, v in t.items()}, "scan_ports": " ".join(sorted(scan_ports)),
            "c2_endpoints": " ".join(f"{e['ip']}:{e['port']}/{e['proto']}" for e in c2s[:5]),
            "max_pps": n6.get("max_pps") or 0, "scan_share": round(scan_share, 3), "n_flows": n4.get("n_flows", 0)}


def main():
    idx = [r for r in csv.DictReader(open(P.BUILD / "network_index.csv")) if r["status"].endswith("ok")]
    out = []
    for r in idx:
        js = json.load(open(NET / f"{r['stem']}.json"))
        out.append({"stem": r["stem"], "md5": r["md5"], "run_id": r["run_id"], "corpus": r["corpus"],
                    "n_kept": js.get("n_kept", 0), **tags(js)})
    cols = ["stem", "md5", "run_id", "corpus", "n_kept"] + TAGS + ["scan_ports", "c2_endpoints", "max_pps",
                                                                  "scan_share", "n_flows"]
    dst = P.BUILD / "behaviour.csv"
    with open(str(dst) + ".part", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(out)
    os.replace(str(dst) + ".part", dst)
    act = [x for x in out if x["n_kept"] >= 10]
    rep = {"runs": len(out), "active_runs": len(act),
           "tags_all": {k: sum(x[k] for x in out) for k in TAGS},
           "tags_active": {k: sum(x[k] for x in act) for k in TAGS},
           "combos_active": Counter("+".join(k for k in TAGS if x[k]) or "none" for x in act).most_common(15),
           "top_scan_ports": Counter(p for x in out for p in x["scan_ports"].split()).most_common(10),
           "rules": {"DDOS_PPS": DDOS_PPS, "DDOS_MIN": DDOS_MIN, "SCAN_K": 10,
                     "C2_TELNET_MAX_IPS": C2_TELNET_MAX_IPS}}
    json.dump(rep, open(P.BUILD / "behaviour_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
