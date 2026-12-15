"""C2 campaign labels for the paired set: connected components of binaries that share a C2 IP or domain.

Keys per binary (union over its runs, from extract_network.py output):
  ip:<a.b.c.d>   remote IPv4 of an outbound TCP/UDP endpoint that is not on a scan port (N2 `raw`),
                 public address only, not port 53, not port 23/2323 (telnet brute-force victims),
                 not a public DNS resolver (STOP_IP)
  dom:<name>     queried DNS name (N1), not in STOP_DOM and not a reverse (in-addr.arpa) name
A key seen in more than MAX_DF binaries is dropped (it links unrelated samples; listed in the
report). Binaries with no key get campaign "none".

    python -I src/feas/campaigns.py --manifest data/subset/manifest.csv --features data/features/network \
        --out data/subset/campaigns.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict

# 65.222.202.53:80 is FAKE_CNC_ADDR in the leaked Mirai source (a decoy every unmodified build contacts):
# it marks the Mirai code base, not a campaign.
STOP_IP = {"65.222.202.53", "8.8.8.8", "8.8.4.4", "1.1.1.1", "1.0.0.1", "9.9.9.9", "208.67.222.222", "208.67.220.220",
           "64.6.64.6", "64.6.65.6", "4.2.2.1", "4.2.2.2", "185.228.168.9", "176.103.130.130"}
STOP_DOM = ("google.com", "googleapis.com", "gstatic.com", "cloudflare.com", "akamai", "microsoft.com",
            "ntp.org", "debian.org", "ubuntu.com", "amazonaws.com", "msftncsi.com",
            # BitTorrent DHT bootstrap nodes (P2P bots): shared by unrelated samples
            "utorrent.com", "bittorrent.com", "transmissionbt.com")
RE_NAME = re.compile(r"^(?:[a-z0-9_](?:[a-z0-9_-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{1,62}$")
MAX_DF = 0.10


def keys_of(js: dict) -> set[str]:
    k = set()
    for e in (js.get("N2") or {}).get("raw", []):
        if e["type"] != "public" or e["port"] in (53, 23, 2323) or e["ip"] in STOP_IP:
            continue
        k.add("ip:" + e["ip"])
    for name, _ in (js.get("N1") or {}).get("queries", []):
        if not RE_NAME.match(name or "") or name.endswith("in-addr.arpa") or any(name == s or name.endswith("." + s) for s in STOP_DOM):
            continue
        k.add("dom:" + name)
    return k


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.manifest)) if r["corpus"] == "paired"]
    bkeys = {}
    for r in rows:
        ks = set()
        for run in filter(None, r["runs"].split(";")):
            p = os.path.join(a.features, f"{r['hash']}_{run}.json")
            if os.path.exists(p):
                ks |= keys_of(json.load(open(p)))
        bkeys[r["hash"]] = ks
    df = Counter(k for ks in bkeys.values() for k in ks)
    limit = max(5, int(MAX_DF * len(rows)))
    dropped = {k: n for k, n in df.items() if n > limit}
    uf = UF()
    by_key = defaultdict(list)
    for h, ks in bkeys.items():
        uf.find(h)
        for k in ks - dropped.keys():
            by_key[k].append(h)
    for hs in by_key.values():
        for h in hs[1:]:
            uf.union(hs[0], h)
    comp = defaultdict(list)
    for h, ks in bkeys.items():
        if ks - dropped.keys():
            comp[uf.find(h)].append(h)
    # stable ids: largest component first
    order = sorted(comp.values(), key=lambda hs: (-len(hs), min(hs)))
    cid = {h: f"c{i:04d}" for i, hs in enumerate(order) for h in hs}
    size = {h: len(hs) for hs in order for h in hs}
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["hash", "split", "activity", "campaign", "campaign_size", "n_keys", "keys"])
        for r in rows:
            h = r["hash"]
            ks = sorted(bkeys[h] - dropped.keys())
            w.writerow([h, r["split"], r["activity"], cid.get(h, "none"), size.get(h, 0), len(ks), " ".join(ks[:20])])
    sizes = Counter(len(hs) for hs in order)
    rep = {"binaries": len(rows), "with_keys": sum(1 for ks in bkeys.values() if ks - dropped.keys()),
           "campaigns": len(order), "multi_member_campaigns": sum(1 for hs in order if len(hs) > 1),
           "binaries_in_multi": sum(len(hs) for hs in order if len(hs) > 1),
           "largest": [len(hs) for hs in order[:10]], "size_hist": dict(sorted(sizes.items())),
           "df_limit": limit, "dropped_keys": dict(sorted(dropped.items(), key=lambda x: -x[1])),
           "top_keys": df.most_common(25),
           "by_activity": Counter(f"{r['activity']}/{'yes' if cid.get(r['hash']) else 'none'}" for r in rows)}
    json.dump(rep, open(os.path.splitext(a.out)[0] + "_report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "top_keys"}, indent=1))


if __name__ == "__main__":
    main()
