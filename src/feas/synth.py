"""Synthetic JSONL in the train/embed data contract (for tests only; no real samples).

One row per (binary, run) for the paired corpus; one row per binary for static_only and benign.
Fields: id, md5, sha256, corpus (paired|static_only|benign), split (train|val|test), arch, family,
weak_family, campaign, run_id, static_text, net_text (null if none), upx, active, source.

--link random: static and network tokens of a binary are independent (the model must memorize:
a pure overfit test). --link shared: the network text repeats the C2 address of the static text.
Run:  python src/feas/synth.py --out synth.jsonl --paired 64 --static-only 64 --benign 64
"""
import argparse
import hashlib
import json
import random

ARCHS = ["mips", "arm", "x86", "powerpc", "x86_64"]
FAMS = ["mirai", "gafgyt", "tsunami"]


def h(s, n):
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--paired", type=int, default=64)
    ap.add_argument("--static-only", type=int, default=64)
    ap.add_argument("--benign", type=int, default=64)
    ap.add_argument("--multi-run", type=float, default=0.3, help="share of paired binaries with 2 runs")
    ap.add_argument("--link", choices=("random", "shared"), default="random")
    ap.add_argument("--all-train", action="store_true", help="put every binary in the train split")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    def split():
        if a.all_train:
            return "train"
        x = rng.random()
        return "train" if x < 0.7 else ("val" if x < 0.85 else "test")

    def words(k):
        return " ".join(h(str(rng.random()), 8) for _ in range(k))

    rows = []
    for corpus, n in (("paired", a.paired), ("static_only", a.static_only), ("benign", a.benign)):
        for i in range(n):
            sha = h(f"{corpus}{i}{a.seed}", 64)
            md5 = sha[:32]
            arch = rng.choice(ARCHS)
            fam = None if corpus == "benign" else rng.choices(FAMS, weights=[6, 3, 1])[0]
            c2 = f"{rng.randint(1, 223)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
            upx = rng.random() < 0.2
            stat = (f"arch: {arch}\nupx: {upx}\nstrings: {words(6)}\n"
                    + (f"family_marker: {fam}_{h(fam, 4)}\nc2: {c2}\n" if fam else "toolchain: buildroot\n"))
            sp = split()
            base = {"md5": md5, "sha256": sha, "corpus": corpus, "split": sp, "arch": arch,
                    "family": fam if corpus == "static_only" else None,
                    "weak_family": fam if corpus == "paired" else None,
                    "campaign": (f"camp{rng.randint(0, 5)}" if corpus == "paired" else None),
                    "static_text": stat, "upx": upx,
                    "source": {"paired": "pcapset", "static_only": "setC"}.get(corpus) or rng.choice(
                        ["bg14k", "iotben", "iotfw"])}
            if corpus != "paired":
                rows.append(dict(base, id=sha, run_id=None, net_text=None, active=None))
                continue
            nrun = 2 if rng.random() < a.multi_run else 1
            for r in range(nrun):
                active = rng.random() < 0.75
                if a.link == "shared":
                    net = f"dns: debian\ndst: {c2}:23\nscan: {rng.randint(10, 500)} ips port 23\n" if active \
                        else "dns: debian\nno traffic\n"
                else:
                    net = f"flows: {words(5)}\nactive: {active}\n"
                rows.append(dict(base, id=f"{md5}_{r}", run_id=r, net_text=net, active=active))
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
