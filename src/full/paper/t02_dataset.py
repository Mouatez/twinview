"""T2 dataset statistics: corpora, units per split part (S-rand v2 set), ISAs, families. Sources:
data/build/manifest.csv and data/full/set_srand_counts.json-free counts from the main run units.jsonl."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import SRAND, fam3, manifest, rp, table, units  # noqa: E402


def main():
    man = manifest().values()
    corp = Counter(r["corpus"] for r in man)
    pair = [r for r in man if r["corpus"] == "paired"]
    act = Counter(r["activity"] for r in pair)
    vt = Counter(r["vt_known"] == "1" for r in pair)
    fam = Counter(fam3(r["family"]) for r in pair if r["vt_known"] == "1")
    runs = sum(int(r["n_runs"] or 0) for r in pair)
    U = units(rp(SRAND[0])).values()
    part = Counter((u.get("corpus", "run") if u["view"] == "static" else "runs", u["part"]) for u in U)
    rows = [["paired malware (pcap v2)", f"{corp['paired']:,} binaries, {runs:,} runs",
             f"active {act.get('active', 0):,}, noise-only {act.get('noise', 0):,}, low {act.get('low', 0):,}; "
             f"VT known {vt[True]:,}, unknown {vt[False]:,}; gafgyt {fam['gafgyt']:,}, mirai {fam['mirai']:,}, "
             f"tsunami {fam['tsunami']:,}, other {fam['other']:,}, none {fam['none']:,}"],
            ["iotmal (static malware)", f"{corp['iotmal']:,}", "seen pool 2019-22 + unseen pool; mostly mirai"],
            ["msrc (built from source)", f"{corp['msrc']:,}", "6 families, 7 ISAs, 4 opt levels"],
            ["iotfw benign (exec pool)", f"{corp['iotfw']:,}", "3 660 firmware images, 363 image groups"],
            ["mollvm / iotobf", f"{corp['mollvm']:,} / {corp['iotobf']:,}", "obfuscation test only"],
            ["iotmalx packed/unpacked", f"{corp['iotmalx_packed']:,} pairs", "packing test only"],
            ["--"]]
    for c in ("paired", "iotmal", "msrc", "iotfw", "runs"):
        rows.append([f"S-rand v2 set: {c}", " / ".join(f"{part.get((c, p), 0):,}" for p in ("train", "val", "test")),
                     "train / val / test" + (" (msrc: train only in training; val+test for E16)" if c == "msrc" else "")])
    table("t2_dataset", ["corpus / part", "units", "content"], rows, wide=True, align="lll",
          caption="Dataset statistics (manifest of the full build and the S-rand v2 unit set).")


if __name__ == "__main__":
    main()
