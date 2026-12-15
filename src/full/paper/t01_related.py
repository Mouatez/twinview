"""T1 related work comparison: needs a literature review, not run data. Writes a skeleton with our row only and
logs the item as partial."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import missing, table  # noqa: E402


def main():
    header = ["work", "views", "IoT ISAs", "benign side", "open set", "time split", "cross-ISA", "cost", "code/data"]
    rows = [["(fill from the literature review)", "", "", "", "", "", "", "", ""],
            ["Ours", "static ELF + sandbox pcap, one space", "6 paired + m68k, sh4", "iotfw firmware ELF",
             "LOFO + msrc", "S-time, iotmal 2021-22", "LOAO (7)", "GPU, CPU, int8", "hashes, texts, scripts"]]
    table("t1_related", header, rows, wide=True, align="l" * len(header),
          caption="Related work comparison (skeleton: only our row is filled from the runs).")
    missing("T1 related work rows", "needs a literature review; no run data can fill it (skeleton with our row)")


if __name__ == "__main__":
    main()
