"""T12 defences (E32): clean cost and the remaining adaptive ASR per defence. Reads docs/full/full/e31.json
(adv/agg.py --defences). Mean +- SD over 3 seed runs. ASR = G1 (D-ss evasion) of the adaptive attacker that knows
the defence (white box, exact re-score through the defended scorer)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import AGG_DOC, fmt, missing, table  # noqa: E402

ROWS = [("none", "none (E31 D-ss)"), ("D1", "D1 monotone item detector"), ("D1g", "D1g max over groups"),
        ("D2", "D2 robust rendering"), ("D1+D2", "D1 + D2"), ("D-ss v D1", "D-ss or D1 (monotone floor)"), ("mitigation", "mitigation encoder"),
        ("mitigation+D1", "mitigation encoder + D1")]


def c(d, k="mean", dd=3):
    return fmt(d.get("mean"), d.get("sd"), None, dd, d.get("n")) if d and d.get("mean") is not None else "–"


def main():
    f = AGG_DOC / "e31.json"
    if not f.exists():
        return missing("t12_defence", "docs/full/full/e31.json not built (adv/agg.py)")
    E = json.load(open(f))
    D = E.get("defences")
    if not D:
        return missing("t12_defence", "e31.json has no defence section (adv/agg.py --defences)")
    rows = []
    for key, lab in ROWS:
        cl = D["clean"].get(key) or {}
        if key == "none":
            at = E.get("attacks", {})
        elif key == "mitigation":
            at = (E.get("mitigation") or {}).get("attacks", {})
        else:
            at = D["attacks"].get(key, {})

        def asr(atk, b):
            return c(((at.get(atk) or {}).get("asr_g1") or {}).get(b) or {})
        rows.append([lab, c(cl.get("F1")), c(cl.get("AUROC")), c(cl.get("FPR_iotfw")), c(cl.get("F-ss")),
                     asr("A1", "64"), asr("A1", "256"), asr("A3", "64"), asr("A3", "256"), asr("Ar", "256")])
    note = ("Clean: S-rand v2 test, malware vs iotfw; F1 and FPR (iotfw test) at the cal threshold; F-ss = fam3 "
            "k-NN macro-F1. ASR G1 at 64 and 256 added tokens; the attacker knows the defence. D1g (max over the "
            "group embeddings) is not strictly monotone. Mitigation = the encoder trained with benign-item injection (E31).")
    table("t12_defence", ["defence", "D-ss F1", "AUROC", "FPR iotfw", "F-ss", "A1 @64", "A1 @256", "A3 @64",
                          "A3 @256", "Ar @256"], rows, "E32 defences: clean cost and adaptive attack success.", note,
          wide=True)


if __name__ == "__main__":
    main()
