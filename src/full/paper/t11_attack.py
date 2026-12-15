"""T11 adaptive attacker (E31): per attack, the success rate at the max budget (G1 detection evasion, G2 family
flip), median edits to success, mean tokens added, and the mitigation row. Reads docs/full/full/e31.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import AGG_DOC, fmt, missing, table  # noqa: E402

ATK = [("A0", "A0 token HotFlip (reference, not feasible)"), ("A1", "A1 add benign strings/symbols/imports"),
       ("A2", "A2 = A1 + render-budget padding"), ("A3", "A3 = A1 + header edits + strip"),
       ("A4", "A4 network dummy flows"), ("Ar", "Ar random items (baseline)")]


def cellms(c, d=3):
    return fmt(c.get("mean"), c.get("sd"), None, d, c.get("n")) if c and c.get("mean") is not None else "–"


def main():
    f = AGG_DOC / "e31.json"
    if not f.exists():
        return missing("t11_attack", "docs/full/full/e31.json not built (adv/agg.py)")
    E = json.load(open(f))
    at = E["attacks"]
    rows = []
    for aid, lab in ATK:
        d = at.get(aid)
        if not d:
            continue
        b = str(d["budget"])
        unit = "flows" if aid == "A4" else "tok"
        g1_64 = cellms((d["asr_g1"].get("64") or {})) if aid != "A4" else "–"
        g1 = cellms((d["asr_g1"].get(b) or {}))
        g2 = cellms((d["asr_g2"].get(b) or {}))
        if aid == "A4" and d.get("random_asr_g2"):
            g2 += f" (random {cellms(d['random_asr_g2'].get(b) or {})})"
        mt = cellms(d.get("median_tokens_g1") or {}, 0)
        tk = cellms(d.get("mean_tokens_added") or {}, 0)
        rows.append([lab, f"{b} {unit}", g1_64, g1, g2, mt, tk])
    if "mitigation" in E and E["mitigation"].get("attacks"):
        rows.append(["--"])
        for aid in ("A1", "A2", "A3"):
            d = E["mitigation"]["attacks"].get(aid)
            if d:
                b = str(d.get("budget") or max(int(k) for k in d["asr_g1"]))
                rows.append([f"mitigation vs {aid}", f"{b} tok", cellms(d["asr_g1"].get("64") or {}),
                             cellms(d["asr_g1"].get(b) or {}), cellms((d.get("asr_g2") or {}).get(b) or {}),
                             cellms(d.get("median_tokens_g1") or {}, 0), cellms(d.get("mean_tokens_added") or {}, 0)])
    D = E.get("defences") or {}
    for lab, A in (D.get("attacks") or {}).items():  # E32: the adaptive attacker against each defence
        if not A:
            continue
        rows.append(["--"])
        for aid in ("A1", "A2", "A3", "Ar"):
            d = A.get(aid)
            if d:
                b = str(d.get("budget") or max(int(k) for k in d["asr_g1"]))
                rows.append([f"{lab} vs {aid}", f"{b} tok", cellms(d["asr_g1"].get("64") or {}),
                             cellms(d["asr_g1"].get(b) or {}), cellms((d.get("asr_g2") or {}).get(b) or {}),
                             cellms(d.get("median_tokens_g1") or {}, 0), cellms(d.get("mean_tokens_added") or {}, 0)])
    note = ("Success at the max budget. G1 = D-ss scores the malware benign at the calibrated threshold; G2 = the "
            "fam3 k-NN gives the wrong family. Budget = tokens added to the static text (A4: dummy flows). Success is "
            "cumulative along the attack path. Median tokens = tokens added to the first G1 success (successful "
            "targets only). A0 appends single vocabulary tokens; it is weaker than adding whole benign items, so it "
            "is not an upper bound. ")
    if "adaptive_gain_g1" in E and E["adaptive_gain_g1"].get("gain") is not None:
        g = E["adaptive_gain_g1"]
        note += f"Adaptive gain (A1 - Ar, G1, budget {g['budget']}): {g['gain']:.3f}. "
    note += f"{E.get('n_runs', 0)} seed runs."
    table("t11_attack", ["attack", "budget", "ASR G1 @64 tok", "ASR G1", "ASR G2", "median tokens G1", "tokens added"], rows,
          "E31 white-box adaptive attacker: success rate and cost.", note)


if __name__ == "__main__":
    main()
