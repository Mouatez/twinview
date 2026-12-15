"""Stage the model repo: LoRA adapters and baseline models of every run, with the run config, sanitized.

    python3 -I release/stage_models.py --patterns <private file> --release-v2 <dir> --addon <dir> --out <model dir> \
        [--override <dir>]

Layout:
  adapters/<group>/<run dir>/{adapter_config.json, adapter_model.safetensors, config.json}
  baselines/<group>/<run dir>/{models/*.joblib|*.pt, model.pt, config.json}
  runs_index.csv: run dir, kind, group, experiment, paper item, split, seed, files, description
Groups and run names are the same as in the dataset tars (release/pack_outputs.py).
adapter_config.json: base_model_name_or_path is set to the Hub id when it holds a local path.
Binary files are scanned (release/sanitize.py); a file with a leak-pattern hit stops the script.
--override: dir with fixed copies at runs/<run>/<file> (re-saved pickles without private paths).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_outputs import classify, split_seed  # noqa: E402
from sanitize import Rules, expand, is_text  # noqa: E402

BASE = "jinaai/jina-code-embeddings-0.5b"
REV = "4db235132dafbe56a8b9c5f59b59795ecf58a4a7"


def runs(r2: Path, ad: Path):
    for d in sorted((r2 / "runs").iterdir()):
        yield d
    for sub in ("e30", "e32"):
        for d in sorted((ad / "runs" / sub).iterdir()):
            yield d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patterns", required=True)
    ap.add_argument("--release-v2", type=Path, required=True)
    ap.add_argument("--addon", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--override", type=Path)
    a = ap.parse_args()
    rules = Rules(a.patterns)
    rows, n = [], 0

    def scan(p: Path, b: bytes):
        for lab, piece in expand(str(p), b):
            h = rules.scan_bytes(piece, binary=not is_text(piece))
            if h:
                raise SystemExit(f"leak-pattern hit {sorted(h)} in {p.name} ({lab.split('::')[-1]})")

    def put(src: Path, dst: Path, text: bool):
        nonlocal n
        b = src.read_bytes()
        if text:
            b = rules.text(b.decode("utf-8")).encode("utf-8")
        scan(src, b)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b)
        os.chmod(dst, 0o644)
        n += 1

    for d in runs(a.release_v2, a.addon):
        ad = d / "adapter"
        mods = sorted((d / "models").glob("*")) if (d / "models").is_dir() else []
        mods = [m for m in mods if m.suffix in (".joblib", ".pt")]
        top = sorted(p for p in d.glob("*.pt"))
        if not (ad / "adapter_model.safetensors").exists() and not mods and not top:
            continue
        g, e, item, desc = classify(d.name)
        sp, seed = split_seed(d.name)
        files = []
        if (ad / "adapter_model.safetensors").exists():
            base = a.out / "adapters" / g / d.name
            cfg = json.loads((ad / "adapter_config.json").read_text())
            if cfg.get("base_model_name_or_path") != BASE:
                cfg["base_model_name_or_path"], cfg["revision"] = BASE, REV
            (base).mkdir(parents=True, exist_ok=True)
            (base / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
            os.chmod(base / "adapter_config.json", 0o644)
            put(ad / "adapter_model.safetensors", base / "adapter_model.safetensors", False)
            put(d / "config.json", base / "config.json", True)
            files = ["adapter_config.json", "adapter_model.safetensors", "config.json"]
            rows.append([d.name, "lora-adapter", g, e, item, sp, seed, f"adapters/{g}/{d.name}/", desc])
        if mods or top:
            base = a.out / "baselines" / g / d.name
            for m in mods:
                put(m, base / "models" / m.name, False)
            for t in top:
                ov = a.override / "runs" / d.name / t.name if a.override else None
                put(ov if ov and ov.exists() else t, base / t.name, False)
            put(d / "config.json", base / "config.json", True)
            kind = "baseline-models" if mods else "hashed-mlp-encoder"
            rows.append([d.name, kind, g, e, item, sp, seed, f"baselines/{g}/{d.name}/", desc])
    with open(a.out / "runs_index.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["run_dir", "kind", "group", "experiment", "paper_item", "split", "seed", "path", "description"])
        w.writerows(sorted(rows, key=lambda r: (r[1], r[2], r[0])))
    os.chmod(a.out / "runs_index.csv", 0o644)
    print(json.dumps({"files": n, "runs": len(rows),
                      "kinds": {k: sum(1 for r in rows if r[1] == k) for k in {r[1] for r in rows}}}))


if __name__ == "__main__":
    main()
