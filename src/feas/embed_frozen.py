"""Embed the static and network texts with the frozen jina-code-embeddings-0.5b (no LoRA).

Writes a new run dir runs/<YYYY-MM-DD-HHMM>-<name>/ in the same layout as train.py, so
evaluate.py treats the frozen model as one more run: config.json, split.json, meta.jsonl,
emb_static.npy + ids_static.json (one row per binary), emb_net.npy + ids_net.json (one row per run),
ntok_*.json (token counts after truncation), log.txt, done.json.

Run:  $PY src/feas/embed_frozen.py --data feats.jsonl --runs-dir $RUNS --name frozen-kv-s1024
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="JSONL in the data contract (see synth.py)")
    ap.add_argument("--runs-dir", default=os.environ.get("RUNS", "runs"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--prefix-set", default="jina", choices=sorted(M.PREFIXES))
    ap.add_argument("--pool", default="last", choices=("last", "mean"))
    ap.add_argument("--max-static", type=int, default=1024)
    ap.add_argument("--max-net", type=int, default=1024)
    ap.add_argument("--append-eos", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=32768, help="padded tokens per no-grad batch")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--views", default="both", choices=("both", "static", "net"),
                    help="embed one view only (Stage 2 per-group runs); evaluate.py needs both")
    a = ap.parse_args()
    import torch
    M.seed_all(a.seed)
    rows = M.load_jsonl(a.data)
    run = M.new_run_dir(a.runs_dir, a.name)
    log = M.Tee(os.path.join(run, "log.txt"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {"kind": "frozen", "args": vars(a), "model": M.MODEL, "revision": M.REVISION, "git": M.git_hash(),
           "seed": a.seed, "data": os.path.abspath(a.data), "n_rows": len(rows),
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    with open(os.path.join(run, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    M.write_split(rows, os.path.join(run, "split.json"))
    M.write_meta(rows, os.path.join(run, "meta.jsonl"))
    log(f"run {run}: {len(rows)} rows")
    t0 = time.time()
    tok = M.load_tokenizer()
    model = M.load_model(fp32=a.fp32, device=dev).eval()
    views = ("static", "net") if a.views == "both" else (a.views,)
    E = M.embed_views(model, tok, rows, dev, a.prefix_set, a.pool, a.max_static, a.max_net, a.append_eos,
                      max_tokens=a.max_tokens, views=views)
    M.save_views(run, E, views)
    dt = round(time.time() - t0, 1)
    log(" ".join(f"{v} {E['emb_' + v].shape}" for v in views) + f" in {dt} s")
    with open(os.path.join(run, "done.json"), "w") as f:
        json.dump({"runtime_s": dt, "views": list(views),
                   **{f"n_{v}": len(E[f"ids_{v}"]) for v in views}}, f, indent=1)
    print(run)


if __name__ == "__main__":
    main()
