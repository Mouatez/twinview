"""E28 cost of a train_xv.py encoder: ms per sample, throughput, peak memory, model size; GPU, CPU fp32, CPU int8.

    source scripts/env.sh; export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
    CUDA_VISIBLE_DEVICES=<free gpu> $PY -I src/full/cost.py <run dir> [--modes gpu,cpu,cpu4,int8,int8x4]
        [--n-gpu 512] [--n-cpu 64] [--n-lat 32] [--cpu-threads 32] [--seed 0]

Texts: base texts (k = 0) of the run's views dir, test part, n static units + n runs (seeded sample); the
prefix and max_len of the run. No text rendering here: the feature cost comes from the P1 timings below.
Modes (each in its own subprocess, so the peak memory of one mode is not mixed with another):
  gpu     fp16 weights + autocast, PEFT adapter (as train_xv.py)          (needs a GPU)
  cpu     fp32, adapter merged, --cpu-threads threads
  cpu4    fp32, adapter merged, 4 threads, CPU affinity = 4 cores (sched_setaffinity, like taskset -c 0-3)
  int8    torch dynamic quantization (torch.ao.quantization.quantize_dynamic, nn.Linear -> qint8) of the merged
          fp32 model, --cpu-threads threads
  int8x4  int8 on 4 cores
  int8a   int8 of the attention projections only (q, k, v, o), MLP in fp32; int8ax4 on 4 cores
          (test on the dry run: int8 of all Linear layers gives cosine 0.78-0.82 to fp32, attention-only 0.99)
Per mode and view: latency (batch size 1, ms per sample: median, p90 over --n-lat texts), throughput (length
batches of embed_ids, samples per second over n texts), mean tokens, peak memory (GPU: max_memory_allocated;
CPU: peak RSS of the subprocess), load seconds. int8 quality: cosine of int8 vs cpu fp32 embeddings on the same
texts. Model size: base parameters, LoRA parameters, adapter file bytes, fp16 / fp32 / int8 state-dict bytes.
Feature cost (from the P1 files, no re-run): static extractor `_time_ms` (data/features/static/<sha>.json),
bridge `ms` (data/study/bridge/<sha>.json), network extractor `_time_ms` (data/features/network/<stem>.json).
Output (new dir, never reused): <run>/cost[-2, ...]/ config.json, texts.json (unit ids), mode_<m>.json,
emb_<m>_<view>.npy (the --n-lat latency texts), summary.json, log.txt.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import resource
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "feas"))
from full import paths as P  # noqa: E402

MODES = ("gpu", "cpu", "cpu4", "int8", "int8x4", "int8a", "int8ax4")


def quantize(model, attn_only: bool):
    """torch dynamic int8 quantization (qint8 weights, dynamic activations) of nn.Linear: all of them, or only
    the attention projections (attn_only; the MLP layers carry activation outliers, see summary int8_vs_fp32)."""
    import torch
    if not attn_only:
        return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    names = {n for n, x in model.named_modules() if isinstance(x, torch.nn.Linear) and "self_attn" in n}
    return torch.ao.quantization.quantize_dynamic(model, {n: torch.ao.quantization.default_dynamic_qconfig
                                                          for n in names}, dtype=torch.qint8)


def git_hash() -> str:
    root = Path(__file__).resolve().parents[2]
    try:
        h = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=10).stdout.strip()
        if h:
            return h
    except (OSError, subprocess.SubprocessError):
        pass
    p = root / "GIT_COMMIT"
    return p.read_text().strip() if p.exists() else "unknown"


def pick_texts(run: Path, n: int, seed: int) -> dict:
    cfg = json.load(open(run / "config.json"))
    U = [json.loads(x) for x in open(run / "units.jsonl")]
    rng = random.Random(seed)
    out = {}
    for view in ("static", "network"):
        ids = sorted(u["unit"] for u in U if u["view"] == view and u["part"] == "test")
        out[view] = sorted(rng.sample(ids, min(n, len(ids))))
    want = {(v, u) for v, us in out.items() for u in us}
    T = {}
    with gzip.open(Path(cfg["views"]) / "texts.jsonl.gz", "rt") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r["k"] == 0 and (r["view"], r["unit"]) in want:
                T[(r["view"], r["unit"])] = r["text"]
    return {v: [(u, T[(v, u)]) for u in us if (v, u) in T] for v, us in out.items()}


def worker(a):
    """One mode in this process -> mode_<m>.json + emb_<m>_<view>.npy."""
    import numpy as np
    import torch
    import model as M
    from full.xembed import load_encoder
    d = Path(a.out)
    m = a.worker
    threads = 4 if m.endswith("4") else a.cpu_threads
    if m != "gpu":
        os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:threads]))
        torch.set_num_threads(threads)
    dev = torch.device("cuda" if m == "gpu" else "cpu")
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t = time.time()
    model, tok, ra, _ = load_encoder(Path(a.run), dev, merge=m != "gpu")
    if m.startswith("int8"):
        model = quantize(model, m.startswith("int8a"))
    load_s = time.time() - t
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    pre = M.PREFIXES[ra.get("prefix_set", "jina")]
    texts = json.load(open(d / "texts.json"))
    n = a.n_gpu if m == "gpu" else a.n_cpu
    res = {"mode": m, "threads": threads if m != "gpu" else None, "load_s": round(load_s, 2), "views": {},
           "device": torch.cuda.get_device_name(dev) if m == "gpu" else os.uname().machine,
           "torch": torch.__version__}
    fp16 = m == "gpu"
    for view, key in (("static", "static"), ("network", "net")):
        T = texts[view]
        ids = M.tokenize(tok, [pre["static" if view == "static" else "net"] + x for _, x in T], ra["max_len"])
        lat_ids = ids[: a.n_lat]
        M.embed_ids(model, tok, lat_ids[:2], dev, ra.get("pool", "mean"), fp16=fp16)  # warm-up
        lat, E = [], []
        for x in lat_ids:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            E.append(M.embed_ids(model, tok, [x], dev, ra.get("pool", "mean"), fp16=fp16)[0])
            if dev.type == "cuda":
                torch.cuda.synchronize()
            lat.append(1000 * (time.perf_counter() - t1))
        np.save(d / f"emb_{m}_{key}.npy", np.stack(E))
        tp_ids = ids[:n]
        t1 = time.perf_counter()
        M.embed_ids(model, tok, tp_ids, dev, ra.get("pool", "mean"), max_tokens=a.max_tokens if m == "gpu" else 4096,
                    fp16=fp16)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t1
        res["views"][view] = {"n_lat": len(lat_ids), "lat_ms_median": round(float(np.median(lat)), 2),
                              "lat_ms_p90": round(float(np.quantile(lat, .9)), 2),
                              "n_tp": len(tp_ids), "throughput_per_s": round(len(tp_ids) / dt, 3),
                              "ms_per_sample_batched": round(1000 * dt / max(1, len(tp_ids)), 2),
                              "tokens_mean": round(float(np.mean([len(x) for x in tp_ids])), 1)}
    res["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 3) if dev.type == "cuda" else None
    res["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 3)
    res["rss_before_load_gb"] = round(rss0 / 2 ** 20, 3)
    json.dump(res, open(d / f"mode_{m}.json", "w"), indent=1)
    print(json.dumps(res))


def model_size(run: Path, d: Path) -> dict:
    import torch
    from full.xembed import load_encoder
    torch.set_num_threads(8)
    model, _, _, _ = load_encoder(run, torch.device("cpu"), merge=False)
    lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    base = sum(p.numel() for n, p in model.named_parameters() if "lora_" not in n)
    model = model.merge_and_unload().float()
    out = {"params_base": base, "params_lora": lora, "bytes_fp32": base * 4, "bytes_fp16": base * 2,
           "adapter_file_bytes": sum(f.stat().st_size for f in (run / "adapter").glob("*")) if (run / "adapter").exists() else 0}
    tmp = d / "int8_state.pt"
    for key, attn in (("bytes_int8_state_dict", False), ("bytes_int8a_state_dict", True)):
        import copy
        torch.save(quantize(copy.deepcopy(model), attn).state_dict(), tmp)
        out[key] = tmp.stat().st_size
        tmp.unlink()
    return out


def feature_cost(texts: dict) -> dict:
    import numpy as np
    W = P.WORK / "data"
    st, br, nt = [], [], []
    for u, _ in texts["static"]:
        try:
            st.append(sum((json.load(open(W / "features/static" / f"{u}.json")).get("_time_ms") or {}).values()))
        except (OSError, ValueError):
            pass
        try:
            br.append(json.load(open(W / "study/bridge" / f"{u}.json")).get("ms") or 0)
        except (OSError, ValueError):
            pass
    for u, _ in texts["network"]:
        try:
            nt.append(sum((json.load(open(W / "features/network" / f"{u}.json")).get("_time_ms") or {}).values()))
        except (OSError, ValueError):
            pass
    q = lambda x: {"n": len(x), "median_ms": round(float(np.median(x)), 2), "p90_ms": round(float(np.quantile(x, .9)), 2),  # noqa: E731
                   "mean_ms": round(float(np.mean(x)), 2)} if x else None
    return {"static_extract": q(st), "bridge": q(br), "network_extract": q(nt),
            "note": "P1 timings stored with the features (one CPU core per sample); network = tshark parse + groups"}


def host_load() -> dict:
    """Host load at a time point: load average, CPU count, GPU memory and use (nvidia-smi), for the E28 record."""
    out = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "loadavg": [round(x, 2) for x in os.getloadavg()],
           "cpu_count": os.cpu_count()}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout
        out["gpus"] = [[int(x) for x in ln.split(",")] for ln in q.strip().splitlines()]
    except (OSError, subprocess.SubprocessError, ValueError):
        out["gpus"] = None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--n-gpu", type=int, default=512)
    ap.add_argument("--n-cpu", type=int, default=64)
    ap.add_argument("--n-lat", type=int, default=32)
    ap.add_argument("--cpu-threads", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    import numpy as np
    run = Path(a.run).resolve()
    d, i = run / "cost", 1
    while True:
        try:
            d.mkdir()
            break
        except FileExistsError:
            i += 1
            d = run / f"cost-{i}"
    logf = open(d / "log.txt", "a")

    def log(*x):
        m = time.strftime("%H:%M:%S ") + " ".join(map(str, x))
        print(m, flush=True)
        logf.write(m + "\n")
        logf.flush()
    json.dump({"kind": "cost", "args": vars(a), "git": git_hash(), "run": str(run), "host": os.uname().nodename,
               "cpu_count": os.cpu_count(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(d / "config.json", "w"), indent=1)
    texts = pick_texts(run, max(a.n_gpu, a.n_cpu, a.n_lat), a.seed)
    json.dump(texts, open(d / "texts.json", "w"))
    summ = {"modes": {}, "failed": {}, "host_load": {}}
    for m in a.modes.split(","):
        t = time.time()
        summ["host_load"][f"{m}:before"] = host_load()
        p = subprocess.run([sys.executable, "-I", __file__, str(run), "--worker", m, "--out", str(d),
                            "--n-gpu", str(a.n_gpu), "--n-cpu", str(a.n_cpu), "--n-lat", str(a.n_lat),
                            "--cpu-threads", str(a.cpu_threads), "--max-tokens", str(a.max_tokens)],
                           capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
        if p.returncode != 0 or not (d / f"mode_{m}.json").exists():
            summ["failed"][m] = p.stderr.strip().splitlines()[-1:] if p.stderr else [f"rc {p.returncode}"]
            log(f"mode {m} failed: {summ['failed'][m]}")
            continue
        summ["modes"][m] = json.load(open(d / f"mode_{m}.json"))
        summ["host_load"][f"{m}:after"] = host_load()
        log(f"mode {m} done in {time.time() - t:.0f}s: {json.dumps(summ['modes'][m]['views'])}")
    for m in ("int8", "int8x4", "int8a", "int8ax4"):
        if m in summ["modes"] and (d / "emb_cpu_static.npy").exists():
            q = {}
            for key in ("static", "net"):
                A, B = np.load(d / f"emb_cpu_{key}.npy"), np.load(d / f"emb_{m}_{key}.npy")
                c = (A * B).sum(1)
                q[key] = {"cos_mean": round(float(c.mean()), 6), "cos_min": round(float(c.min()), 6)}
            summ["modes"][m]["int8_vs_fp32"] = q
    if "gpu" in summ["modes"] and (d / "emb_cpu_static.npy").exists():
        summ["modes"]["gpu"]["fp16_vs_cpu_fp32"] = {k: round(float((np.load(d / f"emb_cpu_{k}.npy") * np.load(d / f"emb_gpu_{k}.npy")).sum(1).mean()), 6)
                                                    for k in ("static", "net")}
    summ["model_size"] = model_size(run, d)
    summ["feature_cost"] = feature_cost(texts)
    json.dump(summ, open(d / "summary.json", "w"), indent=1)
    log(f"done {json.dumps({k: summ[k] for k in ('model_size', 'feature_cost')})}")
    print(d)


if __name__ == "__main__":
    main()
