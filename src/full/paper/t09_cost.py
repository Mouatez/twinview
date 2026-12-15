"""T9 cost and deployment (E28): cost.py summary of f-srand-jv3-s0 (runs/<F5AGG>/e28_cost_summary.json)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import F5AGG, RUNS, jload, table  # noqa: E402

MODES = [("gpu", "GPU fp16 (Quadro RTX 4000)"), ("cpu", "CPU fp32, 32 threads"), ("cpu4", "CPU fp32, 4 cores"),
         ("int8a", "CPU int8 attention-only, 32 threads"), ("int8ax4", "CPU int8 attention-only, 4 cores"),
         ("int8", "CPU int8 all Linear, 32 threads"), ("int8x4", "CPU int8 all Linear, 4 cores")]


def main():
    C = jload(RUNS / F5AGG / "e28_cost_summary.json")
    rows = []
    for k, lab in MODES:
        m = C["modes"].get(k)
        if not m:
            continue
        s, n = m["views"]["static"], m["views"]["network"]
        q = m.get("int8_vs_fp32") or m.get("fp16_vs_cpu_fp32")
        if q and "static" in q and isinstance(q["static"], dict):
            cos = f"{q['static']['cos_mean']:.3f} / {q['net']['cos_mean']:.3f}"
        elif q:
            cos = f"{q['static']:.4f} / {q['net']:.4f}"
        else:
            cos = "1 (reference)"
        mem = f"{m['peak_gpu_gb']:.2f} GPU" if m.get("peak_gpu_gb") else f"{m['peak_rss_gb']:.2f} RSS"
        rows.append([lab, f"{s['lat_ms_median']:.0f} / {n['lat_ms_median']:.0f}",
                     f"{s['throughput_per_s']:.1f} / {n['throughput_per_s']:.1f}", mem, cos])
    ms = C["model_size"]
    fc = C["feature_cost"]
    notes = (f"Latency = median ms per sample at batch size 1 (static / network text); throughput = samples/s batched. "
             f"Mean tokens: static {C['modes']['gpu']['views']['static']['tokens_mean']:.0f}, network "
             f"{C['modes']['gpu']['views']['network']['tokens_mean']:.0f}. Model: {ms['params_base'] / 1e6:.0f} M base "
             f"parameters, LoRA {ms['params_lora'] / 1e6:.1f} M (adapter file {ms['adapter_file_bytes'] / 1e6:.0f} MB), "
             f"fp16 {ms['bytes_fp16'] / 1e9:.2f} GB, int8 state dict {ms['bytes_int8_state_dict'] / 1e9:.2f} GB. "
             f"Feature extraction per sample (median, one core): static {fc['static_extract']['median_ms']:.0f} ms + "
             f"bridge {fc['bridge']['median_ms']:.0f} ms; network {fc['network_extract']['median_ms']:.0f} ms. "
             "Cosine = int8 (or fp16) vs fp32 embeddings; int8 on all Linear layers changes the embeddings too much "
             "(cos 0.72 static); int8 on the attention projections only keeps cos ≥ 0.98. The host had other jobs "
             "(load average 8-26 of 96 cores), so the CPU values are upper bounds.")
    table("t9_cost", ["mode", "latency ms (s / n)", "throughput /s (s / n)", "peak memory GB", "cosine to fp32 (s / n)"],
          rows, wide=True, caption="Cost per sample and deployment options (E28, one model).", notes=notes)


if __name__ == "__main__":
    main()
