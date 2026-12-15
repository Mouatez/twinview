"""GPU smoke test for jina-code-embeddings-0.5b on one Turing GPU.

1. Embedding check: the model-card example (fp32 and fp16), no NaN, cos(fp16, fp32) per row.
2. LoRA (r16, all linear) fp16 forward+backward with gradient checkpointing:
   peak memory and s/step per (sequence length, micro-batch). Writes JSON lines to --out.

Run on the GPU server:  source scripts/env.sh; CUDA_VISIBLE_DEVICES=0 $PY src/feas/smoke.py --out $WORK/logs/smoke.jsonl
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402

CARD = {  # model card (transformers example, bf16 on the card): expected similarity matrix
    "queries": ["print hello world in python", "initialize array of 5 zeros in c++"],
    "docs": ["print('Hello World!')", "int arr[5] = {0, 0, 0, 0, 0};"],
    "expected": [[0.8168, 0.1236], [0.1204, 0.5525]],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lens", default="512,1024,2048")
    ap.add_argument("--bs", default="1,2,4,8,16")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--no-ckpt", action="store_true", help="without gradient checkpointing")
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    dev = torch.device("cuda:0")
    outf = open(a.out, "a")

    def rec(d):
        d["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
        print(json.dumps(d), flush=True)
        outf.write(json.dumps(d) + "\n")
        outf.flush()

    rec({"what": "env", "torch": torch.__version__, "cuda": torch.version.cuda,
         "gpu": torch.cuda.get_device_name(0), "cap": list(torch.cuda.get_device_capability(0)),
         "total_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)})
    tok = M.load_tokenizer()
    rec({"what": "tokenizer", "cls": type(tok).__name__, "eos": tok.eos_token, "eos_id": tok.eos_token_id,
         "pad_id": tok.pad_token_id, "example_ids": tok("ab cd")["input_ids"]})

    texts = ["Find the most relevant code snippet given the following query:\n" + q for q in CARD["queries"]] + \
            ["Candidate code snippet:\n" + d for d in CARD["docs"]]
    embs = {}
    for name, fp32 in (("fp32", True), ("fp16", False)):
        m = M.load_model(fp32=fp32, device=dev).eval()
        ids = M.tokenize(tok, texts, 512)
        e = M.embed_ids(m, tok, ids, dev, "last", fp16=not fp32)
        embs[name] = torch.tensor(e)
        sim = (embs[name][:2] @ embs[name][2:].T).tolist()
        rec({"what": "card_check", "dtype": name, "sim": [[round(x, 4) for x in r] for r in sim],
             "expected": CARD["expected"], "nonfinite": int((~torch.isfinite(embs[name])).sum())})
        del m
        torch.cuda.empty_cache()
    cos = (embs["fp16"] * embs["fp32"]).sum(-1)
    rec({"what": "fp16_vs_fp32", "cos_min": round(float(cos.min()), 6)})

    # Train step grid.
    base = M.load_model(device=dev)
    if not a.no_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=M.ALL_LINEAR_TARGETS)
    model = get_peft_model(base, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    ntrain = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rec({"what": "lora", "trainable": ntrain, "ckpt": not a.no_ckpt})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    for L in [int(x) for x in a.lens.split(",")]:
        for bs in [int(x) for x in a.bs.split(",")]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                times = []
                for s in range(a.steps + 1):
                    ids = torch.randint(100, 150000, (bs, L), device=dev)
                    mask = torch.ones_like(ids)
                    torch.cuda.synchronize()
                    t = time.time()
                    with torch.autocast("cuda", dtype=torch.float16):
                        z = F.normalize(M.pool(model, ids, mask, "last"), dim=-1)
                        loss = (z @ z.T).mean()
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    torch.cuda.synchronize()
                    if s > 0:  # first step is warm-up
                        times.append(time.time() - t)
                fin = all(torch.isfinite(p).all().item() for p in params)
                rec({"what": "train_step", "len": L, "bs": bs, "ok": True,
                     "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                     "reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                     "s_per_step": round(sum(times) / len(times), 3),
                     "tok_per_s": round(bs * L * len(times) / sum(times)), "params_finite": fin})
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                rec({"what": "train_step", "len": L, "bs": bs, "ok": False, "oom": True})
                break  # larger bs at this length also OOM
    # Inference throughput (frozen, no grad) at each length.
    model.eval()
    for L in [int(x) for x in a.lens.split(",")]:
        ids_list = [[int(x) for x in torch.randint(100, 150000, (L,))] for _ in range(64)]
        torch.cuda.synchronize()
        t = time.time()
        M.embed_ids(model, tok, ids_list, dev, "last", max_tokens=32768, max_bs=64)
        torch.cuda.synchronize()
        rec({"what": "embed_throughput", "len": L, "n": 64, "s": round(time.time() - t, 2),
             "texts_per_s": round(64 / (time.time() - t), 1)})



if __name__ == "__main__":
    main()
