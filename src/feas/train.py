"""Contrastive LoRA training: static view (ELF text) <-> network view (pcap text), one GPU per run.

Encoder: jina-code-embeddings-0.5b, one model for both views, view-specific instruction prefix.
Loss: symmetric InfoNCE on (binary, run of the binary) with a positive mask
      (multi-positive "any": -log sum_pos softmax), + lam * SupCon on the static view (mode E).
GradCache: (1) no-grad pooled reps in token-bounded micro-batches (RNG state saved),
           (2) loss on the full batch, gradient w.r.t. the reps, (3) re-forward each micro-batch
           with the same RNG state and back-propagate the cached gradient. Large batch, small memory.
fp16 weights + fp32 LoRA/head + autocast fp16 + GradScaler (Turing: no bf16). sdpa attention.

No-pcap modes (docs/seed.md section 5):
  A     cross-view loss on the paired malware only.
  AB    + benign and static-only static embeddings in the batch: extra n->s candidates, no positive.
  ABE   + SupCon on the static view, C family labels (P x K family sampling), weight --lam.
  ABEC  + benign binaries get a fixed null network text as their positive.
Multi-run: one (fixed run per binary) | random (one random run per epoch) | multi (all runs, multi-positive).

Input: JSONL in the data contract (see synth.py and feasibility note gpu_env.md (not released)).
Output (new dir, never overwritten): runs/<YYYY-MM-DD-HHMM>-<name>/ with config.json (args, git
hash, seed, model revision), split.json, meta.jsonl, train_log.jsonl, log.txt, adapter/ (+ head.pt),
emb_static.npy/ids_static.json (all binaries, all corpora), emb_net.npy/ids_net.json (all runs), done.json.

Run:  CUDA_VISIBLE_DEVICES=0 $PY src/feas/train.py --data feats.jsonl --name r16-default
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402
from evaluate import retrieval  # noqa: E402


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("io")
    g.add_argument("--data", required=True)
    g.add_argument("--runs-dir", default=os.environ.get("RUNS", "runs"))
    g.add_argument("--name", required=True)
    g.add_argument("--seed", type=int, default=0)
    g = ap.add_argument_group("text")
    g.add_argument("--prefix-set", default="jina", choices=sorted(M.PREFIXES))
    g.add_argument("--max-static", type=int, default=1024)
    g.add_argument("--max-net", type=int, default=1024)
    g.add_argument("--append-eos", action="store_true")
    g = ap.add_argument_group("model")
    g.add_argument("--pool", default="last", choices=("last", "mean"))
    g.add_argument("--lora-targets", default="all-linear", choices=("all-linear", "attn", "none"),
                   help="none = frozen encoder, train the projection head only")
    g.add_argument("--lora-r", type=int, default=16)
    g.add_argument("--lora-alpha", type=int, default=32)
    g.add_argument("--lora-dropout", type=float, default=0.05)
    g.add_argument("--per-view-lora", action="store_true", help="two adapters (static, net) instead of one")
    g.add_argument("--proj", default="none", choices=("none", "linear", "mlp"))
    g.add_argument("--proj-dim", type=int, default=M.HIDDEN)
    g.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (slower, less memory)")
    g.add_argument("--micro-tokens", type=int, default=None,
                   help="padded tokens per grad micro-batch (default 2048, 8192 with --grad-ckpt)")
    g.add_argument("--fp32", action="store_true")
    g = ap.add_argument_group("optimization")
    g.add_argument("--lr", type=float, default=2e-4)
    g.add_argument("--head-lr", type=float, default=1e-3)
    g.add_argument("--wd", type=float, default=0.01)
    g.add_argument("--warmup", type=float, default=0.05)
    g.add_argument("--clip", type=float, default=1.0)
    g.add_argument("--tau", type=float, default=0.05)
    g.add_argument("--learn-tau", action="store_true", help="learnable temperature, init --tau")
    g.add_argument("--batch", type=int, default=64, help="paired binaries per optimizer step")
    g.add_argument("--epochs", type=float, default=5)
    g.add_argument("--min-steps", type=int, default=300, help="raise epochs to reach this many steps")
    g.add_argument("--same-arch", action="store_true", help="each batch from one architecture (hard negatives)")
    g = ap.add_argument_group("data handling")
    g.add_argument("--runs", default="random", choices=("one", "random", "multi"))
    g.add_argument("--max-runs", type=int, default=3, help="runs per binary in --runs multi")
    g.add_argument("--train-pairs", default="all", choices=("all", "active"))
    g.add_argument("--nopcap", default="A", choices=("A", "AB", "ABE", "ABEC"))
    g.add_argument("--n-extra", type=int, default=32, help="extra static samples per batch (half benign) for AB*")
    g.add_argument("--lam", type=float, default=0.5, help="SupCon weight (mode E)")
    g.add_argument("--supcon-k", type=int, default=4, help="samples per family in the P x K extras")
    g.add_argument("--supcon-benign", action="store_true", help="benign is one more SupCon class")
    g.add_argument("--supcon-weak", action="store_true", help="paired binaries join SupCon with weak_family")
    g.add_argument("--holdout-arch", default=None, help="drop this arch from all training data")
    g.add_argument("--holdout-family", default=None, help="drop this family (family/weak_family) from training")
    g.add_argument("--limit", type=int, default=None, help="debug: keep the first N train paired binaries")
    g.add_argument("--train-frac", type=float, default=1.0,
                   help="keep a random fraction of the train paired binaries (sampled with --seed; data scaling)")
    g.add_argument("--no-xview", action="store_true",
                   help="single-view ablation: no cross-view InfoNCE term, loss = lam * SupCon (needs mode E)")
    g = ap.add_argument_group("selection")
    g.add_argument("--select-split", default="val", help="split for early stopping (train = overfit test)")
    g.add_argument("--select-metric", default="s2n", choices=("s2n", "act_sa_mean", "last"),
                   help="s2n: s->n MRR over all runs; act_sa_mean: mean of s->n and n->s MRR on the "
                        "same-arch gallery, active runs only (Stage 3); last: keep the last step")
    g.add_argument("--eval-every", type=int, default=None, help="steps (default: one epoch, >= 10)")
    g.add_argument("--patience", type=int, default=5, help="evaluations without improvement")
    g.add_argument("--dry-run", action="store_true", help="10 steps, 2 evals, full embedding, exit")
    g.add_argument("--no-final-embed", action="store_true", help="skip embedding all rows at the end")
    return ap.parse_args(argv)


# ---------------------------------------------------------------- losses
def multi_pos_nce(logits, pos):
    """Mean over rows with >= 1 positive of -log(sum_pos softmax). pos: bool mask like logits."""
    import torch
    ok = pos.any(1)
    if not ok.any():
        return logits.sum() * 0.0
    lg, ps = logits[ok], pos[ok]
    num = torch.logsumexp(lg.masked_fill(~ps, float("-inf")), dim=1)
    return (torch.logsumexp(lg, dim=1) - num).mean()


def supcon(z, y, tau):
    """Supervised contrastive loss; y: long labels, -1 = no label (excluded)."""
    import torch
    keep = y >= 0
    z, y = z[keep], y[keep]
    n = len(y)
    if n < 2:
        return z.sum() * 0.0
    sim = z @ z.T / tau
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e4)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~eye
    cnt = pos.sum(1)
    ok = cnt > 0
    if not ok.any():
        return z.sum() * 0.0
    return -((logp * pos).sum(1)[ok] / cnt[ok]).mean()


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, a, rows, log):
        self.a = a
        ha, hf = a.holdout_arch, a.holdout_family

        def keep_train(r):
            if ha and r.get("arch") == ha:
                return False
            if hf and hf in (r.get("family"), r.get("weak_family")):
                return False
            return True
        tr = [r for r in rows if r["split"] == "train" and keep_train(r)]
        # Paired binaries: key -> list of runs (rows), sorted by run_id.
        runs = defaultdict(list)
        for r in tr:
            if r["corpus"] != "paired" or r.get("net_text") is None:
                continue
            if a.train_pairs == "active" and r.get("active") is False:
                continue
            runs[M.binary_key(r)].append(r)
        self.bins = sorted(runs)
        if a.limit:
            self.bins = self.bins[:a.limit]
        if a.train_frac < 1.0:
            n_keep = max(a.batch, int(round(a.train_frac * len(self.bins))))
            self.bins = sorted(random.Random(a.seed).sample(self.bins, min(n_keep, len(self.bins))))
        self.runs = {k: sorted(runs[k], key=lambda r: (r.get("active") is False, str(r.get("run_id")))) for k in self.bins}
        self.row = {k: v[0] for k, v in self.runs.items()}
        self.arch = {k: self.row[k].get("arch") for k in self.bins}
        self.benign = [r for r in tr if r["corpus"] == "benign"]
        self.sonly = [r for r in tr if r["corpus"] == "static_only"]
        fams = sorted({r["family"] for r in self.sonly if r.get("family")}
                      | ({r["weak_family"] for r in tr if r["corpus"] == "paired" and r.get("weak_family")}
                         if a.supcon_weak else set()))
        self.fam_id = {f: i for i, f in enumerate(fams)}
        self.benign_id = len(fams)
        self.by_fam = defaultdict(list)
        for r in self.sonly:
            if r.get("family"):
                self.by_fam[r["family"]].append(r)
        # The held-out arch / family stays out of model selection too (no selection on the target).
        self.sel = [r for r in rows if r["split"] == a.select_split and r["corpus"] == "paired" and keep_train(r)]
        if a.select_split == "train":  # overfit test: select on the training pairs
            self.sel = [r for k in self.bins for r in self.runs[k]]
        log(f"train paired binaries {len(self.bins)} runs {sum(len(v) for v in self.runs.values())} "
            f"benign {len(self.benign)} static_only {len(self.sonly)} families {len(self.fam_id)}; "
            f"select split '{a.select_split}' rows {len(self.sel)}")
        n = len(self.bins)
        self.spe = max(1, n // a.batch)

    def epoch_batches(self, epoch):
        """List of batches (lists of binary keys) for one epoch."""
        rng = random.Random(self.a.seed * 100003 + epoch)
        B = self.a.batch
        if self.a.same_arch:
            groups = defaultdict(list)
            for k in self.bins:
                groups[self.arch[k]].append(k)
            out, rest = [], []
            for ar in sorted(groups):
                ks = groups[ar]
                rng.shuffle(ks)
                full = len(ks) // B
                out += [ks[i * B:(i + 1) * B] for i in range(full)]
                rest += ks[full * B:]
            rng.shuffle(rest)  # mixed-arch batches from the remainders
            out += [rest[i * B:(i + 1) * B] for i in range(len(rest) // B)]
            rng.shuffle(out)
            if not out:
                out = [list(self.bins)]
            return out
        ks = list(self.bins)
        rng.shuffle(ks)
        if len(ks) < B:
            return [ks]
        return [ks[i * B:(i + 1) * B] for i in range(len(ks) // B)]

    def pick_runs(self, key, epoch, rng):
        rs = self.runs[key]
        if self.a.runs == "one":
            return rs[:1]
        if self.a.runs == "random":
            return [rng.choice(rs)]
        return rs if len(rs) <= self.a.max_runs else rng.sample(rs, self.a.max_runs)

    def extras(self, rng, arch):
        """Benign + static-only rows for one batch (modes AB*). P x K family sampling in mode E."""
        a = self.a
        if a.nopcap == "A" or a.n_extra <= 0:
            return [], []
        nb = a.n_extra // 2
        ns = a.n_extra - nb

        def pool(lst):
            if arch is None:
                return lst
            same = [r for r in lst if r.get("arch") == arch]
            return same if len(same) >= 4 else lst
        ben = pool(self.benign)
        ben = rng.sample(ben, min(nb, len(ben))) if ben else []
        son = []
        if "E" in a.nopcap and self.by_fam:
            fams = sorted(f for f, v in self.by_fam.items() if len(v) >= 2) or sorted(self.by_fam)
            P = max(1, ns // a.supcon_k)
            for f in rng.sample(fams, min(P, len(fams))):
                cand = pool(self.by_fam[f])
                son += rng.sample(cand, min(a.supcon_k, len(cand)))
        else:
            so = pool(self.sonly)
            son = rng.sample(so, min(ns, len(so))) if so else []
        return ben, son


# ---------------------------------------------------------------- main
def main(argv=None):
    a = parse(argv)
    import torch
    import torch.nn.functional as F
    import transformers
    import peft
    from peft import LoraConfig, get_peft_model

    if a.no_xview and "E" not in a.nopcap:
        raise SystemExit("--no-xview needs a mode with E (SupCon)")
    M.seed_all(a.seed)
    rows = M.load_jsonl(a.data)
    run = M.new_run_dir(a.runs_dir, a.name)
    log = M.Tee(os.path.join(run, "log.txt"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.micro_tokens is None:
        a.micro_tokens = 8192 if a.grad_ckpt else 2048
    D = Data(a, rows, log)
    total = int(math.ceil(D.spe * a.epochs))
    epochs_eff = a.epochs
    if total < a.min_steps:
        epochs_eff = math.ceil(a.min_steps / D.spe)
        total = D.spe * epochs_eff
    if a.dry_run:
        total = 10
    eval_every = a.eval_every or max(10, D.spe)
    if a.dry_run:
        eval_every = 5
    warm = max(1, int(a.warmup * total))
    use_amp = not a.fp32 and dev.type == "cuda"
    cfg = {"kind": "train", "args": vars(a), "model": M.MODEL, "revision": M.REVISION, "git": M.git_hash(),
           "seed": a.seed, "data": os.path.abspath(a.data), "n_rows": len(rows),
           "steps_per_epoch": D.spe, "epochs_effective": epochs_eff, "total_steps": total,
           "eval_every": eval_every, "n_train_binaries": len(D.bins),
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "peft": peft.__version__, "cuda": torch.version.cuda},
           "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "host": os.uname().nodename}
    with open(os.path.join(run, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    M.write_split(rows, os.path.join(run, "split.json"))
    M.write_meta(rows, os.path.join(run, "meta.jsonl"))
    log(f"run {run}; steps/epoch {D.spe} epochs {epochs_eff} total {total} eval every {eval_every}")

    # ---- model
    tok = M.load_tokenizer()
    model = M.load_model(fp32=a.fp32, device=dev)
    frozen = a.lora_targets == "none"
    views = ("static", "net")
    if frozen:
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        lora_params = []
    else:
        if a.grad_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        targets = M.ALL_LINEAR_TARGETS if a.lora_targets == "all-linear" else M.ATTN_TARGETS
        lc = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, bias="none",
                        target_modules=targets)
        first = "static" if a.per_view_lora else "default"
        model = get_peft_model(model, lc, adapter_name=first)
        if a.per_view_lora:
            model.add_adapter("net", lc)
        lora_params = [p for n, p in model.named_parameters() if "lora_" in n]
        for p in lora_params:
            p.data = p.data.float()
        model.train()

    def set_view(v):
        if a.per_view_lora and not frozen:
            model.base_model.set_adapter(v)

    d_out = M.HIDDEN if a.proj == "none" else a.proj_dim
    if a.proj == "linear":
        head = torch.nn.Linear(M.HIDDEN, d_out, bias=False)
        if d_out == M.HIDDEN:
            torch.nn.init.eye_(head.weight)
    elif a.proj == "mlp":
        head = torch.nn.Sequential(torch.nn.Linear(M.HIDDEN, M.HIDDEN), torch.nn.GELU(),
                                   torch.nn.Linear(M.HIDDEN, d_out))
    else:
        head = torch.nn.Identity()
    head = head.to(dev).float()
    head_params = list(head.parameters())
    log_scale = torch.nn.Parameter(torch.tensor(math.log(1.0 / a.tau), device=dev),
                                   requires_grad=a.learn_tau)
    groups = []
    if lora_params:
        groups.append({"params": lora_params, "lr": a.lr, "weight_decay": a.wd})
    if head_params:
        groups.append({"params": head_params, "lr": a.head_lr, "weight_decay": a.wd})
    if a.learn_tau:
        groups.append({"params": [log_scale], "lr": a.head_lr, "weight_decay": 0.0})
    if not groups:
        raise SystemExit("nothing to train: --lora-targets none needs --proj linear|mlp")
    opt = torch.optim.AdamW(groups)
    all_params = [p for g_ in groups for p in g_["params"]]
    n_lora = sum(p.numel() for p in lora_params)
    log(f"trainable: lora {n_lora} head {sum(p.numel() for p in head_params)} learn_tau {a.learn_tau}")

    def lr_at(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ---- token cache
    pre = M.PREFIXES[a.prefix_set]
    tcache = {}

    def toks(view, r):
        k = (view, M.binary_key(r) if view == "static" else r["id"])
        if k not in tcache:
            txt = pre["static"] + (r["static_text"] or "") if view == "static" else pre["net"] + (r["net_text"] or "")
            tcache[k] = M.tokenize(tok, [txt], a.max_static if view == "static" else a.max_net, a.append_eos)[0]
        return tcache[k]
    null_ids = M.tokenize(tok, [pre["net"] + M.NULL_NET_TEXT], a.max_net, a.append_eos)[0]

    def fwd(ids_list):
        ids, mask = M.collate(ids_list, tok.pad_token_id, dev)
        return M.pool(model, ids, mask, a.pool)

    # Frozen encoder: pooled reps are computed once and cached (keyed by token tuple).
    rep_cache = {}

    def reps_nograd(view, seqs):
        """Pooled reps [n, 896] fp32 without grad; returns (reps, list of (batch idx, rng state))."""
        set_view(view)
        out = torch.zeros(len(seqs), M.HIDDEN, device=dev)
        plan = []
        if frozen:
            miss = [i for i, s in enumerate(seqs) if tuple(s) not in rep_cache]
            if miss:
                e = M.embed_ids(model, tok, [seqs[i] for i in miss], dev, a.pool, max_tokens=32768,
                                fp16=use_amp)  # normalized pooled vectors (project() normalizes again)
                for j, i in enumerate(miss):
                    rep_cache[tuple(seqs[i])] = torch.tensor(e[j], device=dev)
            for i, s in enumerate(seqs):
                out[i] = rep_cache[tuple(s)]
            return out, plan
        with torch.no_grad():
            for b in M.length_batches([len(s) for s in seqs], a.micro_tokens, 10**9):
                st = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out[b] = fwd([seqs[i] for i in b])
                plan.append((b, st))
        return out, plan

    def reps_backward(view, seqs, plan, grad):
        set_view(view)
        for b, st in plan:
            if st is not None:
                torch.cuda.set_rng_state(st, dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                r = fwd([seqs[i] for i in b])
            (r * grad[b]).sum().backward()

    def project(r):
        """Same as M.embed_ids: normalize(head(normalize(pooled)))."""
        z = F.normalize(r, dim=-1)
        return F.normalize(head(z), dim=-1) if a.proj != "none" else z

    # ---- validation (selection split): binary-level s->n MRR
    sel_static = M.static_units(D.sel)
    sel_net = M.net_units(D.sel)

    def validate():
        was = model.training
        model.eval()
        hd = (lambda z: head(z)) if a.proj != "none" else None
        set_view("static")
        S = M.embed_ids(model, tok, [toks("static", r) for _, r in sel_static], dev, a.pool, head=hd, fp16=use_amp)
        set_view("net")
        N = M.embed_ids(model, tok, [toks("net", r) for _, r in sel_net], dev, a.pool, head=hd, fp16=use_amp)
        if was and not frozen:
            model.train()
        sk = [k for k, _ in sel_static]
        nk = [M.binary_key(r) for _, r in sel_net]
        s2n = retrieval(S, sk, N, nk)
        n2s = retrieval(N, nk, S, sk)
        strip = lambda m: {k: v for k, v in m.items() if k != "ranks"}  # noqa: E731
        out = {"s2n": strip(s2n), "n2s": strip(n2s), "score": s2n["MRR"]}
        # active runs only, same-arch gallery
        act = [j for j, (_, r) in enumerate(sel_net) if r.get("active") is not False]
        akeys = {nk[j] for j in act}
        si = [i for i, k in enumerate(sk) if k in akeys]
        if act and si:
            Sa, Na = S[si], N[act]
            ska, nka = [sk[i] for i in si], [nk[j] for j in act]
            sar, nar = [sel_static[i][1].get("arch") for i in si], [sel_net[j][1].get("arch") for j in act]
            a1 = retrieval(Sa, ska, Na, nka, sar, nar)
            a2 = retrieval(Na, nka, Sa, ska, nar, sar)
            out["act_s2n_same_arch"], out["act_n2s_same_arch"] = strip(a1), strip(a2)
            out["act_sa_mean"] = 0.5 * (a1["MRR"] + a2["MRR"])
        if a.select_metric == "act_sa_mean":
            out["score"] = out.get("act_sa_mean", -1.0)
        elif a.select_metric == "last":
            out["score"] = float(step)
        return out

    def state():
        st = {"lora": [p.detach().float().cpu().clone() for p in lora_params],
              "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
              "log_scale": float(log_scale.detach())}
        return st

    def load_state(st):
        with torch.no_grad():
            for p, v in zip(lora_params, st["lora"]):
                p.copy_(v.to(p.device))
            head.load_state_dict(st["head"])
            log_scale.fill_(st["log_scale"])

    # ---- training loop
    logf = open(os.path.join(run, "train_log.jsonl"), "a")
    step, epoch, best, bad, stop = 0, 0, -1.0, 0, False
    best_state, best_step = None, 0
    t0 = time.time()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    while step < total and not stop:
        rng = random.Random(a.seed * 7919 + epoch)
        for keys in D.epoch_batches(epoch):
            if step >= total or stop:
                break
            ts = time.time()
            # Static rows: paired binaries, then extras. Net columns: runs (+ null).
            s_rows = [D.row[k] for k in keys]
            n_rows, n_owner = [], []
            for i, k in enumerate(keys):
                for r in D.pick_runs(k, epoch, rng):
                    n_rows.append(r)
                    n_owner.append(i)
            arch = D.arch[keys[0]] if a.same_arch and len({D.arch[k] for k in keys}) == 1 else None
            ben, son = D.extras(rng, arch)
            n_pair = len(s_rows)
            s_rows = s_rows + ben + son
            s_seqs = [toks("static", r) for r in s_rows]
            n_seqs = [toks("net", r) for r in n_rows]
            use_null = a.nopcap == "ABEC" and len(ben) > 0
            if use_null:
                n_seqs.append(null_ids)
            ns, nn = len(s_seqs), len(n_seqs)
            pos = torch.zeros(ns, nn, dtype=torch.bool, device=dev)
            pos[torch.tensor(n_owner, device=dev), torch.arange(len(n_owner), device=dev)] = True
            if use_null:
                pos[n_pair:n_pair + len(ben), nn - 1] = True
            # SupCon labels on static rows (-1 = none).
            ylab = [-1] * ns
            if "E" in a.nopcap:
                for i, r in enumerate(s_rows):
                    if r["corpus"] == "static_only" and r.get("family") in D.fam_id:
                        ylab[i] = D.fam_id[r["family"]]
                    elif r["corpus"] == "benign" and a.supcon_benign:
                        ylab[i] = D.benign_id
                    elif r["corpus"] == "paired" and a.supcon_weak and r.get("weak_family") in D.fam_id:
                        ylab[i] = D.fam_id[r["weak_family"]]
            y = torch.tensor(ylab, device=dev)

            # (1) reps without grad
            Rs, plan_s = reps_nograd("static", s_seqs)
            Rn, plan_n = reps_nograd("net", n_seqs)
            Rs.requires_grad_(True)
            Rn.requires_grad_(True)
            # (2) loss and grads w.r.t. reps (and head / tau)
            zs, zn = project(Rs), project(Rn)
            scale = log_scale.exp().clamp(max=100.0)
            logits = zs @ zn.T * scale
            s2n = multi_pos_nce(logits, pos)
            n2s = multi_pos_nce(logits.T, pos.T)
            nce = 0.5 * (s2n + n2s)
            if a.no_xview:  # single-view ablation: keep the value for the log, no gradient
                nce = nce.detach()
            sc = supcon(zs, y, a.tau) if "E" in a.nopcap else torch.zeros((), device=dev)
            loss = nce + (a.lam * sc if "E" in a.nopcap else 0.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            # (3) re-forward with grad, cached rep gradients (already scaled)
            if not frozen:
                reps_backward("static", s_seqs, plan_s, Rs.grad.detach())
                if Rn.grad is not None:
                    reps_backward("net", n_seqs, plan_n, Rn.grad.detach())
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(all_params, a.clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            with torch.no_grad():
                own = torch.tensor(n_owner + [-1] * (nn - len(n_owner)), device=dev)
                acc = (own[logits[:n_pair].argmax(1)] == torch.arange(n_pair, device=dev)).float().mean().item()
            rec = {"step": step, "epoch": epoch, "loss": round(loss.item(), 5), "nce": round(nce.item(), 5),
                   "s2n": round(s2n.item(), 5), "n2s": round(n2s.item(), 5), "supcon": round(sc.item(), 5),
                   "batch_acc": round(acc, 4), "n_static": ns, "n_net": nn, "lr": sched.get_last_lr()[0],
                   "grad_norm": round(float(gn), 4), "amp_scale": scaler.get_scale(),
                   "tau": round(1.0 / float(scale), 5), "s": round(time.time() - ts, 2),
                   "t": round(time.time() - t0, 1)}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            if step <= 3 or step % 10 == 0 or a.dry_run:
                log(" ".join(f"{k}={v}" for k, v in rec.items()))
            if step % eval_every == 0 or step == total:
                m = validate()
                improved = m["score"] > best
                if improved:
                    best, bad, best_step = m["score"], 0, step
                    best_state = state()
                else:
                    bad += 1
                logf.write(json.dumps({"step": step, "eval": m, "best": best, "improved": improved}) + "\n")
                logf.flush()
                log(f"eval step {step}: {a.select_split} s2n MRR {m['s2n']['MRR']:.4f} R@1 {m['s2n']['R@1']:.4f} "
                    f"n2s MRR {m['n2s']['MRR']:.4f} act same-arch mean {m.get('act_sa_mean', -1):.4f} "
                    f"score {m['score']:.4f} best {best:.4f}@{best_step} bad {bad}")
                if bad >= a.patience:
                    log("early stop")
                    stop = True
        epoch += 1

    train_s = round(time.time() - t0, 1)
    peak = round(torch.cuda.max_memory_allocated(dev) / 2**30, 2) if dev.type == "cuda" else None
    if best_state is not None:
        load_state(best_state)
    # ---- save adapter / head and embed everything
    os.makedirs(os.path.join(run, "adapter"), exist_ok=True)
    if not frozen:
        model.save_pretrained(os.path.join(run, "adapter"))
    torch.save({"head": head.state_dict(), "proj": a.proj, "proj_dim": d_out, "log_scale": float(log_scale),
                "pool": a.pool, "prefix_set": a.prefix_set}, os.path.join(run, "adapter", "head.pt"))
    t1 = time.time()
    n_emb = None
    if not a.no_final_embed:
        hd = (lambda z: head(z)) if a.proj != "none" else None
        E = M.embed_views(model, tok, rows, dev, a.prefix_set, a.pool, a.max_static, a.max_net, a.append_eos,
                          head=hd, set_view=set_view if a.per_view_lora else None)
        M.save_views(run, E)
        n_emb = {"static": len(E["ids_static"]), "net": len(E["ids_net"])}
    done = {"steps": step, "best_val_score": best, "best_step": best_step, "select_split": a.select_split,
            "train_s": train_s, "embed_s": round(time.time() - t1, 1), "peak_mem_gb": peak, "n_emb": n_emb,
            "early_stop": stop}
    logf.close()
    with open(os.path.join(run, "done.json"), "w") as f:
        json.dump(done, f, indent=1)
    log(f"done: {json.dumps(done)}")
    print(run)


if __name__ == "__main__":
    main()
