"""Stage 2: one cross-view encoder trained once on mixed batches, then frozen for all tasks (plan Stage 2).

Encoder: jina-code-embeddings-0.5b + LoRA (src/feas/model.py), one model for both views, view prefixes.
X7 (--encoder hashmlp): a hashed-token MLP on the atom tokens (atoms.tokens(), hash.npz of the views dir).
Hybrid (--encoder hybrid): per text, normalize(concat(normalize(jina pooled), normalize(hashed-token MLP))); the
MLP branch is shared by both views (view embedding), trained with the same loss.
Input: a views dir of src/full/xv_views.py (units, base texts k = 0, augmented views k = 1..K, hashed tokens).

Each optimizer step mixes all pair types:
  sp   n_sp paired train binaries with an active run: (base static text, base text of one active run)
  ss   n_ss static train units (share --benign-share from iotfw, the rest malware: paired, iotmal, msrc):
       two augmented views, or (with --p-nat) one view and a natural positive (msrc variant, iotmal cluster)
  pp   n_pp train runs (all runs, also noise-only): two augmented views, or (--p-runpos) another active run
Loss  L = w_sp*L_sp + alpha*L_ss + beta*L_pp + gamma*L_neg + lam*L_fam
  L_sp   symmetric InfoNCE on the sp pairs (multi_pos_nce of src/feas/train.py)
  L_ss   symmetric InfoNCE on the two static views;  L_pp  the same on the two run views
  L_neg  --neg supcon: SupCon (src/feas/train.supcon) with labels {benign, malware} over all static views and
         all malware run views in the batch (benign-benign pairs are positives, never negatives);
         --neg proto: margin to a learned benign prototype c: mean relu(m_b - cos(z_benign, c))
         + mean relu(cos(z_malware, c) - m_m), over the same units
  L_fam  cross-view SupCon on AVClass family (gafgyt, mirai, tsunami, hajime): static malware views and
         active run views; units with no family or "other" skip it. Family aliases are masked in the texts.
  --fn-mask campaign|family|both|none: in L_sp, L_ss, L_pp, a non-positive pair with the same C2 campaign
         (src/feas/campaigns.py, build/campaigns.csv) or the same family leaves the denominator.
Ablations (plan X0-X7) are flags: X0 --frozen; X1 --alpha 0 --beta 0 --gamma 0 --lam 0; X2 --gamma 0;
X3 --lam 0; X4 --alpha 0 / --beta 0; X5 --fn-mask none; X6 --neg proto; X7 --encoder hashmlp.
Family-gap options: --fam-balanced (family round robin in every batch part), --fam-corpora paired (only paired
static units carry family labels), --fam-other ('other' is a class), --w-proto (shared family prototype head:
cross-entropy of cos(z, prototype)/proto_tau over the same prototypes for static and pcap units; --proto-set fam3,
--proto-views static = static units only), --fam-hard W (mirai-gafgyt pairs of one ISA weighted W in the L_fam
denominator).
GradCache as in src/feas/train.py (no-grad reps in token-bounded micro-batches, loss on the full batch,
re-forward with the same RNG state and the cached gradient). fp16 weights + fp32 LoRA + autocast + GradScaler.

Selection (every --eval-every steps, on val-cal only; val-test stays closed): score = mean of
  R   mean of s->p and p->s MRR (active runs, same-ISA gallery; evaluate.retrieval)
  det leave-one-out kNN detection AUROC of the static view (10 nearest malware vs 10 nearest benign)
  fam family macro-F1 (gafgyt, mirai, tsunami; hajime has no train member and is left out) of active runs
      labelled by a 10-NN vote over the static malware, votes divided by the gallery class count (cross-view);
      logged too: per-class F1 and support, fam2 (gafgyt vs mirai), R190_s2p (R on 190 sampled cal binaries)
Output (new dir, never reused): runs/<YYYY-MM-DD-HHMM>-xv-<name>/ with config.json (args, git hash, seed,
views dir), units.jsonl + split.json (copied from the views dir), train_log.jsonl, log.txt, adapter/ or
model.pt, emb_static.npy + ids_static.json, emb_net.npy + ids_net.json (base texts of all units), done.json
(steps, seconds per step, peak GPU memory). Then: python -I src/full/xeval.py <run dir> (CPU env).

    source scripts/env.sh; CUDA_VISIBLE_DEVICES=4 $PY src/full/train_xv.py --views <views dir> --name full
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "feas"))
import model as M  # noqa: E402
from train import multi_pos_nce, supcon  # noqa: E402

FAMS = ("gafgyt", "mirai", "tsunami", "hajime")


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("io")
    g.add_argument("--views", required=True, help="views dir of xv_views.py")
    g.add_argument("--runs-dir", default=os.environ.get("RUNS", "runs"))
    g.add_argument("--name", required=True)
    g.add_argument("--seed", type=int, default=0)
    g = ap.add_argument_group("encoder")
    g.add_argument("--encoder", default="jina", choices=("jina", "hashmlp", "hybrid"))
    g.add_argument("--frozen", action="store_true", help="X0: no training, embed with the base encoder")
    g.add_argument("--prefix-set", default="jina", choices=sorted(M.PREFIXES))
    g.add_argument("--max-len", type=int, default=640, help="tokens per text (prefix included)")
    g.add_argument("--pool", default="mean", choices=("last", "mean"))
    g.add_argument("--lora-r", type=int, default=16)
    g.add_argument("--lora-alpha", type=int, default=32)
    g.add_argument("--lora-dropout", type=float, default=0.05)
    g.add_argument("--micro-tokens", type=int, default=2048)
    g.add_argument("--init-adapter", default=None,
                   help="E30 T2: start from this LoRA adapter dir (<run>/adapter) instead of a fresh LoRA; the LoRA "
                        "shape comes from the adapter. Step 0 is evaluated and is the first best candidate.")
    g.add_argument("--hash-dim", type=int, default=256, help="hashmlp: bag embedding width")
    g.add_argument("--hash-out", type=int, default=256, help="hashmlp: output width")
    g = ap.add_argument_group("optimization")
    g.add_argument("--lr", type=float, default=2e-4)
    g.add_argument("--hash-lr", type=float, default=1e-3)
    g.add_argument("--wd", type=float, default=0.01)
    g.add_argument("--warmup", type=float, default=0.05)
    g.add_argument("--clip", type=float, default=1.0)
    g.add_argument("--tau", type=float, default=0.05)
    g.add_argument("--steps", type=int, default=300)
    g.add_argument("--eval-every", type=int, default=50)
    g.add_argument("--patience", type=int, default=4)
    g = ap.add_argument_group("batch")
    g.add_argument("--n-sp", type=int, default=32)
    g.add_argument("--n-ss", type=int, default=32)
    g.add_argument("--benign-share", type=float, default=0.25, help="share of iotfw units in the ss part")
    g.add_argument("--n-pp", type=int, default=16)
    g.add_argument("--p-nat", type=float, default=0.5, help="ss: use a natural positive when one exists")
    g.add_argument("--p-runpos", type=float, default=0.5, help="pp: use another active run when one exists")
    g = ap.add_argument_group("loss")
    g.add_argument("--w-sp", type=float, default=1.0)
    g.add_argument("--alpha", type=float, default=0.5, help="L_ss weight")
    g.add_argument("--beta", type=float, default=0.5, help="L_pp weight")
    g.add_argument("--gamma", type=float, default=0.5, help="L_neg weight")
    g.add_argument("--lam", type=float, default=0.5, help="L_fam weight")
    g.add_argument("--neg", default="supcon", choices=("supcon", "proto"))
    g.add_argument("--margin-b", type=float, default=0.5, help="proto: benign cos to c >= margin-b")
    g.add_argument("--margin-m", type=float, default=0.0, help="proto: malware cos to c <= margin-m")
    g.add_argument("--fam-balanced", action="store_true",
                   help="family-balanced sampling of sp binaries, ss malware and pp runs (round robin over families)")
    g.add_argument("--fam-corpora", default="all", choices=("all", "paired"),
                   help="static units that carry a family label in L_fam / L_proto (runs are paired)")
    g.add_argument("--fam-other", action="store_true", help="'other' is one more family class in L_fam / L_proto")
    g.add_argument("--w-proto", type=float, default=0.0,
                   help="weight of the shared family prototype head (CE over learned prototypes, both views)")
    g.add_argument("--proto-tau", type=float, default=0.1)
    g.add_argument("--proto-set", default="fam", choices=("fam", "fam3"),
                   help="prototype classes: fam = the L_fam classes; fam3 = gafgyt, mirai, tsunami")
    g.add_argument("--proto-views", default="both", choices=("both", "static"),
                   help="units that get the prototype loss (the prototypes are one set for both views)")
    g.add_argument("--fam-hard", type=float, default=1.0,
                   help="L_fam: weight (> 1 = harder) of mirai-gafgyt negative pairs of the same ISA in the denominator")
    g.add_argument("--fn-mask", default="both", choices=("none", "campaign", "family", "both"))
    g.add_argument("--dry-run", action="store_true", help="6 steps, eval every 3")
    g.add_argument("--limit-embed", type=int, default=0, help="debug: embed only the first N units per view")
    return ap.parse_args(argv)


# ---------------------------------------------------------------- data
class Views:
    def __init__(self, d: Path, log):
        self.d = d
        self.units = [json.loads(x) for x in open(d / "units.jsonl")]
        self.S = [u for u in self.units if u["view"] == "static"]
        self.N = [u for u in self.units if u["view"] == "network"]
        self.su = {u["unit"]: u for u in self.S}
        self.nu = {u["unit"]: u for u in self.N}
        self.text, self.row = {}, {}
        with gzip.open(d / "texts.jsonl.gz", "rt") as fh:
            for i, ln in enumerate(fh):
                r = json.loads(ln)
                key = ("s" if r["view"] == "static" else "n", r["unit"])
                self.text.setdefault(key, {})[r["k"]] = r["text"]
                self.row[(key, r["k"])] = i
        tr = lambda u: u["part"] == "train"  # noqa: E731
        self.mal_s = [u["unit"] for u in self.S if tr(u) and u["label"] == 1]
        self.ben_s = [u["unit"] for u in self.S if tr(u) and u["label"] == 0]
        act = defaultdict(list)
        for u in self.N:
            if tr(u) and u["active"]:
                act[u["bin"]].append(u["unit"])
        self.sp_bins = sorted(b for b in act if b in self.su)
        self.act_runs = {b: sorted(v) for b, v in act.items()}
        self.runs = sorted(u["unit"] for u in self.N if tr(u))
        log(f"views {d}: static {len(self.S)} network {len(self.N)}; train: sp binaries {len(self.sp_bins)}, "
            f"malware static {len(self.mal_s)}, benign static {len(self.ben_s)}, runs {len(self.runs)}")

    def ks(self, key):
        return sorted(k for k in self.text.get(key, {}) if k > 0)


def fam_id(f: str) -> int:
    return FAMS.index(f) if f in FAMS else -1


def fam_classes(a):
    return FAMS + (("other",) if a.fam_other else ())


def fam_label(a, m: dict, static: bool) -> int:
    """Family class of a batch unit for L_fam / L_proto; -1 = no label (benign, no family, noise run)."""
    if not static and not m.get("active"):
        return -1
    if static and (m.get("label") != 1 or (a.fam_corpora == "paired" and m.get("corpus") != "paired")):
        return -1
    cl = fam_classes(a)
    return cl.index(m.get("family", "")) if m.get("family", "") in cl else -1


FAM3 = ("gafgyt", "mirai", "tsunami")


def proto_classes(a):
    return FAM3 if a.proto_set == "fam3" else fam_classes(a)


def proto_label(a, m: dict, static: bool) -> int:
    if a.proto_views == "static" and not static:
        return -1
    if not static and not m.get("active"):
        return -1
    if static and (m.get("label") != 1 or (a.fam_corpora == "paired" and m.get("corpus") != "paired")):
        return -1
    cl = proto_classes(a)
    return cl.index(m.get("family", "")) if m.get("family", "") in cl else -1


def supcon_w(z, y, tau, logw):
    """SupCon with a log-weight per pair added to the logits (a weight > 1 makes a negative pair harder)."""
    import torch
    keep = y >= 0
    z, y, logw = z[keep], y[keep], logw[keep][:, keep]
    n = len(y)
    if n < 2:
        return z.sum() * 0.0
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = (z @ z.T / tau + logw).masked_fill(eye, -1e4)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~eye
    cnt = pos.sum(1)
    ok = cnt > 0
    if not ok.any():
        return z.sum() * 0.0
    return -((logp * pos).sum(1)[ok] / cnt[ok]).mean()


def bal_sample(rng: random.Random, items: list, key, n: int) -> list:
    """n items, round robin over the key groups (random order inside a group, groups shuffled every round)."""
    by = {}
    for x in items:
        by.setdefault(key(x), []).append(x)
    pools = {k: rng.sample(v, len(v)) for k, v in sorted(by.items())}
    out, ks = [], sorted(pools)
    while len(out) < n and ks:
        rng.shuffle(ks)
        for k in list(ks):
            if len(out) >= n:
                break
            if pools[k]:
                out.append(pools[k].pop())
            else:
                ks.remove(k)
    return out


# ---------------------------------------------------------------- batches
def make_batch(V: Views, a, rng: random.Random):
    """Lists of (view, unit, k) items per slot and unit metadata for the losses."""
    B = {"sp_s": [], "sp_n": [], "ss_a": [], "ss_b": [], "pp_a": [], "pp_b": []}
    need_ss = a.alpha > 0 or a.gamma > 0 or a.lam > 0
    need_pp = a.beta > 0 or a.gamma > 0 or a.lam > 0
    if a.w_sp > 0 or a.gamma > 0 or a.lam > 0:
        bins = (bal_sample(rng, V.sp_bins, lambda b: V.su[b].get("family") or "none", a.n_sp) if a.fam_balanced
                else rng.sample(V.sp_bins, min(a.n_sp, len(V.sp_bins))))
        for b in bins:
            B["sp_s"].append(("s", b, 0))
            B["sp_n"].append(("n", rng.choice(V.act_runs[b]), 0))
    if need_ss:
        nb = int(round(a.benign_share * a.n_ss))
        mal = (bal_sample(rng, V.mal_s, lambda u: V.su[u].get("family") or "none", a.n_ss - nb) if a.fam_balanced
               else rng.sample(V.mal_s, min(a.n_ss - nb, len(V.mal_s))))
        units = rng.sample(V.ben_s, min(nb, len(V.ben_s))) + mal
        for u in units:
            ks = V.ks(("s", u)) or [0]
            ka = rng.choice(ks)
            B["ss_a"].append(("s", u, ka))
            if a.alpha > 0:
                nat = [x for x in V.su[u].get("nat", []) if ("s", x) in V.text]
                if nat and rng.random() < a.p_nat:
                    p = rng.choice(nat)
                    B["ss_b"].append(("s", p, rng.choice(V.ks(("s", p)) or [0])))
                else:
                    rest = [k for k in ks if k != ka] or [0]
                    B["ss_b"].append(("s", u, rng.choice(rest)))
    if need_pp:
        runs = (bal_sample(rng, V.runs, lambda r: V.nu[r].get("family") or "none", a.n_pp) if a.fam_balanced
                else rng.sample(V.runs, min(a.n_pp, len(V.runs))))
        for r in runs:
            ks = V.ks(("n", r)) or [0]
            ka = rng.choice(ks)
            B["pp_a"].append(("n", r, ka))
            if a.beta > 0:
                rp = [x for x in V.nu[r].get("runpos", []) if ("n", x) in V.text]
                if rp and rng.random() < a.p_runpos:
                    B["pp_b"].append(("n", rng.choice(rp), 0))
                else:
                    rest = [k for k in ks if k != ka] or [0]
                    B["pp_b"].append(("n", r, rng.choice(rest)))
    return B


def meta_of(V: Views, it):
    v, u, _ = it
    m = V.su[u] if v == "s" else V.nu[u]
    return m


# ---------------------------------------------------------------- hashmlp (X7)
def build_hashmlp(a, nhash):
    import torch.nn as nn

    class HashMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.bag = nn.EmbeddingBag(nhash, a.hash_dim, mode="sum")
            nn.init.normal_(self.bag.weight, std=0.02)
            self.view = nn.Embedding(2, a.hash_dim)
            self.mlp = nn.Sequential(nn.LayerNorm(a.hash_dim), nn.Linear(a.hash_dim, a.hash_dim), nn.GELU(),
                                     nn.Linear(a.hash_dim, a.hash_out))

        def forward(self, idx, off, w, view):
            return self.mlp(self.bag(idx, off, per_sample_weights=w) + self.view(view))
    return HashMLP()


# ---------------------------------------------------------------- main
def main(argv=None):
    a = parse(argv)
    import numpy as np
    import torch
    import torch.nn.functional as F

    M.seed_all(a.seed)
    run = Path(M.new_run_dir(a.runs_dir, "xv-" + a.name))
    log = M.Tee(str(run / "log.txt"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vd = Path(a.views)
    V = Views(vd, log)
    if a.dry_run:
        a.steps, a.eval_every = 6, 3
    if a.frozen:
        a.steps = 0
    for f in ("units.jsonl", "split.json"):
        shutil.copy(vd / f, run / f)
    vcfg = json.load(open(vd / "config.json"))
    cfg = {"kind": "train_xv", "args": vars(a), "git": M.git_hash(), "seed": a.seed, "views": str(vd.resolve()),
           "views_git": vcfg.get("git"), "spec": vcfg.get("spec"), "model": M.MODEL, "revision": M.REVISION,
           "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "host": os.uname().nodename,
           "versions": {"torch": torch.__version__},
           "init_adapter": str(Path(a.init_adapter).resolve()) if a.init_adapter else None,
           "parent_run": str(Path(a.init_adapter).resolve().parent) if a.init_adapter else None}
    json.dump(cfg, open(run / "config.json", "w"), indent=1)
    log(f"run {run}")

    hashmlp = a.encoder == "hashmlp"
    hybrid = a.encoder == "hybrid"
    use_amp = dev.type == "cuda" and not hashmlp
    pre = M.PREFIXES[a.prefix_set]
    hmodel = None
    if hashmlp or hybrid:
        H = np.load(vd / "hash.npz")
        indptr, indices, hdata = H["indptr"], H["indices"], H["data"]
    if hashmlp:
        model = build_hashmlp(a, int(H["nhash"])).to(dev)
        params = list(model.parameters())
        tok = None
        lora_params = params
        groups = [{"params": params, "lr": a.hash_lr, "weight_decay": a.wd}]
    else:
        from peft import LoraConfig, get_peft_model
        tok = M.load_tokenizer()
        model = M.load_model(device=dev)
        if a.frozen:
            for p in model.parameters():
                p.requires_grad_(False)
            lora_params = []
        else:
            if a.init_adapter:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
            else:
                lc = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, bias="none",
                                target_modules=M.ALL_LINEAR_TARGETS)
                model = get_peft_model(model, lc)
            lora_params = [p for n, p in model.named_parameters() if "lora_" in n]
            for p in lora_params:
                p.data = p.data.float()
            model.train()
        groups = [{"params": lora_params, "lr": a.lr, "weight_decay": a.wd}] if lora_params else []
        if hybrid:
            hmodel = build_hashmlp(a, int(H["nhash"])).to(dev)
            groups.append({"params": list(hmodel.parameters()), "lr": a.hash_lr, "weight_decay": a.wd})
    dim = a.hash_out if hashmlp else M.HIDDEN + (a.hash_out if hybrid else 0)
    proto = None
    if a.neg == "proto" and a.gamma > 0:
        proto = torch.nn.Parameter(torch.randn(dim, device=dev) * 0.02)
        groups.append({"params": [proto], "lr": a.hash_lr if hashmlp else 1e-3, "weight_decay": 0.0})
    fproto = None
    if a.w_proto > 0:
        fproto = torch.nn.Parameter(torch.randn(len(proto_classes(a)), dim, device=dev) * 0.02)
        groups.append({"params": [fproto], "lr": a.hash_lr if hashmlp else 1e-3, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups) if groups and a.steps > 0 else None
    all_params = [p for g_ in groups for p in g_["params"]]
    log(f"trainable params {sum(p.numel() for p in all_params) if opt else 0}; encoder {a.encoder} frozen {a.frozen}")
    warm = max(1, int(a.warmup * max(1, a.steps)))

    def lr_at(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, a.steps - warm))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at) if opt else None
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ---- encoders
    tcache = {}

    def toks(it):
        if it not in tcache:
            v, u, k = it
            txt = pre["static" if v == "s" else "net"] + V.text[(v, u)][k]
            tcache[it] = M.tokenize(tok, [txt], a.max_len)[0]
        return tcache[it]

    def hash_inputs(items):
        idx, off, w = [], [], []
        for it in items:
            v, u, k = it
            r = V.row[((v, u), k)]
            lo, hi = indptr[r], indptr[r + 1]
            off.append(len(idx))
            ii = indices[lo:hi]
            ww = np.log1p(hdata[lo:hi])
            ww = ww / max(1e-6, float(np.sqrt((ww ** 2).sum())))
            idx.extend(ii.tolist())
            w.extend(ww.tolist())
        T = lambda x, dt: torch.tensor(x, dtype=dt, device=dev)  # noqa: E731
        view = T([0 if it[0] == "s" else 1 for it in items], torch.long)
        return T(idx, torch.long), T(off, torch.long), T(w, torch.float32), view

    def fwd(seqs):
        ids, mask = M.collate(seqs, tok.pad_token_id, dev)
        return M.pool(model, ids, mask, a.pool)

    def encode_train(items):
        """Rep tensor with grad (hashmlp) or GradCache plan (jina). Returns (reps, plan, seqs)."""
        if hashmlp:
            return model(*hash_inputs(items)), None, None
        seqs = [toks(it) for it in items]
        out = torch.zeros(len(seqs), M.HIDDEN, device=dev)
        plan = []
        with torch.no_grad():
            for b in M.length_batches([len(s) for s in seqs], a.micro_tokens, 10 ** 9):
                st = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out[b] = fwd([seqs[i] for i in b])
                plan.append((b, st))
        return out.requires_grad_(True), plan, seqs

    def backward_cached(plan, seqs, grad):
        for b, st in plan:
            if st is not None:
                torch.cuda.set_rng_state(st, dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                r = fwd([seqs[i] for i in b])
            (r * grad[b]).sum().backward()

    def embed_hash(net, items, bs=256):
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(items), bs):
                out.append(F.normalize(net(*hash_inputs(items[i:i + bs])), dim=-1).cpu().numpy())
        net.train()
        return np.concatenate(out).astype(np.float32)

    def fuse(zj, zh):
        """Hybrid: normalize(concat(normalize(jina), normalize(hash branch)))."""
        return F.normalize(torch.cat([F.normalize(zj.float(), dim=-1), F.normalize(zh.float(), dim=-1)], -1), dim=-1)

    def embed(items, bs=256):
        """No-grad L2-normalized embeddings (numpy fp32) in input order."""
        if not items:
            return np.zeros((0, dim), np.float32)
        if hashmlp:
            return embed_hash(model, items, bs)
        E = M.embed_ids(model, tok, [toks(it) for it in items], dev, a.pool, max_tokens=16384, fp16=use_amp)
        if hybrid:
            E = fuse(torch.from_numpy(E), torch.from_numpy(embed_hash(hmodel, items, bs))).numpy().astype(np.float32)
        return E

    # ---- validation on val-cal
    from evaluate import retrieval
    cal_s = [u for u in V.S if u["part"] == "val" and u["half"] == "cal"]
    cal_n = [u for u in V.N if u["part"] == "val" and u["half"] == "cal" and u["active"]]

    def validate():
        from sklearn.metrics import f1_score, roc_auc_score
        S = embed([("s", u["unit"], 0) for u in cal_s])
        N = embed([("n", u["unit"], 0) for u in cal_n])
        out = {}
        pb = [u for u in cal_s if u["corpus"] == "paired"]
        sk = [u["unit"] for u in pb]
        si = [i for i, u in enumerate(cal_s) if u["corpus"] == "paired"]
        nk = [u["bin"] for u in cal_n]
        r1 = retrieval(S[si], sk, N, nk, [u["isa"] for u in pb], [u["isa"] for u in cal_n])
        r2 = retrieval(N, nk, S[si], sk, [u["isa"] for u in cal_n], [u["isa"] for u in pb])
        out["R"] = 0.5 * ((r1["MRR"] or 0) + (r2["MRR"] or 0))
        y = np.array([u["label"] for u in cal_s])
        sim = S @ S.T
        np.fill_diagonal(sim, -np.inf)
        k = 10
        sm = np.sort(np.where(y[None, :] == 1, sim, -np.inf), axis=1)[:, -k:].mean(1)
        sb = np.sort(np.where(y[None, :] == 0, sim, -np.inf), axis=1)[:, -k:].mean(1)
        out["det"] = float(roc_auc_score(y, sm - sb)) if 0 < y.sum() < len(y) else 0.0
        def fam_vote(classes):
            """Active cal runs labelled by a 10-NN vote over the cal static malware (votes divided by the class
            count of the gallery, so a large class does not win by size). -> (macro-F1, per-class F1, support)."""
            lab = [i for i, u in enumerate(cal_s) if u["label"] == 1 and u["family"] in classes]
            nl = [j for j, u in enumerate(cal_n) if u["family"] in classes]
            if not lab or not nl:
                return 0.0, {}, {}
            ys = np.array([classes.index(cal_s[i]["family"]) for i in lab])
            prior = np.maximum(np.bincount(ys, minlength=len(classes)), 1)
            sims = N[nl] @ S[lab].T
            top = np.argsort(-sims, axis=1, kind="stable")[:, :k]
            votes = np.zeros((len(nl), len(classes)))
            for q in range(len(nl)):
                np.add.at(votes[q], ys[top[q]], np.maximum(sims[q, top[q]], 0) + 1e-6)
            pred = (votes / prior).argmax(1)
            yt = np.array([classes.index(cal_n[j]["family"]) for j in nl])
            pc = f1_score(yt, pred, labels=list(range(len(classes))), average=None, zero_division=0)
            sup = np.bincount(yt, minlength=len(classes))
            present = sup > 0
            return (float(pc[present].mean()), {c: round(float(v), 4) for c, v in zip(classes, pc)},
                    {c: int(n) for c, n in zip(classes, sup)})
        # Family score: gafgyt, mirai, tsunami. hajime has no train member (open set) and is left out.
        out["fam"], out["fam_per_class"], out["fam_support"] = fam_vote(["gafgyt", "mirai", "tsunami"])
        out["fam2"] = fam_vote(["gafgyt", "mirai"])[0]
        # R on a 190-query subsample (same size as the D-small cal half), for comparison with D-small
        rs = random.Random(0)
        qi = sorted(rs.sample(range(len(pb)), min(190, len(pb))))
        keep = {sk[i] for i in qi}
        nj = [j for j, x in enumerate(nk) if x in keep]
        if qi and nj:
            r3 = retrieval(S[si][qi], [sk[i] for i in qi], N[nj], [nk[j] for j in nj], [pb[i]["isa"] for i in qi],
                           [cal_n[j]["isa"] for j in nj])
            out["R190_s2p"] = r3["MRR"]
        out["score"] = float(np.mean([out["R"], out["det"], out["fam"]]))
        out["s2p"], out["p2s"] = r1["MRR"], r2["MRR"]
        return out

    # ---- loss pieces
    def fn_drop(ma, mb, same_unit_pos):
        """Bool [na, nb]: non-positive pairs that leave the denominator (same campaign or family)."""
        na, nb = len(ma), len(mb)
        d = torch.zeros(na, nb, dtype=torch.bool, device=dev)
        if a.fn_mask == "none":
            return d
        if a.fn_mask in ("campaign", "both"):
            ca = [m.get("campaign", "none") for m in ma]
            cb = [m.get("campaign", "none") for m in mb]
            d |= torch.tensor([[x != "none" and x == y for y in cb] for x in ca], dtype=torch.bool, device=dev)
        if a.fn_mask in ("family", "both"):
            fa = [m.get("family", "") if m.get("label", 1) == 1 else "" for m in ma]
            fb = [m.get("family", "") if m.get("label", 1) == 1 else "" for m in mb]
            d |= torch.tensor([[x != "" and x == y for y in fb] for x in fa], dtype=torch.bool, device=dev)
        return d & ~same_unit_pos

    def nce(za, zb, ma, mb, scale):
        n = len(za)
        if n == 0:
            return torch.zeros((), device=dev)
        pos = torch.eye(n, dtype=torch.bool, device=dev)
        logits = za @ zb.T * scale
        drop = fn_drop(ma, mb, pos)
        lg = logits.masked_fill(drop, float("-inf"))
        return 0.5 * (multi_pos_nce(lg, pos) + multi_pos_nce(lg.T, pos.T))

    # ---- training
    logf = open(run / "train_log.jsonl", "a")
    best, best_step, bad, best_state = -1.0, 0, 0, None
    step_s = []
    t0 = time.time()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    scale = 1.0 / a.tau

    def state():
        if hashmlp:
            return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        st = [p.detach().float().cpu().clone() for p in lora_params]
        if hybrid:
            return st, {k: v.detach().cpu().clone() for k, v in hmodel.state_dict().items()}
        return st

    def load_state(st):
        with torch.no_grad():
            if hashmlp:
                model.load_state_dict(st)
            else:
                if hybrid:
                    st, hst = st
                    hmodel.load_state_dict(hst)
                for p, v in zip(lora_params, st):
                    p.copy_(v.to(p.device))

    step = 0
    if a.init_adapter and opt is not None:  # T2: the parent adapter is the step-0 candidate
        model.eval()
        m = validate()
        model.train()
        best, best_step, best_state = m["score"], 0, state()
        logf.write(json.dumps({"step": 0, "eval": m, "best": best, "improved": True, "init_adapter": True}) + "\n")
        logf.flush()
        log(f"eval step 0 (init adapter): cal R {m['R']:.4f} (s2p {m['s2p']:.4f} p2s {m['p2s']:.4f}) det {m['det']:.4f} "
            f"fam {m['fam']:.4f} score {m['score']:.4f}")
    while step < a.steps:
        ts = time.time()
        rng = random.Random(a.seed * 1000003 + step)
        B = make_batch(V, a, rng)
        slots = [k for k in ("sp_s", "ss_a", "ss_b", "sp_n", "pp_a", "pp_b") if B[k]]
        s_items = [it for k in slots if k.startswith(("sp_s", "ss")) for it in B[k]]
        n_items = [it for k in slots if k.startswith(("sp_n", "pp")) for it in B[k]]
        Rs, plan_s, seq_s = encode_train(s_items)
        Rn, plan_n, seq_n = encode_train(n_items)
        if hybrid:
            Zs, Zn = fuse(Rs, hmodel(*hash_inputs(s_items))), fuse(Rn, hmodel(*hash_inputs(n_items)))
        else:
            Zs, Zn = F.normalize(Rs.float(), dim=-1), F.normalize(Rn.float(), dim=-1)
        Z, ofs = {}, 0
        for k in ("sp_s", "ss_a", "ss_b"):
            Z[k] = Zs[ofs:ofs + len(B[k])]
            ofs += len(B[k])
        ofs = 0
        for k in ("sp_n", "pp_a", "pp_b"):
            Z[k] = Zn[ofs:ofs + len(B[k])]
            ofs += len(B[k])
        Mt = {k: [meta_of(V, it) for it in B[k]] for k in B}
        zero = torch.zeros((), device=dev)
        L = {"sp": zero, "ss": zero, "pp": zero, "neg": zero, "fam": zero, "proto": zero}
        if a.w_sp > 0 and B["sp_s"]:
            L["sp"] = nce(Z["sp_s"], Z["sp_n"], Mt["sp_s"], Mt["sp_s"], scale)  # run meta = binary meta
        if a.alpha > 0 and B["ss_b"]:
            L["ss"] = nce(Z["ss_a"], Z["ss_b"], Mt["ss_a"], Mt["ss_a"], scale)
        if a.beta > 0 and B["pp_b"]:
            L["pp"] = nce(Z["pp_a"], Z["pp_b"], Mt["pp_a"], Mt["pp_a"], scale)
        st_keys = [k for k in ("sp_s", "ss_a", "ss_b") if B[k]]
        nt_keys = [k for k in ("sp_n", "pp_a", "pp_b") if B[k]]
        z_all = torch.cat([Z[k] for k in st_keys + nt_keys])
        m_all = [m for k in st_keys + nt_keys for m in Mt[k]]
        is_static = torch.tensor([k in st_keys for k in st_keys + nt_keys for _ in B[k]], device=dev)
        if a.gamma > 0:
            y = torch.tensor([m["label"] for m in m_all], device=dev)
            if a.neg == "supcon":
                L["neg"] = supcon(z_all, y, a.tau)
            else:
                c = F.normalize(proto, dim=-1)
                cos = z_all @ c
                lb = torch.relu(a.margin_b - cos[y == 0]).mean() if (y == 0).any() else zero
                lm = torch.relu(cos[y == 1] - a.margin_m).mean() if (y == 1).any() else zero
                L["neg"] = lb + lm
        yf = torch.tensor([fam_label(a, m, st) for m, st in zip(m_all, is_static.tolist())], device=dev)
        if a.lam > 0:
            if a.fam_hard != 1.0:
                fam_n = [m.get("family", "") for m in m_all]
                isa = [m.get("isa", "") for m in m_all]
                hard = [[{fam_n[i], fam_n[j]} == {"mirai", "gafgyt"} and isa[i] == isa[j] for j in range(len(m_all))]
                        for i in range(len(m_all))]
                logw = torch.tensor(hard, device=dev, dtype=torch.float32) * math.log(a.fam_hard)
                L["fam"] = supcon_w(z_all, yf, a.tau, logw)
            else:
                L["fam"] = supcon(z_all, yf, a.tau)
        yp = torch.tensor([proto_label(a, m, st) for m, st in zip(m_all, is_static.tolist())], device=dev)
        if fproto is not None and (yp >= 0).any():
            lg = z_all[yp >= 0] @ F.normalize(fproto, dim=-1).T / a.proto_tau
            L["proto"] = F.cross_entropy(lg, yp[yp >= 0])
        loss = (a.w_sp * L["sp"] + a.alpha * L["ss"] + a.beta * L["pp"] + a.gamma * L["neg"] + a.lam * L["fam"]
                + a.w_proto * L["proto"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if not hashmlp:
            if Rs.grad is not None:
                backward_cached(plan_s, seq_s, Rs.grad.detach())
            if Rn.grad is not None:
                backward_cached(plan_n, seq_n, Rn.grad.detach())
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(all_params, a.clip)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        dt = time.time() - ts
        step_s.append(dt)
        rec = {"step": step, "loss": round(loss.item(), 5), **{f"L_{k}": round(float(v), 5) for k, v in L.items()},
               "n_static": len(s_items), "n_net": len(n_items), "lr": sched.get_last_lr()[0],
               "grad_norm": round(float(gn), 4), "amp_scale": scaler.get_scale(), "s": round(dt, 2),
               "t": round(time.time() - t0, 1),
               "mem_gb": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if dev.type == "cuda" else None}
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        if step <= 3 or step % 10 == 0 or a.dry_run:
            log(" ".join(f"{k}={v}" for k, v in rec.items()))
        if step % a.eval_every == 0 or step == a.steps:
            m = validate()
            imp = m["score"] > best
            if imp:
                best, best_step, bad, best_state = m["score"], step, 0, state()
            else:
                bad += 1
            logf.write(json.dumps({"step": step, "eval": m, "best": best, "improved": imp}) + "\n")
            logf.flush()
            log(f"eval step {step}: cal R {m['R']:.4f} (s2p {m['s2p']:.4f} p2s {m['p2s']:.4f}) det {m['det']:.4f} "
                f"fam {m['fam']:.4f} {m.get('fam_per_class')} fam2 {m.get('fam2', 0):.4f} R190 {m.get('R190_s2p') or 0:.4f} "
                f"score {m['score']:.4f} best {best:.4f}@{best_step}")
            if bad >= a.patience:
                log("early stop")
                break
    train_s = round(time.time() - t0, 1)
    peak = round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if dev.type == "cuda" else None
    if best_state is not None:
        load_state(best_state)
    if hashmlp:
        torch.save({"state": model.state_dict(), "args": vars(a)}, run / "model.pt")
    elif not a.frozen:
        model.save_pretrained(str(run / "adapter"))
        if hybrid:
            torch.save({"state": hmodel.state_dict(), "args": vars(a)}, run / "model_hash.pt")
    if proto is not None:
        torch.save({"proto": proto.detach().cpu()}, run / "proto.pt")
    if fproto is not None:
        torch.save({"family_prototypes": fproto.detach().cpu(), "classes": proto_classes(a)}, run / "family_proto.pt")
    # ---- final embeddings: base texts of all units
    t1 = time.time()
    m0 = validate()
    S_units = [u["unit"] for u in V.S if ("s", u["unit"]) in V.text]
    N_units = [u["unit"] for u in V.N if ("n", u["unit"]) in V.text]
    if a.limit_embed:
        S_units, N_units = S_units[: a.limit_embed], N_units[: a.limit_embed]
    for v, units in (("static", S_units), ("net", N_units)):
        E = embed([("s" if v == "static" else "n", u, 0) for u in units])
        np.save(run / f"emb_{v}.npy", E)
        json.dump(units, open(run / f"ids_{v}.json", "w"))
        if not hashmlp:
            json.dump([len(toks(("s" if v == "static" else "n", u, 0))) for u in units], open(run / f"ntok_{v}.json", "w"))
    done = {"steps": step, "best_step": best_step, "best_cal_score": best, "cal_final": m0, "train_s": train_s,
            "s_per_step_mean": round(float(np.mean(step_s)), 3) if step_s else None,
            "s_per_step_median": round(float(np.median(step_s)), 3) if step_s else None,
            "peak_mem_gb": peak, "embed_s": round(time.time() - t1, 1),
            "n_emb": {"static": len(S_units), "net": len(N_units)}}
    logf.close()
    json.dump(done, open(run / "done.json", "w"), indent=1)
    log(f"done: {json.dumps(done)}")
    print(run)


if __name__ == "__main__":
    main()
