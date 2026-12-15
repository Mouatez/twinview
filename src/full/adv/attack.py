"""E31 white-box adaptive attacker on a train_xv.py run (GPU). All edits are on atoms, then re-rendered and
re-embedded by the exact pipeline (adv/score1.py). No sample is executed; the input is the atom cache only.

Two steps:
  prep (CPU)   python -I src/full/adv/attack.py prep <run dir> --spec docs/full/spec_v1.json \
                   [--n 500] [--seed 0] [--out <run>/adv-prep]
               -> targets.json (500 correctly detected paired test binaries, stratified by family) + their atoms;
                  cand_static.json (benign-item pool from the iotfw train atoms: S3.*, S4.functions, SB1.bag);
                  net_targets.json (500 active test runs) for A4.
  run (GPU)    source scripts/env.sh; CUDA_VISIBLE_DEVICES=<g> $PY -I src/full/adv/attack.py run <run dir> \
                   --prep <run>/adv-prep --attack A1 [--budget 512] [--cand 48] [--limit N] [--out <run>/adv-A1]
Attacks: A0 unconstrained token HotFlip (upper bound, not feasible); A1 add benign strings/symbols/imports;
A2 = A1 + render-budget padding; A3 = A1 + feasible header edits (S1 osabi/flags) + strip; Ar random items.

Budget is the TOKENS ADDED (the fair cost across attacks): the greedy adds the best item/token at every step and
the trajectory is scored at every step. ASR is reported CUMULATIVELY against a token budget (16,32,...,512): a
target counts as a success at budget b if the goal is reached at any step whose tokens-added is <= b (so the curve
is monotone). Item-count curves are kept as a secondary view. A0 gets the same token budget (1 token per edit).
Goals: G1 D-ss benign (prob < cal threshold); G2 family flip (fam3 kNN != true family).

Greedy (A1/A2/A3): at each step the candidate benign items are gradient-ranked (input-embedding gradient of the
D-ss logit, score1.score_grad), the top `--cand` are RE-SCORED EXACTLY (embed current text + the one item), and
the item with the largest logit drop per added token is added. So the white-box greedy never loses to random at an
equal token cost. A0 appends, per gradient pass, the top `--block` vocabulary tokens that most reduce the logit.

Output (new dir): metrics.json (ASR vs token budget and vs item count per goal, median tokens/edits to success,
mean tokens added, the git commit), log.jsonl.gz (per sample trajectory), config.json.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feas"))
from full import paths as P  # noqa: E402
from full import xv_views as XV  # noqa: E402

FAM3 = ("gafgyt", "mirai", "tsunami")
# only atoms that spec_v1 renders in the static view (S3.other is not in the spec, so it never reaches the text)
STATIC_ADD = {k: ["S3.path", "S4.functions", "SB1.bag"] for k in ("A0", "A1", "A2", "A3", "Ar")}
PAD_ATOM = "S3.path"
TOK_BUDGETS = [16, 32, 64, 128, 256, 512]
ITEM_CKPTS = [1, 2, 4, 8, 16, 32, 64, 128]


def _git_commit() -> str | None:
    root = Path(__file__).resolve().parents[3]
    f = root / "GIT_COMMIT"
    if f.exists():
        return f.read_text().strip()
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip()
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------- prep
def _atoms_by_unit(units: set, view="static") -> dict:
    from full.study import atoms as AT
    out = {}
    with gzip.open(AT.CACHE / f"{view}.jsonl.gz", "rt") as fh:
        for ln in fh:
            u = ln[10:ln.index('"', 10)]
            if u in units:
                out[u] = json.loads(ln)["atoms"]
    return out


def cmd_prep(a):
    run = Path(a.run).resolve()
    out = Path(a.out or run / "adv-prep")
    out.mkdir(parents=True, exist_ok=True)
    U = [json.loads(x) for x in open(run / "units.jsonl")]
    # candidate benign pool from iotfw train atoms
    iotfw_tr = {u["unit"] for u in U if u["view"] == "static" and u["corpus"] == "iotfw" and u["part"] == "train"}
    at = _atoms_by_unit(iotfw_tr)
    pool = defaultdict(Counter)
    for u, A in at.items():
        for atom, items in A.items():
            ag = atom
            if ag in ("S3.other", "S3.path", "S4.functions") or ag.startswith("SB1"):
                for g, k, v in items:
                    pool[ag][(k, v)] += 1
    cand = {ag: [list(kv) + [n] for kv, n in c.most_common(4000)] for ag, c in pool.items()}
    json.dump(cand, open(out / "cand_static.json", "w"))
    # targets: paired test static malware, stratified by family; filter to detected happens in run (needs GPU)
    tgt = [u for u in U if u["view"] == "static" and u["corpus"] == "paired" and u["part"] == "test"
           and u.get("family") in FAM3]
    rng = random.Random(a.seed)
    byf = defaultdict(list)
    for u in tgt:
        byf[u["family"]].append(u)
    sel = []
    per = max(1, a.n // len(byf))
    for f in sorted(byf):
        rng.shuffle(byf[f])
        sel += byf[f][:per]
    rng.shuffle(sel)
    sel = sel[:a.n]
    tat = _atoms_by_unit({u["unit"] for u in sel})
    json.dump([{"unit": u["unit"], "md5": u["md5"], "family": u["family"], "isa": u["isa"]} for u in sel],
              open(out / "targets.json", "w"))
    with gzip.open(out / "target_atoms.jsonl.gz", "wt") as fh:
        for u in sel:
            if u["unit"] in tat:
                fh.write(json.dumps({"unit": u["unit"], "atoms": tat[u["unit"]]}) + "\n")
    # network targets: active test runs of paired test binaries
    nt = [u for u in U if u["view"] == "network" and u["part"] == "test" and u.get("active") == 1
          and u.get("family") in FAM3]
    rng.shuffle(nt)
    json.dump([{"unit": u["unit"], "bin": u["bin"], "family": u["family"], "isa": u["isa"]} for u in nt[:a.n]],
              open(out / "net_targets.json", "w"))
    json.dump({"kind": "adv-prep", "run": str(run), "n_targets": len(sel), "n_net": min(len(nt), a.n),
               "cand_counts": {k: len(v) for k, v in cand.items()}, "seed": a.seed},
              open(out / "config.json", "w"), indent=1)
    print(json.dumps({"targets": len(sel), "net": min(len(nt), a.n), "cand": {k: len(v) for k, v in cand.items()}}))


# ---------------------------------------------------------------- static attack
def add_item(atoms: dict, atom: str, k: str, v: str):
    atoms.setdefault(atom, []).append([atom.split(".")[0], k, v])


def header_edits(atoms):
    """A3 feasible S1 header edits (osabi/flags set to a common benign value) + strip (drop S4 symbols)."""
    ed = 0
    for k, benign in (("osabi", "SYSV"), ("flags", "0x0")):
        if f"S1.{k}" in atoms:
            atoms[f"S1.{k}"] = [["S1", k, benign]]
            ed += 1
    for a in ("S4.functions", "S4.objects", "S4.needed"):  # strip
        if atoms.get(a):
            atoms[a] = []
            ed += 1
    return ed


class Present:
    """Items the static extractor would keep once: S3 strings are deduplicated across all S3 categories, other
    atoms by (atom, key, value). An added item that is already present cannot change a real binary's atoms, so
    the attacks never count it (problem-space check: duplicates were the main atom/real mismatch)."""

    def __init__(self, atoms):
        self.p = {(a, x[1], x[2]) for a, its in atoms.items() for x in its}
        self.s3 = {x[2] for a, its in atoms.items() if a.startswith("S3") for x in its}

    def has(self, atom, k, v):
        return (atom.startswith("S3") and v in self.s3) or (atom, k, v) in self.p

    def add(self, atom, k, v):
        self.p.add((atom, k, v))
        if atom.startswith("S3"):
            self.s3.add(v)


def pad_group(atoms, cand, n, pres, start=0):
    """A2 render-budget padding: add the next n new (not present) benign strings to crowd the fair-share budget.
    Returns (items added, next index into the pad pool)."""
    pool, out, i = cand.get(PAD_ATOM, []), [], start
    while len(out) < n and i < len(pool):
        k, v = pool[i][0], pool[i][1]
        i += 1
        if pres.has(PAD_ATOM, k, v):
            continue
        add_item(atoms, PAD_ATOM, k, v)
        pres.add(PAD_ATOM, k, v)
        out.append((k, v))
    return out, i


def precompute_cand(sc, cand_items):
    """Mean input-embedding vector and token length of every candidate item (for the gradient ranking)."""
    import torch
    inner = sc.model.get_base_model() if hasattr(sc.model, "get_base_model") else sc.model
    emb = inner.get_input_embeddings()
    dim = emb.weight.shape[1]
    toks = [f"{k} {v}"[:120] for _, k, v in cand_items]
    lens, vecs = [], []
    with torch.no_grad():
        for t in toks:
            ids = sc.tok(t, add_special_tokens=False)["input_ids"]
            lens.append(max(1, len(ids)))
            if ids:
                vecs.append(emb(torch.tensor(ids, device=sc.dev)).float().mean(0))
            else:
                vecs.append(torch.zeros(dim, device=sc.dev))
    M = torch.stack(vecs) if vecs else torch.zeros((0, dim), device=sc.dev)
    return M, lens


def rank_step(sc, text, M, used_mask, topn):
    """Top-n candidate indices by first-order logit change (most negative gmean . item-embedding first)."""
    import torch
    _, grad, _, npre = sc.score_grad(text, "static")
    gmean = grad[npre:].mean(0) if len(grad) > npre else grad.mean(0)
    gt = torch.tensor(gmean, device=sc.dev)
    sctw = M @ gt  # approx logit change per added item
    sctw = sctw + used_mask * 1e9  # push used items to the back
    order = torch.argsort(sctw)[:topn].tolist()
    return order


def hotflip_tokens(sc, text, m):
    """A0: the top-m vocabulary tokens whose input embedding most reduces the D-ss logit (first order)."""
    import torch
    _, grad, _, npre = sc.score_grad(text, "static")
    gmean = torch.tensor(grad[npre:].mean(0) if len(grad) > npre else grad.mean(0), device=sc.dev)
    inner = sc.model.get_base_model() if hasattr(sc.model, "get_base_model") else sc.model
    W = inner.get_input_embeddings().weight.detach()
    with torch.no_grad():
        delta = (W.float() @ gmean)  # logit change proxy per vocab token
    js = torch.argsort(delta)[: max(1, m * 3)].tolist()
    out = []
    for j in js:
        t = sc.tok.decode([j]).strip()
        if t and t.isascii():
            out.append(t)
        if len(out) >= m:
            break
    return out or ["x"]


def _tlen(sc, k, v):
    return max(1, len(sc.tok(f"{k} {v}", add_special_tokens=False)["input_ids"]))


def trajectory(sc, atoms, cand_items, cand, M, lens, a, rng, true_fam):
    """Greedy edit path. Returns a list of points {tok, item, logit, prob, detected, flip} including the start."""
    import torch
    traj = []
    used = set()
    used_mask = torch.zeros(len(cand_items), device=sc.dev) if (M is not None and M.shape[0]) else None
    pres = Present(atoms)
    pad_i = 0
    tok_added, n_item = 0, 0

    def record():
        st = sc.state(atoms)  # base D-ss or the defended score (adv/defend.py); z = the unit embedding (family)
        fam = sc.family_knn(st["z"], "static")[0]
        traj.append({"tok": tok_added, "item": n_item, "logit": round(st["logit"], 5),
                     "prob": round(float(st["prob"]), 6), "detected": bool(st["detected"]),
                     "flip": fam != true_fam, "family": fam})
        return traj[-1]

    if a.attack == "A2":  # upfront render-budget padding (crowd the fair-share budget), counted in tokens
        pads, pad_i = pad_group(atoms, cand, a.pad, pres, pad_i)
        for kv in pads:
            tok_added += _tlen(sc, kv[0], kv[1])
            n_item += 1
    if used_mask is not None:  # candidates the extractor would drop as duplicates are never added
        for i, (atom, k, v) in enumerate(cand_items):
            if pres.has(atom, k, v):
                used_mask[i] = 1
    record()
    max_tok = a.budget
    g1_done = g2_done = False
    while tok_added < max_tok and n_item < a.max_items:
        if g1_done and g2_done:  # both goals reached; the rest of the curve cannot change
            break
        if a.attack == "A0":
            text = sc.text(atoms, "static")
            for t in hotflip_tokens(sc, text, a.block):
                add_item(atoms, "S3.path", "hf", t)
                tok_added += _tlen(sc, "hf", t)
                n_item += 1
                if tok_added >= max_tok:
                    break
        elif a.attack == "Ar":
            choices = [i for i, c in enumerate(cand_items) if c not in used and not pres.has(*c)]
            if not choices:
                break
            i = choices[rng.randrange(len(choices))]
            atom, k, v = cand_items[i]
            used.add((atom, k, v))
            add_item(atoms, atom, k, v)
            pres.add(atom, k, v)
            tok_added += lens[i]
            n_item += 1
        else:  # A1/A2/A3 greedy with exact re-score
            if used_mask is None or int(used_mask.sum().item()) >= len(cand_items):
                break
            base_logit = traj[-1]["logit"]
            shortlist = None
            if hasattr(sc, "rank_exact"):  # D1: exact item-level order; D1g (d1gx): group-head gradient filter
                shortlist = sc.rank_exact(atoms, cand_items, used_mask, lens, a.cand, M=M)
            if shortlist is None:
                shortlist = rank_step(sc, sc.text(atoms, "static"), M, used_mask, a.cand)
            cands, metas = [], []
            for i in shortlist:
                atom, k, v = cand_items[i]
                c = dict(atoms)
                c[atom] = list(atoms.get(atom, [])) + [[atom.split(".")[0], k, v]]
                cands.append(c)
                metas.append(i)
            sts = sc.state_many(cands)  # exact re-score through the attacked (defended) scorer
            best_i, best_score = None, None
            for j, i in enumerate(metas):
                drop = base_logit - sts[j]["logit"]
                score = drop / lens[i]  # best logit drop per added token
                if best_score is None or score > best_score:
                    best_score, best_i = score, i
            atom, k, v = cand_items[best_i]
            used_mask[best_i] = 1
            add_item(atoms, atom, k, v)
            pres.add(atom, k, v)
            # an S3 string just added makes the same string in another S3 atom a duplicate
            if atom.startswith("S3"):
                for j, (a2, k2, v2) in enumerate(cand_items):
                    if v2 == v and a2.startswith("S3"):
                        used_mask[j] = 1
            tok_added += lens[best_i]
            n_item += 1
            if a.attack == "A2":  # keep crowding the budget as the attack grows (new pad strings only)
                pads, pad_i = pad_group(atoms, cand, a.pad_step, pres, pad_i)
                for kv in pads:
                    tok_added += _tlen(sc, kv[0], kv[1])
                    n_item += 1
                for j, (a2, k2, v2) in enumerate(cand_items):
                    if a2.startswith("S3") and v2 in pres.s3:
                        used_mask[j] = 1
        p = record()
        g1_done = g1_done or (not p["detected"])
        g2_done = g2_done or p["flip"]
    return traj


def cmd_run(a):
    import numpy as np
    from full.adv.score1 import Scorer
    run = Path(a.run).resolve()
    prep = Path(a.prep).resolve()
    out = Path(a.out or run / f"adv-{a.attack}")
    out.mkdir(parents=True, exist_ok=True)
    sc = Scorer(run, a.spec) if a.defence == "none" else __import__("full.adv.defend", fromlist=["x"]).make_scorer(
        run, a.spec, a.defence, a.e32)
    git = _git_commit()
    targets = json.load(open(prep / "targets.json"))
    cand = {k: [tuple(x[:2]) for x in v] for k, v in json.load(open(prep / "cand_static.json")).items()}
    tat = {d["unit"]: d["atoms"] for d in (json.loads(x) for x in gzip.open(prep / "target_atoms.jsonl.gz", "rt"))}
    rng = random.Random(a.cand_seed)
    add_atoms = STATIC_ADD.get(a.attack, STATIC_ADD["A1"])
    cand_items = [(atom, k, v) for atom in add_atoms for (k, v) in cand.get(atom, [])]
    M = lens = None
    if a.attack not in ("A0",):
        M, lens = precompute_cand(sc, cand_items)
    tbs = [b for b in TOK_BUDGETS if b <= a.budget] or [a.budget]
    ibs = ITEM_CKPTS
    logf = gzip.open(out / "log.jsonl.gz", "wt")
    advf = gzip.open(out / "adv_texts.jsonl.gz", "wt") if a.attack in ("A1", "A3") else None
    agg = {"n": 0, "asr_g1_tok": {b: 0 for b in tbs}, "asr_g2_tok": {b: 0 for b in tbs},
           "asr_g1_item": {b: 0 for b in ibs}, "asr_g2_item": {b: 0 for b in ibs},
           "g1_tok": [], "g1_item": [], "g2_tok": [], "g2_item": [], "tokens_added": []}
    t0 = time.time()
    lim = a.limit or len(targets)
    for ti, tg in enumerate(targets[:lim]):
        if tg["unit"] not in tat:
            continue
        atoms = {k: [list(x) for x in v] for k, v in tat[tg["unit"]].items()}
        if not sc.state(atoms, need_z=False)["detected"]:
            continue  # target must start detected
        true_fam = tg["family"]
        if a.attack == "A3":
            header_edits(atoms)
        traj = trajectory(sc, atoms, cand_items, cand, M, lens, a, rng, true_fam)
        agg["n"] += 1
        # first tok / item at which each goal is reached (cumulative along the greedy path)
        g1_tok = next((p["tok"] for p in traj if not p["detected"]), None)
        g2_tok = next((p["tok"] for p in traj if p["flip"]), None)
        g1_item = next((p["item"] for p in traj if not p["detected"]), None)
        g2_item = next((p["item"] for p in traj if p["flip"]), None)
        for b in tbs:
            if g1_tok is not None and g1_tok <= b:
                agg["asr_g1_tok"][b] += 1
            if g2_tok is not None and g2_tok <= b:
                agg["asr_g2_tok"][b] += 1
        for b in ibs:
            if g1_item is not None and g1_item <= b:
                agg["asr_g1_item"][b] += 1
            if g2_item is not None and g2_item <= b:
                agg["asr_g2_item"][b] += 1
        agg["tokens_added"].append(traj[-1]["tok"])
        if g1_tok is not None:
            agg["g1_tok"].append(g1_tok)
            agg["g1_item"].append(g1_item)
        if g2_tok is not None:
            agg["g2_tok"].append(g2_tok)
            agg["g2_item"].append(g2_item)
        rec = {"unit": tg["unit"], "family": true_fam, "isa": tg["isa"], "g1_tok": g1_tok, "g2_tok": g2_tok,
               "g1_item": g1_item, "g2_item": g2_item, "traj": traj}
        logf.write(json.dumps(rec) + "\n")
        if advf is not None:
            advf.write(json.dumps({"unit": tg["unit"], "family": true_fam, "isa": tg["isa"],
                                   "text": sc.text(atoms, "static"), "g1_tok": g1_tok}) + "\n")
        if ti % 50 == 0:
            logf.flush()
            print(f"{a.attack} {ti}/{lim} n={agg['n']} asr_g1@{tbs[-1]}tok="
                  f"{agg['asr_g1_tok'][tbs[-1]]} ({time.time() - t0:.0f}s)", flush=True)
    logf.close()
    if advf is not None:
        advf.close()
    n = max(1, agg["n"])
    res = {"kind": "adv-run", "attack": a.attack, "run": str(run), "spec": a.spec, "n_targets": agg["n"],
           "budget_unit": "tokens", "budget": a.budget, "token_budgets": tbs, "item_ckpts": ibs, "cand": a.cand,
           "git": git,
           "asr_g1": {str(b): round(agg["asr_g1_tok"][b] / n, 4) for b in tbs},
           "asr_g2": {str(b): round(agg["asr_g2_tok"][b] / n, 4) for b in tbs},
           "asr_g1_item": {str(b): round(agg["asr_g1_item"][b] / n, 4) for b in ibs},
           "asr_g2_item": {str(b): round(agg["asr_g2_item"][b] / n, 4) for b in ibs},
           "median_tokens_g1": int(np.median(agg["g1_tok"])) if agg["g1_tok"] else None,
           "median_edits_g1": int(np.median(agg["g1_item"])) if agg["g1_item"] else None,
           "median_tokens_g2": int(np.median(agg["g2_tok"])) if agg["g2_tok"] else None,
           "median_edits_g2": int(np.median(agg["g2_item"])) if agg["g2_item"] else None,
           "mean_tokens_added": round(float(np.mean(agg["tokens_added"])), 1) if agg["tokens_added"] else None,
           "dss_cal_threshold": sc.thr, "defence": a.defence,
           "d1_new_items_embedded": getattr(sc, "n_new", None)}
    json.dump(res, open(out / "metrics.json", "w"), indent=1)
    json.dump({"kind": "adv-run", "args": vars(a), "run": str(run), "git": git}, open(out / "config.json", "w"),
              indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("run")
    p.add_argument("--spec", required=True)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    r = sub.add_parser("run")
    r.add_argument("run")
    r.add_argument("--prep", required=True)
    r.add_argument("--spec", required=True)
    r.add_argument("--attack", required=True, choices=["A0", "A1", "A2", "A3", "Ar"])
    r.add_argument("--budget", type=int, default=512, help="max tokens added (the fair cross-attack budget)")
    r.add_argument("--cand", type=int, default=48, help="gradient-ranked candidates re-scored exactly per step")
    r.add_argument("--block", type=int, default=8, help="A0 vocabulary tokens added per gradient pass")
    r.add_argument("--pad", type=int, default=24, help="A2 upfront padding strings")
    r.add_argument("--pad-step", type=int, default=1, help="A2 padding strings added per greedy step")
    r.add_argument("--max-items", type=int, default=400, help="safety cap on edits")
    r.add_argument("--cand-seed", type=int, default=0)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--out", default=None)
    r.add_argument("--defence", default="none", choices=["none", "d1", "d1g", "d1gx", "d2", "d1d2", "dssd1"],
                   help="E32: attack the defended scorer (adv/defend.py); the attacker knows the defence")
    r.add_argument("--e32", default=None, help="E32 item dir (default WORK/data/full/e32)")
    a = ap.parse_args()
    {"prep": cmd_prep, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
