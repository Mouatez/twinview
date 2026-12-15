"""E27 attribution on a train_xv.py encoder: atom-group / atom occlusion, token occlusion, integrated gradients,
signature check.

Two steps (the GPU python has no pyelftools, so the texts are made in the CPU env):
    nix-shell nix/cpu.nix --run 'python -I src/full/explain/attrib.py prep <run dir> [--n 200] [--seed 0]'
    source scripts/env.sh; export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
    CUDA_VISIBLE_DEVICES=<free gpu> $PY -I src/full/explain/attrib.py run <run dir>/explain-<k> [--ig-steps 32]
        [--window 8] [--topk 20] [--cpu]

Samples (prep): test paired binaries with an active run, family in gafgyt / mirai / tsunami, stratified by family
(seeded), n samples; each sample = (static unit, its first active run). Texts with the run's spec (xv_views.py
masked_items + render, atoms of the views atom cache): base text; "group:<G>" = base minus one atom group;
"atom:<A>" = base minus one atom (only for groups with > 1 atom).
Targets (run): partner = the run's own embedding of the other view of the pair (emb_static / emb_net);
proto = the normalized mean of the run's fit static malware embeddings of the sample family. Score =
cos(z(text), target); drop = score(base) - score(occluded).
  occlusion  group and atom drop, both targets, both views
  token occ. delete a window of --window tokens (stride = window) of the base text (prefix kept), score drop;
             token score = drop of its window (partner target)
  IG         integrated gradients on the input embeddings (implemented here, no captum): baseline = the pad-token
             embedding at every text position (prefix kept), --ig-steps Riemann midpoints; token attribution =
             sum over dims of (x - x0) * mean gradient of the partner score; completeness error |sum attr -
             (f(x) - f(x0))| reported
  signature  top --topk tokens (IG, and token occlusion) -> the word around each token (char offsets) ->
             match against SIGNATURES (telnet ports 23/2323, Mirai/Gafgyt attack commands, scanner and loader
             strings, default credentials, Mirai/Gafgyt/Tsunami source function names as in msrc); share of
             top tokens that match vs the share over all tokens of the text (base rate), per view.
             Note: spec v1 masks family aliases (<fam>) and C2 (IPs, domains), so these are not markers.
Output (new dir, never reused): <run>/explain[-2, ...]/ prep: config.json, samples.json, occl.jsonl.gz
(sample, view, occl, text); run: run_config.json, occlusion.jsonl (scores per text), tokens.jsonl.gz
(per sample and view: tokens, word, group, IG, token-occlusion drop), summary.json, log.txt.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feas"))

FAM3 = ("gafgyt", "mirai", "tsunami")
SIGNATURES = {
    "telnet_port": r"^(?:23|2323)$",
    "attack_cmd": r"(?i)^(?:udp|vse|dns|syn|ack|stomp|greip|greeth|udpplain|http|std|tcp|junk|hold|killattk|lolnogtfo|"
                  r"httpflood|cnc|xmas|ovh|nfo|hex|blacknurse|kill|dosstop|randhex)$",
    "scanner": r"(?i)(busybox|ecchi|linuxshell|/dev/watchdog|/dev/misc/watchdog|enable$|^system$|^shell$|^sh$|"
               r"tftp|wget|chmod|telnet|login|password|ogin:|assword|/proc/net/tcp|/bin/sh|scanner|killer|cd /tmp)",
    "credential": r"(?i)^(?:root|admin|xc3511|vizxv|888888|xmhdipc|default|juantech|123456|54321|support|user|guest|"
                  r"pass|anko|7ujmko0vizxv|7ujmko0admin|system|ikwb|dreambox|realtek|00000000|1111111|1234|12345|"
                  r"smcadmin|klv123|hi3518|jvbzd|zlxx\.|service|supervisor|ubnt|666666|meinsm|tech|mother|fucker)$",
    "source_fn": r"(?i)(attack_|scanner_|killer_|table_unlock|table_lock|resolv_|util_|rand_alphastr|ensure_single|"
                 r"establish_connection|teardown_connection|anti_gdb|sendhttp|sendudp|sendtcp|sendstd|sendjunk|"
                 r"sendhold|processcmd|getourip|startthelelz|makerandomstr|botkiller|initconnection|connecttimeout|"
                 r"listfork|csum|tcpcsum|makeiphdr|sclose|recvline|sockprintf|fdpopen|fdpclose|negotiate|"
                 r"irc_|nickname|hackpkg|getspoofs|unknownflood|^pan$|^tsunami$|^spoof$|^dcc$)",
}
SIG_RX = {k: re.compile(v) for k, v in SIGNATURES.items()}
WORD_RX = re.compile(r"[^\s\"',:;{}\[\]()=]+")


def git_hash() -> str:
    import subprocess
    root = Path(__file__).resolve().parents[3]
    try:
        h = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=10).stdout.strip()
        if h:
            return h
    except (OSError, subprocess.SubprocessError):
        pass
    p = root / "GIT_COMMIT"
    return p.read_text().strip() if p.exists() else "unknown"


def sig_of(word: str) -> list[str]:
    return [k for k, rx in SIG_RX.items() if rx.search(word)]


# ---------------------------------------------------------------- case studies (prep --cases)
def pick_cases(run: Path, U: list, act: dict, xeval: str) -> list[dict]:
    """5 case-study samples of the test part (F5 case studies), from the run units and its test xeval preds:
    cross_isa_campaign  member of the test campaign (paired, active run) with the most ISAs (ties: most members)
    correct_mirai       mirai, F-ps@fam3 lr and F-ss@fam3 lr both correct (highest F-ps mirai proba)
    mirai_as_gafgyt     mirai, F-ps@fam3 lr predicts gafgyt (highest gafgyt proba)
    vt_unknown          paired binary that VirusTotal does not know (manifest vt_known 0), with an active run
    benign_boundary     test iotfw with the highest D-ss lr score (no run: the partner target is the nearest
                        family prototype)"""
    import csv
    from full import paths as P
    S = {u["unit"]: u for u in U if u["view"] == "static"}
    xd = run / xeval
    pr = defaultdict(dict)
    with gzip.open(xd / "preds.jsonl.gz", "rt") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r.get("part") == "test" and r["model"] == "lr" and r["task"] in ("F-ps@fam3", "F-ss@fam3", "D-ss"):
                pr[r["task"]][r["unit"]] = r
    pt = [u for u in S.values() if u["part"] == "test" and u["corpus"] == "paired" and act.get(u["unit"])]
    cases = []
    camp = defaultdict(list)
    for u in pt:
        if u.get("campaign", "none") not in ("none", ""):
            camp[u["campaign"]].append(u)
    if camp:
        c = max(sorted(camp), key=lambda k: (len({u["isa"] for u in camp[k]}), len(camp[k])))
        mem = sorted(camp[c], key=lambda u: (u["isa"], u["unit"]))
        cases.append({"role": "cross_isa_campaign", "static": mem[0]["unit"], "campaign": c,
                      "members": [{"static": u["unit"], "isa": u["isa"], "family": u.get("family"),
                                   "runs": sorted(act[u["unit"]])} for u in mem]})

    def pfam(task, u, k):
        r = pr[task].get(u)
        return r["proba"][r["classes"].index(k)] if r and k in r["classes"] else -1

    ok = [u for u in pt if u.get("family") == "mirai" and pr["F-ps@fam3"].get(u["unit"], {}).get("pred") == "mirai"
          and pr["F-ss@fam3"].get(u["unit"], {}).get("pred") == "mirai"]
    if ok:
        cases.append({"role": "correct_mirai", "static": max(ok, key=lambda u: (pfam("F-ps@fam3", u["unit"], "mirai"), u["unit"]))["unit"]})
    miss = [u for u in pt if u.get("family") == "mirai" and pr["F-ps@fam3"].get(u["unit"], {}).get("pred") == "gafgyt"]
    if miss:
        cases.append({"role": "mirai_as_gafgyt", "static": max(miss, key=lambda u: (pfam("F-ps@fam3", u["unit"], "gafgyt"), u["unit"]))["unit"]})
    man = {}
    for r in csv.DictReader(open(P.BUILD / "manifest.csv")):
        if r["corpus"] == "paired" and r["sha256"] in S:  # paired manifest id = md5
            man[r["sha256"]] = r
    vu = [u for u in pt if man.get(u["unit"], {}).get("vt_known") in ("0", 0)]
    if vu:
        vu.sort(key=lambda u: (u.get("family") not in FAM3, u["unit"]))
        cases.append({"role": "vt_unknown", "static": vu[0]["unit"]})
    ben = [r for r in pr["D-ss"].values() if r["y"] == 0]
    if ben:
        b = max(ben, key=lambda r: (r["score"], r["unit"]))
        cases.append({"role": "benign_boundary", "static": b["unit"], "dss_lr_score": b["score"]})
    for c in cases:
        u = S[c["static"]]
        c.update({"family": u.get("family") or "", "isa": u["isa"], "corpus": u["corpus"],
                  "run": sorted(act[u["unit"]])[0] if act.get(u["unit"]) else None,
                  "preds": {t: {k: pr[t][u["unit"]].get(k) for k in ("pred", "proba", "classes", "score")}
                            for t in pr if u["unit"] in pr[t]},
                  "vt": {k: man.get(u["unit"], {}).get(k) for k in ("vt_known", "vt_malicious", "first_submission_date")}})
    return cases


# ---------------------------------------------------------------- prep (CPU env)
def prep(a):
    from full import xv_views as XV
    from full import paths as P
    from full.study import atoms as AT
    from full.xembed import norm_spec, read_atoms
    run = Path(a.run).resolve()
    cfg = json.load(open(run / "config.json"))
    spec = norm_spec(cfg["spec"])
    vcfg = json.load(open(Path(cfg["views"]) / "config.json"))
    cache = Path(vcfg["atoms_cache"])
    U = [json.loads(x) for x in open(run / "units.jsonl")]
    S = {u["unit"]: u for u in U if u["view"] == "static"}
    act = defaultdict(list)
    for u in U:
        if u["view"] == "network" and u["part"] == "test" and u.get("active") == 1:
            act[u["bin"]].append(u["unit"])
    cand = [S[b] for b in sorted(act) if b in S and S[b]["part"] == "test" and S[b].get("family") in FAM3]
    rng = random.Random(a.seed)
    by = defaultdict(list)
    for u in cand:
        by[u["family"]].append(u)
    for f in by:
        rng.shuffle(by[f])
    pick, i = [], 0
    while len(pick) < a.n and any(i < len(v) for v in by.values()):
        for f in FAM3:
            if i < len(by[f]) and len(pick) < a.n:
                pick.append(by[f][i])
        i += 1
    samples = [{"sample": k, "static": u["unit"], "run": sorted(act[u["unit"]])[0], "family": u["family"],
                "isa": u["isa"], "corpus": u["corpus"]} for k, u in enumerate(pick)]
    base_name = "explain"
    if a.cases:  # case-study mode: only the chosen cases (own dir, own summary)
        samples = [{"sample": k, **c} for k, c in enumerate(pick_cases(run, U, act, a.cases))]
        base_name = "explain-cases"
    out, i = run / base_name, 1
    while True:
        try:
            out.mkdir()
            break
        except FileExistsError:
            i += 1
            out = run / f"{base_name}-{i}"
    json.dump({"kind": "explain-prep", "args": vars(a), "run": str(run), "git": git_hash(), "seed": a.seed,
               "atoms_cache": str(cache), "n_candidates": len(cand), "signatures": SIGNATURES,
               "host": os.uname().nodename, "started": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(out / "config.json", "w"), indent=1)
    json.dump(samples, open(out / "samples.json", "w"), indent=1)
    sat = read_atoms(cache, "static", {s["static"] for s in samples})
    nat = read_atoms(cache, "network", {s["run"] for s in samples if s.get("run")})
    XV._init(spec, str(P.WORK / "hf/jina_tokenizer.json"))
    n = 0
    with gzip.open(out / "occl.jsonl.gz", "wt") as fh:
        for s in samples:
            for view, unit, atoms in (("static", s["static"], sat.get(s["static"])),
                                      ("network", s.get("run"), nat.get(s.get("run")))):
                if atoms is None:
                    continue
                items = XV.masked_items(atoms, view)
                groups = defaultdict(list)
                for at in items:
                    groups[AT.GROUP.get(at, at[:2])].append(at)
                texts = [("base", items)]
                for g, ats in groups.items():
                    texts.append((f"group:{g}", {k: v for k, v in items.items() if k not in ats}))
                    if len(ats) > 1:
                        texts += [(f"atom:{x}", {k: v for k, v in items.items() if k != x}) for x in ats]
                for name, it in texts:
                    t, _, _ = XV.render(it, view)
                    fh.write(json.dumps({"sample": s["sample"], "view": view, "unit": unit, "occl": name, "text": t},
                                        ensure_ascii=False) + "\n")
                    n += 1
    print(f"{len(samples)} samples, {n} texts -> {out}")
    print(out)


# ---------------------------------------------------------------- run (GPU python)
def group_spans(text: str) -> list[tuple[int, str]]:
    """(char start, group title) of the top-level keys of the json text {title: {...}, ...}."""
    out, depth, i, instr = [], 0, 0, False
    while i < len(text):
        c = text[i]
        if instr:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                instr = False
        elif c == '"':
            if depth == 1:
                j = text.index('"', i + 1)
                out.append((i, text[i + 1:j]))
                i = j + 1
                continue
            instr = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
        i += 1
    return out


def run(a):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import model as M
    from full.xembed import load_encoder
    d = Path(a.explain).resolve()
    pc = json.load(open(d / "config.json"))
    rd = Path(pc["run"])
    log = M.Tee(str(d / "log.txt"))
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    t0 = time.time()
    json.dump({"kind": "explain-run", "args": vars(a), "git": git_hash(), "device": str(dev), "host": os.uname().nodename,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(d / "run_config.json", "w"), indent=1)
    samples = json.load(open(d / "samples.json"))
    if a.limit:
        samples = samples[: a.limit]
    keep = {s["sample"] for s in samples}
    T = [json.loads(x) for x in gzip.open(d / "occl.jsonl.gz", "rt")]
    T = [t for t in T if t["sample"] in keep]
    model, tok, ra, _ = load_encoder(rd, dev)
    pre = M.PREFIXES[ra.get("prefix_set", "jina")]
    pool = ra.get("pool", "mean")
    max_len = ra["max_len"]
    fp16 = dev.type == "cuda"
    # targets from the run's own embeddings
    ES = np.load(rd / "emb_static.npy")
    EN = np.load(rd / "emb_net.npy")
    si = {u: i for i, u in enumerate(json.load(open(rd / "ids_static.json")))}
    ni = {u: i for i, u in enumerate(json.load(open(rd / "ids_net.json")))}
    U = [json.loads(x) for x in open(rd / "units.jsonl")]
    proto = {}
    for f in FAM3:
        idx = [si[u["unit"]] for u in U if u["view"] == "static" and u["part"] == "train" and u.get("family") == f
               and u["unit"] in si]
        if idx:
            v = ES[idx].mean(0)
            proto[f] = v / max(1e-12, np.linalg.norm(v))
    pfx = {"static": pre["static"], "network": pre["net"]}

    for s in samples:  # no family (benign case): the nearest family prototype to the run's own embedding
        if s.get("family") not in proto and s["static"] in si and proto:
            s["family"] = max(proto, key=lambda f: float(ES[si[s["static"]]] @ proto[f]))
            s["family_from"] = "nearest_proto"
    json.dump(samples, open(d / "samples_run.json", "w"), indent=1)

    def target(s, view, kind):
        if kind == "proto":
            return proto.get(s["family"])
        if view == "static" and not s.get("run"):  # no pcap: partner = family prototype
            return proto.get(s["family"])
        return EN[ni[s["run"]]] if view == "static" else ES[si[s["static"]]]
    sm = {s["sample"]: s for s in samples}
    # 1. occlusion texts
    ids = M.tokenize(tok, [pfx[t["view"]] + t["text"] for t in T], max_len)
    Z = M.embed_ids(model, tok, ids, dev, pool, max_tokens=a.max_tokens, fp16=fp16)
    base = {}
    rows = []
    for t, z in zip(T, Z):
        s = sm[t["sample"]]
        r = {"sample": t["sample"], "view": t["view"], "occl": t["occl"], "family": s["family"], "ntok": None}
        for kind in ("partner", "proto"):
            tv = target(s, t["view"], kind)
            r[kind] = round(float(z @ tv), 6) if tv is not None else None
        if t["occl"] == "base":
            base[(t["sample"], t["view"])] = r
        rows.append(r)
    for r in rows:
        b = base.get((r["sample"], r["view"]))
        for kind in ("partner", "proto"):
            r[f"drop_{kind}"] = round(b[kind] - r[kind], 6) if b and r[kind] is not None and b[kind] is not None else None
    with open(d / "occlusion.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    log(f"occlusion: {len(T)} texts in {time.time() - t0:.0f}s")
    # 2. token occlusion + IG on the base texts
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    emb_layer = inner.get_input_embeddings()
    pad_id = tok.pad_token_id

    def score_from_h(h, mask, tv):
        if pool == "mean":
            m = mask.unsqueeze(-1).to(h.dtype)
            z = (h * m).sum(1).float() / m.sum(1).float().clamp(min=1.0)
        else:
            z = h[:, -1].float()
        return F.normalize(z, dim=-1) @ tv

    agg = {"top_ig": defaultdict(Counter), "top_occ": defaultdict(Counter), "all": defaultdict(Counter),
           "n_top": Counter(), "n_all": Counter(), "ig_complete_relerr": [], "group_ig_mass": defaultdict(Counter)}
    tf = gzip.open(d / "tokens.jsonl.gz", "wt")
    bases = [t for t in T if t["occl"] == "base"]
    for bi, t in enumerate(bases):
        s = sm[t["sample"]]
        view = t["view"]
        tv_np = target(s, view, "partner")
        tv = torch.tensor(tv_np, dtype=torch.float32, device=dev)
        full = pfx[view] + t["text"]
        enc = tok(full, add_special_tokens=True, truncation=True, max_length=max_len, return_offsets_mapping=True)
        tid, offs = enc["input_ids"], enc["offset_mapping"]
        npre = len(tok(pfx[view], add_special_tokens=True)["input_ids"])
        n = len(tid)
        pos = list(range(npre, n))
        # token occlusion (delete windows)
        wins = [pos[i:i + a.window] for i in range(0, len(pos), a.window)]
        seqs = [[x for k, x in enumerate(tid) if k not in set(w)] for w in wins]
        occ_drop = [0.0] * n
        if seqs:
            Zw = M.embed_ids(model, tok, [tid] + seqs, dev, pool, max_tokens=a.max_tokens, fp16=fp16)
            b0 = float(Zw[0] @ tv_np)
            for w, z in zip(wins, Zw[1:]):
                for k in w:
                    occ_drop[k] = round(b0 - float(z @ tv_np), 6)
        # integrated gradients
        ids_t = torch.tensor([tid], device=dev)
        mask = torch.ones_like(ids_t)
        with torch.no_grad():
            x = emb_layer(ids_t).float()
            x0 = x.clone()
            x0[:, npre:] = emb_layer(torch.full_like(ids_t[:, npre:], pad_id)).float()
        grads = torch.zeros_like(x)
        alphas = [(k + 0.5) / a.ig_steps for k in range(a.ig_steps)]
        for al in alphas:
            xi = (x0 + al * (x - x0)).detach().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                h = inner(inputs_embeds=xi.to(emb_layer.weight.dtype) if not fp16 else xi, attention_mask=mask).last_hidden_state
            f = score_from_h(h, mask, tv)
            g, = torch.autograd.grad(f.sum(), xi)
            grads += g.float()
        attr = ((x - x0) * grads / len(alphas)).sum(-1)[0].detach().cpu().numpy()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            fx = float(score_from_h(inner(inputs_embeds=x if not fp16 else x, attention_mask=mask).last_hidden_state, mask, tv))
            fx0 = float(score_from_h(inner(inputs_embeds=x0, attention_mask=mask).last_hidden_state, mask, tv))
        relerr = abs(float(attr.sum()) - (fx - fx0)) / max(1e-6, abs(fx - fx0))
        agg["ig_complete_relerr"].append(relerr)
        # words, groups, signatures
        text = full
        spans = [(st + len(pfx[view]), g) for st, g in group_spans(t["text"])]
        words, grps, sigs = [], [], []
        for k in range(n):
            s0, s1 = offs[k]
            if k < npre or s1 <= s0:
                words.append("")
                grps.append("prefix" if k < npre else "")
                sigs.append([])
                continue
            m = None
            for mm in WORD_RX.finditer(text, max(0, s0 - 64), min(len(text), s1 + 64)):
                if mm.start() <= s0 < mm.end() or (s0 <= mm.start() < s1):
                    m = mm
                    break
            w = m.group(0) if m else text[s0:s1]
            words.append(w)
            g = ""
            for st, gt in spans:
                if st <= s0:
                    g = gt
            grps.append(g)
            sigs.append(sig_of(w))
        cand = [k for k in pos if words[k]]
        top_ig = sorted(cand, key=lambda k: -attr[k])[: a.topk]
        top_oc = sorted(cand, key=lambda k: -occ_drop[k])[: a.topk]
        for k in cand:
            agg["all"][view].update(sigs[k] or ["none"])
            agg["n_all"][view] += 1
            agg["group_ig_mass"][view][grps[k]] += float(abs(attr[k]))
        for k in top_ig:
            agg["top_ig"][view].update(sigs[k] or ["none"])
        for k in top_oc:
            agg["top_occ"][view].update(sigs[k] or ["none"])
        agg["n_top"][view] += len(top_ig)
        tf.write(json.dumps({"sample": t["sample"], "view": view, "unit": t["unit"], "family": s["family"],
                             "f_x": round(fx, 6), "f_baseline": round(fx0, 6), "ig_relerr": round(relerr, 6),
                             "tokens": [tok.convert_ids_to_tokens(x) for x in tid], "word": words, "group": grps,
                             "ig": [round(float(v), 6) for v in attr], "occ_drop": occ_drop, "sig": sigs,
                             "top_ig": top_ig, "top_occ": top_oc}, ensure_ascii=False) + "\n")
        if bi % 10 == 0:
            log(f"tokens {bi + 1}/{len(bases)} {view} n {n} relerr {relerr:.3f} {time.time() - t0:.0f}s")
    tf.close()
    # summary
    summ = {"n_samples": len(samples), "occlusion": {}, "signature": {}, "group_ig_share": {}}
    for view in ("static", "network"):
        for kind in ("partner", "proto"):
            per = defaultdict(list)
            for r in rows:
                if r["view"] == view and r["occl"] != "base" and r[f"drop_{kind}"] is not None:
                    per[r["occl"]].append(r[f"drop_{kind}"])
            summ["occlusion"][f"{view}|{kind}"] = {k: {"mean_drop": round(float(np.mean(v)), 6), "n": len(v)}
                                                    for k, v in sorted(per.items())}
        na, nt = agg["n_all"][view], agg["n_top"][view]
        if na:
            sig = {}
            for k in list(SIGNATURES) + ["any"]:
                def share(c, nn):
                    return round((nn - c["none"]) / nn if k == "any" else c[k] / nn, 6) if nn else None
                sig[k] = {"top_ig": share(agg["top_ig"][view], nt), "top_occ": share(agg["top_occ"][view], nt),
                          "base_rate": share(agg["all"][view], na)}
            summ["signature"][view] = sig
            tot = sum(agg["group_ig_mass"][view].values())
            summ["group_ig_share"][view] = {g: round(v / tot, 6) for g, v in agg["group_ig_mass"][view].most_common()} if tot else {}
    e = agg["ig_complete_relerr"]
    summ["ig_completeness_relerr"] = {"median": round(float(np.median(e)), 6), "p90": round(float(np.quantile(e, .9)), 6)} if e else None
    summ["seconds"] = round(time.time() - t0, 1)
    json.dump(summ, open(d / "summary.json", "w"), indent=1)
    log(f"done {json.dumps({k: summ[k] for k in ('signature', 'ig_completeness_relerr', 'seconds')})[:1500]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("run")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cases", default=None, help="case-study mode: xeval sub dir of the run with the test preds "
                   "(e.g. xeval-2); picks the 5 cases of pick_cases() instead of --n samples")
    p = sub.add_parser("run")
    p.add_argument("explain")
    p.add_argument("--ig-steps", type=int, default=32)
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--topk", type=int, default=20)
    p.add_argument("--limit", type=int, default=0, help="debug: first N samples")
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    {"prep": prep, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
