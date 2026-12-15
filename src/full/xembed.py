"""Embed a unit list with a trained train_xv.py run (inference only; plan F1, E11, E15-E17, E23, E29).

Two steps (the GPU python has no pyelftools, so the texts are made in the CPU env):
    nix-shell nix/cpu.nix --run 'python -I src/full/xembed.py prep <run dir> --units data/full/extra/iotfw_pool.json \
        [--name iotfw_pool] [--views static,network] [--cache data/full/atoms_full] [--limit N] [--jobs 32] [--check]'
    source scripts/env.sh; export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
    CUDA_VISIBLE_DEVICES=7 $PY -I src/full/xembed.py embed <run dir>/xembed-<name> [--check] [--cpu]
Unit sub list (e.g. msrc val + test of a set, for E12):
    python -I src/full/xembed.py sublist data/full/set_srand.json --corpus msrc --parts val,test \
        --out data/full/extra/msrc_evalparts_srand.json
A prep dir can be embedded by another run of the same spec: `embed <prep dir> --run <other run>` writes into a
new sub dir <prep dir>/emb-<run name>/.

Model: the run's config (encoder jina, frozen or LoRA adapter in <run>/adapter, prefix set, max_len, pool).
The hashmlp and hybrid encoders are not supported (no use case in F1-F5).
Texts: the run's feature spec (config "spec", the views spec) on the atom items of the cache, rendered with the
xv_views.py code (masked_items + render: same masks, fair-share budget, jina tokenizer counts). So the text of
a unit that is also in the run's views is the views base text (k = 0); `--check` compares them.

Unit list (--units), two layouts:
  1. a unit set or an extra list ({part: {corpus: [ids]}}, atoms.load_dsmall): static units = analysed sha256
     (static_index.csv), network units = all runs of its paired binaries (network_index.csv). Metadata of
     each unit from manifest.csv (corpus, id, isa, family5, fw_source, scan_year, vt_malicious, pair, ...).
  2. a direct list {"static": [unit ids], "network": [unit ids], "meta": {unit: {...}}} of the cache
     (src/full/robust/ writes this layout for its edited atom caches).
Cache (--cache): dir with static.jsonl.gz / network.jsonl.gz rows {"unit", "corpus", "atoms"} (atoms.py).
Default: $STUDY_ATOMS, else WORK/data/full/atoms_full.

Output (new dir, never reused): <run>/xembed-<name>[-2, ...]/
  prep:  config.json (args, run, git, unit list sha256, cache, spec version), units.jsonl (one row per unit with
         atoms: view + metadata + n_need), texts.jsonl.gz (view, unit, base text), missing.json (no atom row),
         check_texts.json (--check: texts equal to the views base texts k = 0), log.txt
  embed: emb_static.npy + ids_static.json, emb_net.npy + ids_net.json (L2-normalized fp32, row i = id i),
         ntok_<view>.json, embed_config.json, done.json (counts, seconds, units per second, peak GPU memory;
         --check: cosine to the run's own emb files on the shared units).
Static analysis only: the cache holds features; no sample is read or run here.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "feas"))
from full import paths as P  # noqa: E402

META_KEYS = ("corpus", "id", "md5", "label", "isa", "family", "family5", "linkage", "stripped", "upx", "size", "fw_source",
             "fw_vendor", "pool", "scan_year", "first_submission_date", "vt_known", "vt_malicious", "nd_group",
             "image_group", "variant", "opt", "obf_pass", "pair", "tlsh_cluster")


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_spec(sp: dict) -> dict:
    """The xv_views.load_spec normalization (flags, budget) on a spec dict."""
    sp = json.loads(json.dumps(sp))
    for v in ("static", "network"):
        s = sp[v]
        s.setdefault("flags", list(s.get("masks", [])))
        s.setdefault("budget", int((sp.get("text") or {}).get(f"budget_{v}", 512)))
    return sp


def git_hash() -> str:
    import subprocess
    root = Path(__file__).resolve().parents[2]
    try:
        h = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=10).stdout.strip()
        if len(h) == 40:  # "HEAD" when a parent dir without commits holds the code copy (GPU server)
            return h
    except (OSError, subprocess.SubprocessError):
        pass
    p = root / "GIT_COMMIT"
    return p.read_text().strip() if p.exists() else "unknown"


def resolve_units(path: str, views: set) -> tuple[list[dict], list[dict]]:
    """-> (static units, network units): dicts with view, unit and metadata."""
    d = json.load(open(path))
    if isinstance(d.get("static"), list) or isinstance(d.get("network"), list):
        meta = d.get("meta") or {}
        S = [{"view": "static", "unit": u, **meta.get(u, {})} for u in d.get("static") or []] if "static" in views else []
        N = [{"view": "network", "unit": u, **meta.get(u, {})} for u in d.get("network") or []] if "network" in views else []
        return S, N
    from full.study import atoms as AT
    want = AT.load_dsmall(path)
    man = {(r["corpus"], r["id"]): r for r in csv.DictReader(open(P.BUILD / "manifest.csv")) if (r["corpus"], r["id"]) in want}
    sha = AT.static_sha(list(man.values()))
    S, seen = [], set()
    for key in sorted(man):
        if key not in sha or sha[key] in seen:
            continue
        seen.add(sha[key])
        r = man[key]
        S.append({"view": "static", "unit": sha[key], "part": want[key], **{k: r.get(k, "") for k in META_KEYS}})
    N = []
    if "network" in views:
        pbin = {(r["md5"] or r["id"]): u for u in S for r in [man[(u["corpus"], u["id"])]] if u["corpus"] == "paired"}
        for r in csv.DictReader(open(P.BUILD / "network_index.csv")):
            b = pbin.get(r["md5"])
            if b is not None and r["status"].endswith("ok"):
                N.append({"view": "network", "unit": r["stem"], "bin": b["unit"], "md5": r["md5"], "part": b["part"],
                          "corpus": "paired", "isa": b["isa"], "family5": b["family5"]})
        N.sort(key=lambda u: u["unit"])
    return (S if "static" in views else []), N


def read_atoms(cache: Path, view: str, want: set) -> dict:
    out = {}
    f = cache / ("static.jsonl.gz" if view == "static" else "network.jsonl.gz")
    if not want or not f.exists():
        return out
    with gzip.open(f, "rt") as fh:
        for ln in fh:
            # cheap prefilter on the unit id before the full parse
            i = ln.find('"unit": "')
            if i >= 0:
                j = ln.find('"', i + 9)
                if ln[i + 9:j] not in want:
                    continue
            r = json.loads(ln)
            if r["unit"] in want:
                out[r["unit"]] = r["atoms"]
    return out


def _render_job(args):
    from full import xv_views as XV
    view, unit, atoms = args
    t, need, _ = XV.render(XV.masked_items(atoms, view), view)
    return unit, t, need


def render_texts(spec: dict, view: str, atoms: dict, jobs: int) -> dict:
    """unit -> (text, n_need) with the xv_views worker code (spec masks, budget, tokenizer counts)."""
    from concurrent.futures import ProcessPoolExecutor
    from full import xv_views as XV
    tok = str(P.WORK / "hf/jina_tokenizer.json")
    items = [(view, u, a) for u, a in atoms.items()]
    out = {}
    if jobs <= 1:
        XV._init(spec, tok)
        for it in items:
            u, t, n = _render_job(it)
            out[u] = (t, n)
        return out
    with ProcessPoolExecutor(jobs, initializer=XV._init, initargs=(spec, tok)) as ex:
        for u, t, n in ex.map(_render_job, items, chunksize=64):
            out[u] = (t, n)
    return out


def load_encoder(run: Path, dev, merge: bool = False):
    """(model, tokenizer, config args, config) of a train_xv run: base jina (fp16 on GPU, fp32 on CPU) + LoRA
    adapter. merge: fold the adapter into the base weights (CPU cost runs, int8); default keeps the PEFT
    wrapper, as in train_xv.py (same numerics as the run's own embeddings)."""
    import model as M
    cfg = json.load(open(run / "config.json"))
    a = cfg["args"]
    if a.get("encoder", "jina") != "jina":
        raise SystemExit(f"{run}: encoder {a.get('encoder')} not supported (jina only)")
    tok = M.load_tokenizer()
    model = M.load_model(device=dev, fp32=dev.type != "cuda")
    if not a.get("frozen") and (run / "adapter").exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(run / "adapter"))
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.data = p.data.float()  # fp32 LoRA as in train_xv.py
        if merge:
            model = model.merge_and_unload()
        if dev.type != "cuda":
            model = model.float()
    elif not a.get("frozen"):
        raise SystemExit(f"{run}: no adapter/ and not a frozen run")
    model.eval()
    return model, tok, a, cfg


def new_out(run: Path, name: str) -> Path:
    base = run / f"xembed-{name}"
    d, i = base, 1
    while True:
        try:
            d.mkdir(parents=True)
            return d
        except FileExistsError:
            i += 1
            d = Path(f"{base}-{i}")


def prep(a):
    run = Path(a.run).resolve()
    views = set(a.views.split(","))
    out = new_out(run, a.name or Path(a.units).stem)
    logf = open(out / "log.txt", "a")

    def log(*x):
        m = time.strftime("%H:%M:%S ") + " ".join(map(str, x))
        print(m, flush=True)
        logf.write(m + "\n")
        logf.flush()
    t0 = time.time()
    cfg = json.load(open(run / "config.json"))
    spec = norm_spec(cfg["spec"])
    S, N = resolve_units(a.units, views)
    if a.limit:
        S, N = S[: a.limit], N[: a.limit]
    cache = Path(a.cache)
    json.dump({"kind": "xembed-prep", "args": vars(a), "run": str(run), "git": git_hash(), "run_git": cfg.get("git"),
               "units_sha256": sha_file(a.units), "cache": str(cache.resolve()),
               "cache_meta": json.load(open(cache / "meta.json")) if (cache / "meta.json").exists() else None,
               "spec": spec, "host": os.uname().nodename, "started": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(out / "config.json", "w"), indent=1)
    log(f"run {run} -> {out}; units static {len(S)} network {len(N)}")
    missing, chk = {}, {}
    with open(out / "units.jsonl", "w") as uf, gzip.open(out / "texts.jsonl.gz", "wt") as tf:
        for view, U in (("static", S), ("network", N)):
            if view not in views:
                continue
            t1 = time.time()
            atoms = read_atoms(cache, view, {u["unit"] for u in U})
            missing[view] = sorted(u["unit"] for u in U if u["unit"] not in atoms)
            U = [u for u in U if u["unit"] in atoms]
            tx = render_texts(spec, view, atoms, a.jobs)
            del atoms
            for u in U:
                uf.write(json.dumps({**u, "n_need": tx[u["unit"]][1]}) + "\n")
                tf.write(json.dumps({"view": view, "unit": u["unit"], "text": tx[u["unit"]][0]}, ensure_ascii=False) + "\n")
            log(f"{view}: {len(U)} units with atoms ({len(missing[view])} missing), texts {time.time() - t1:.0f}s")
            if a.check:
                chk[view] = check_texts(run, view, tx, log)
    json.dump(missing, open(out / "missing.json", "w"))
    if a.check:
        json.dump(chk, open(out / "check_texts.json", "w"), indent=1)
    log(f"prep done in {time.time() - t0:.0f}s")
    print(out)


def check_texts(run: Path, view: str, tx: dict, log) -> dict:
    """Rendered texts vs the views base texts (k = 0) of the run, on the shared units."""
    vd = Path(json.load(open(run / "config.json"))["views"])
    vt = {}
    with gzip.open(vd / "texts.jsonl.gz", "rt") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r["k"] == 0 and r["view"] == view and r["unit"] in tx:
                vt[r["unit"]] = r["text"]
    rep = {"n_shared": len(vt), "text_equal": sum(tx[u][0] == t for u, t in vt.items())}
    log(f"check texts {view}: {rep}")
    return rep


def load_texts(d: Path) -> dict:
    out = {}
    with gzip.open(d / "texts.jsonl.gz", "rt") as fh:
        for ln in fh:
            r = json.loads(ln)
            out[(r["view"], r["unit"])] = r["text"]
    return out


def embed(a):
    import numpy as np
    import torch
    import model as M
    d = Path(a.prep).resolve()
    pc = json.load(open(d / "config.json"))
    run = Path(a.run).resolve() if a.run else Path(pc["run"])
    if a.run and run != Path(pc["run"]):
        rs, ps = norm_spec(json.load(open(run / "config.json"))["spec"]), pc["spec"]
        if {v: rs[v] for v in ("static", "network")} != {v: ps[v] for v in ("static", "network")}:
            raise SystemExit(f"{run}: spec differs from the prep spec")
        out = d / f"emb-{run.name}"
        out.mkdir()
        import shutil
        shutil.copy(d / "units.jsonl", out / "units.jsonl")  # readers expect units.jsonl next to emb_*
    else:
        out = d
        if (out / "done.json").exists():
            raise SystemExit(f"{out}: already embedded (use --run for another run)")
    log = M.Tee(str(out / "log.txt"))
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    json.dump({"kind": "xembed-embed", "args": vars(a), "run": str(run), "git": git_hash(), "device": str(dev),
               "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "host": os.uname().nodename,
               "torch": torch.__version__, "started": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(out / "embed_config.json", "w"), indent=1)
    U = [json.loads(x) for x in open(d / "units.jsonl")]
    T = load_texts(d)
    model, tok, ra, _ = load_encoder(run, dev)
    pre = M.PREFIXES[ra.get("prefix_set", "jina")]
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    done = {"n": {}, "seconds": {}}
    for view, key in (("static", "static"), ("network", "net")):
        V = [u["unit"] for u in U if u["view"] == view]
        if not V:
            continue
        ids = M.tokenize(tok, [pre["static" if view == "static" else "net"] + T[(view, u)] for u in V], ra["max_len"])
        t2 = time.time()
        E = M.embed_ids(model, tok, ids, dev, ra.get("pool", "mean"), max_tokens=a.max_tokens, fp16=dev.type == "cuda")
        np.save(out / f"emb_{key}.npy", E)
        json.dump(V, open(out / f"ids_{key}.json", "w"))
        json.dump([len(x) for x in ids], open(out / f"ntok_{key}.json", "w"))
        dt = time.time() - t2
        done["n"][view] = len(V)
        done["seconds"][view] = {"embed": round(dt, 1), "units_per_s": round(len(V) / max(1e-9, dt), 2)}
        log(f"{view}: embedded {len(V)} in {dt:.0f}s")
        if a.check:
            done.setdefault("check", {})[view] = check_emb(run, key, V, E, log)
    done["seconds"]["total"] = round(time.time() - t0, 1)
    done["peak_mem_gb"] = round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if dev.type == "cuda" else None
    json.dump(done, open(out / "done.json", "w"), indent=1)
    log(f"done {json.dumps(done)}")
    print(out)


def check_emb(run: Path, key: str, V: list, E, log) -> dict:
    """Cosine of the new embeddings to the run's own emb files on the shared units."""
    import numpy as np
    ids = json.load(open(run / f"ids_{key}.json"))
    R = np.load(run / f"emb_{key}.npy", mmap_mode="r")
    ri = {u: i for i, u in enumerate(ids)}
    cos = [float(E[i] @ R[ri[u]]) for i, u in enumerate(V) if u in ri]
    rep = {"n_shared": len(cos), "cos_min": round(min(cos), 6) if cos else None,
           "cos_mean": round(float(np.mean(cos)), 6) if cos else None}
    log(f"check emb {key}: {rep}")
    return rep


def sublist(a):
    """A part / corpus subset of a unit set, in the extra-list layout (part "test"), e.g. the msrc val + test units
    of set_srand.json, which the views runs keep out (--train-only msrc), for E12."""
    d = json.load(open(a.set))
    corp = set(a.corpus.split(","))
    ids = {c: sorted({i for p in a.parts.split(",") for i in (d.get(p) or {}).get(c, [])}) for c in corp}
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists")
    json.dump({"name": Path(a.out).stem, "test": ids, "source": str(a.set), "source_sha256": sha_file(a.set),
               "parts": a.parts, "counts": {c: len(v) for c, v in ids.items()}}, open(a.out, "w"), indent=1)
    print(a.out, {c: len(v) for c, v in ids.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sublist", help="part / corpus subset of a unit set (extra-list layout)")
    p.add_argument("set")
    p.add_argument("--corpus", required=True)
    p.add_argument("--parts", default="val,test")
    p.add_argument("--out", required=True)
    p = sub.add_parser("prep", help="CPU env: unit list -> texts (run spec)")
    p.add_argument("run")
    p.add_argument("--units", required=True, help="unit list (unit set / extra list, or {static, network, meta})")
    p.add_argument("--name", default=None, help="output sub dir name (default: unit list file stem)")
    p.add_argument("--views", default="static,network")
    p.add_argument("--cache", default=os.environ.get("STUDY_ATOMS") or str(P.WORK / "data/full/atoms_full"))
    p.add_argument("--limit", type=int, default=0, help="debug: first N units per view")
    p.add_argument("--jobs", type=int, default=32, help="text render workers")
    p.add_argument("--check", action="store_true", help="compare texts with the run's views base texts")
    p = sub.add_parser("embed", help="GPU env: prep dir -> embeddings")
    p.add_argument("prep")
    p.add_argument("--run", default=None, help="another run with the same spec (output: <prep>/emb-<run name>/)")
    p.add_argument("--max-tokens", type=int, default=16384, help="padded tokens per GPU batch")
    p.add_argument("--check", action="store_true", help="compare with the run's own emb files")
    p.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    {"prep": prep, "embed": embed, "sublist": sublist}[a.cmd](a)


if __name__ == "__main__":
    main()
