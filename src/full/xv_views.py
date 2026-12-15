"""Stage 2 input views for train_xv.py (CPU): units, base texts, augmented views, hashed atom tokens.

    python -I src/full/xv_views.py --spec configs/xv/spec_v0.json --name v0 [--k 4] [--jobs 24] [--limit N]

Units = D-small (WORK/data/study/dsmall.json) from the atom cache WORK/data/study/atoms/{static,network}.jsonl.gz
(src/full/study/atoms.py; $STUDY_ATOMS selects another cache, e.g. data/study/atoms_v2 with SB1-SB3).
--groups <csv>: Stage 1 CV groups (TLSH <= 30 single linkage) replace nd_group.
Static unit = analysed sha256; network unit = run stem <md5>_<run_id>.
Parts: study-train -> "train"; study-val is cut in two halves by a hash of nd_group (the binary and its
runs stay in one half): "cal" (thresholds, model selection) and "test" (reported numbers). A unit set with a
test part (Stage 3, data/study/stage3_set.json) keeps its parts: val = cal, test = test. --split replaces the
parts (S-camp), --groups takes the split JSON "groups" map, --train-only msrc keeps msrc in train only.

Feature spec (JSON, the config input; Stage 1 gives the final spec):
    {"static": {"atoms": [...], "flags": ["c2", "tool", "alias"], "budget": 512},
     "network": {"atoms": [...], "flags": ["c2", "alias"], "budget": 512}}
An atom name "<atom>:<key>" keeps only the items of that key (e.g. "N3.mix:port"; F2 variants N-h / N-p).
Masks: c2, ports, ts, tool, tool2 (tool + more toolchain items, F2 variant M1) = atoms.mask(); alias = family names and aliases (labelleak.RX) -> "<fam>" in
every item value. Text = atoms.render() (json, fair-share token budget, jina tokenizer counts).

Views per unit: k = 0 is the base text (all units); k = 1..K are augmented views (train units only):
  static  (s,s) edits of src/full/augment.py on the atom items: group dropout (augment.group_dropout),
          S3 string subsampling, truncation offset of long lists, group order shuffle (augment.field_order);
          StaticAug defaults.
  network (p,p) edits on the per-packet row store (augment.net_rows: noise re-add, time crop, flow subsample,
          packet drop; NetAug defaults), then extract_network.extract_rows + atoms.network_atoms, N8/N9 from
          the edited packets; then group dropout (p 0.1).
Natural positives (train only): augment.StaticPositives (msrc variant on another ISA/opt, iotmal TLSH
cluster) and augment.RunPositives (another active run of the binary).
Hashed tokens (X7 encoder): atoms.tokens() of the masked items, crc32 mod 2^18, counts (CSR in hash.npz,
row i = line i of texts.jsonl.gz).

Output (new dir, never reused): WORK/runs/<YYYY-MM-DD-HHMM>-xv-views-<name>/ with config.json (spec, args,
git commit, seed, sha256 of the inputs), units.jsonl, split.json (hash lists per part), texts.jsonl.gz,
hash.npz, log.txt.
--train-frac F (F3 training size): keep a share F of the train static units per corpus (random, seed
"trainfrac|<seed>"); the runs of a dropped paired binary go too; val and test do not change. Counts in config.json.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "feas"))
from full import paths as P  # noqa: E402

NHASH = 1 << 18
LONG_ATOMS = {"S2.names", "S2.sizes", "S2.entropy", "S4.functions", "S4.objects", "S5.insn", "S5.ngram",
              "S3.other", "S3.format"}
NET_GROUP_DROP = 0.1
RUNS = Path(os.environ.get("RUNS", P.WORK / "runs"))
ROWS = P.WORK / "data/features/network_rows"
NFEAT = P.WORK / "data/features/network"
FAMILIES = ("gafgyt", "mirai", "tsunami", "hajime", "other")
MAL = ("paired", "iotmal", "msrc")


def half_of(nd_group: str) -> str:
    """study-val half: cal or test, by a hash of the near-duplicate group."""
    return "cal" if int(hashlib.sha1(nd_group.encode()).hexdigest()[:8], 16) % 2 == 0 else "test"


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_spec(path) -> dict:
    """Spec v0 ({view: {atoms, flags, budget}}) or Stage 1 spec v1 ({view: {atoms, masks}}, text.budget_<view>)."""
    sp = json.load(open(path))
    for v in ("static", "network"):
        s = sp[v]
        if "flags" not in s:
            s["flags"] = list(s.get("masks", []))
        if "budget" not in s:
            s["budget"] = int((sp.get("text") or {}).get(f"budget_{v}", 512))
        bad = set(s["flags"]) - {"c2", "ports", "ts", "tool", "tool2", "alias"}
        if bad:
            raise SystemExit(f"spec {path}: bad flags {bad}")
    return sp


# ---------------------------------------------------------------- worker state
_W: dict = {}


def _init(spec: dict, tok: str, inject=None):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from feas import serialize as SER
    from full.study import atoms as AT
    from full.study.labelleak import RX
    _W.update(spec=spec, count=SER.Counter_(tok if tok and os.path.exists(tok) else None), AT=AT, RX=RX,
              inject=inject)  # inject = {"p": float, "k": int, "pad": int, "pool": {atom: [[g,k,v],...]}}


def inject_benign(items: dict, rng: random.Random) -> dict:
    """E31 mitigation (--inject): with probability p add k random benign items and `pad` filler strings (from the
    iotfw-train pool) to a static malware view, so the encoder learns invariance to benign-item injection."""
    inj = _W.get("inject")
    if not inj or rng.random() >= inj["p"]:
        return items
    out = {a: list(v) for a, v in items.items()}
    pool = inj["pool"]
    for atom, cand in pool.items():
        n = inj["pad"] if atom == "S3.other" else inj["k"]
        if not cand or n <= 0:
            continue
        pick = [cand[rng.randrange(len(cand))] for _ in range(min(n, len(cand)))]
        out.setdefault(atom, []).extend([g, k, v] for g, k, v in pick)
    return out


def masked_items(atoms: dict, view: str) -> dict:
    """atom -> masked items (list of (g, k, v)), spec order, empty atoms dropped."""
    AT, RX = _W["AT"], _W["RX"]
    s = _W["spec"][view]
    fl = set(s["flags"]) - {"alias"}
    out = {}
    for spec_a in s["atoms"]:
        a, _, key = spec_a.partition(":")
        raw = [tuple(x) for x in atoms.get(a, [])]
        if key:
            raw = [x for x in raw if x[1] == key]
        its = AT.mask(raw, fl)
        if "alias" in s["flags"]:
            its = [(g, k, RX.sub("<fam>", v)) for g, k, v in its]
        if its:
            out.setdefault(a, []).extend(its)
    return out


def render(items: dict, view: str, order=None) -> tuple[str, int, list]:
    """(text, n_need, hashed [(idx, count)]) of atom items; order = group order (None: catalogue order)."""
    AT = _W["AT"]
    by_g: dict = {}
    toks = Counter()
    for a, its in items.items():
        by_g.setdefault(AT.GROUP.get(a, a[:2]), []).extend((k, v) for _, k, v in its)
        for t in AT.tokens(a, its):
            toks[zlib.crc32(t.encode()) % NHASH] += 1
    if order is not None:
        by_g = {g: by_g[g] for g in order if g in by_g}
    d2 = _W.get("d2")  # E32 defence D2 (static view only): per-group caps + rarity order; default unchanged
    if d2 and view == "static":
        text, need = AT.render_d2(by_g, d2["caps"], _W["count"], d2["df"])
    else:
        text, need = AT.render(by_g, _W["spec"][view]["budget"], _W["count"])
    return text, need, sorted(toks.items())


def aug_static(items: dict, rng: random.Random) -> tuple[dict, list]:
    """(s,s) edits on atom items (augment.py primitives and StaticAug defaults)."""
    from full import augment as A
    cfg = A.StaticAug()
    groups = list(dict.fromkeys(_W["AT"].GROUP.get(a, a[:2]) for a in items))
    keep = set(A.group_dropout(groups, cfg.p_group, rng)) if groups else set()
    frac = rng.uniform(*cfg.str_frac)
    out = {}
    for a, its in items.items():
        if _W["AT"].GROUP.get(a, a[:2]) not in keep:
            continue
        if a.startswith("S3.") and frac < 1:
            its = [x for x in its if rng.random() < frac]
        if a in LONG_ATOMS and len(its) > 4:
            its = its[rng.randint(0, int(cfg.offset * len(its))):]
        if its:
            out[a] = its
    order = A.field_order([g for g in groups if g in keep], rng) if rng.random() < cfg.shuffle else None
    return out, order


def _read_rows(stem: str, max_kept: int) -> list[dict]:
    """All store rows (noise flag as bool, capture index _idx); payload marker '.' kept (pkttext style)."""
    out, kept = [], 0
    with gzip.open(ROWS / f"{stem}.tsv.gz", "rt", newline="\n") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        assert head[0] == "#rows-v1", stem
        cols = head[1:]
        for i, ln in enumerate(fh):
            r = dict(zip(cols, ln.rstrip("\n").split("\t")))
            r["_noise"] = r["_noise"] == "1"
            r["_idx"] = i
            if not r["_noise"]:
                kept += 1
                if max_kept and kept > max_kept:
                    break
            out.append(r)
    return out


def aug_network_atoms(stem: str, rng: random.Random, rows: list, base_js: dict) -> dict:
    """Atoms of one (p,p) view: augment.net_rows on the row store, then the P1 extractor and N8/N9."""
    from feas import extract_network as EN
    from full import augment as A
    from full import rows as R
    AT = _W["AT"]
    n6 = base_js.get("N6") or {}
    ed = list(A.net_rows(iter(rows), rng, n6.get("t_first"), n6.get("t_last"), A.NetAug()))
    en_rows = [dict(r, **{k: "00" for k in R.PAY_KEYS if r.get(k) == "."}) for r in ed]
    js = EN.extract_rows(en_rows)
    atoms = AT.network_atoms(js, "__no_store__", n9=False)  # no store read: N8/N9 come from the edited rows
    kept = [r for r in ed if not r["_noise"]]
    atoms["N8.seq"] = AT.n8_items(kept)
    for a in _W["spec"]["network"]["atoms"]:
        if a.startswith("N9"):
            atoms[a] = AT.n9_items(kept, a)
    return {a: [list(x) for x in v] for a, v in atoms.items()}


def _job(args):
    """One unit -> list of (view, unit, k, text, need, hashed)."""
    view, unit, atoms, k_aug, seed, inject_ok = args
    out = []
    items = masked_items(atoms, view)
    t, need, h = render(items, view)
    out.append((view, unit, 0, t, need, h))
    if not k_aug:
        return out
    if view == "static":
        for k in range(1, k_aug + 1):
            rng = random.Random(f"{seed}|s|{unit}|{k}")
            it, order = aug_static(items, rng)
            if inject_ok:
                it = inject_benign(it, rng)
                order = None
            t, need, h = render(it, view, order)
            out.append((view, unit, k, t, need, h))
        return out
    from full import augment as A
    try:
        rows = _read_rows(unit, A.NetAug().max_kept)
        base_js = json.load(open(NFEAT / f"{unit}.json"))
    except (OSError, ValueError, AssertionError):
        return out  # no row store: base view only
    for k in range(1, k_aug + 1):
        rng = random.Random(f"{seed}|n|{unit}|{k}")
        at = aug_network_atoms(unit, rng, rows, base_js)
        it = masked_items(at, view)
        groups = list(dict.fromkeys(_W["AT"].GROUP.get(a, a[:2]) for a in it))
        keep = set(A.group_dropout(groups, NET_GROUP_DROP, rng)) if groups else set()
        it = {a: v for a, v in it.items() if _W["AT"].GROUP.get(a, a[:2]) in keep}
        t, need, h = render(it, view)
        out.append((view, unit, k, t, need, h))
    return out


# ---------------------------------------------------------------- units
def load_groups(path) -> dict:
    """(corpus, id) -> group: a CV group CSV (columns corpus, id, group) or a split JSON with a "groups" map
    {"corpus:id": group} (split_v2.py)."""
    if not path:
        return {}
    if str(path).endswith(".json"):
        g = json.load(open(path)).get("groups") or {}
        return {tuple(k.split(":", 1)): v for k, v in g.items()}
    return {(r["corpus"], r["id"]): r["group"] for r in csv.DictReader(open(path)) if r.get("group")}


def load_split(path) -> dict:
    """(corpus, id) -> part of a split JSON ({train|val|test: {corpus: [ids]}})."""
    d = json.load(open(path))
    return {(c, i): part for part in ("train", "val", "test") for c, ids in (d.get(part) or {}).items()
            if isinstance(ids, list) for i in ids}


def load_units(dsmall: str | None, groups: dict | None = None, split: dict | None = None,
               train_only: tuple = ()):
    """Static and network units of the unit set with labels, parts and positives. groups: (corpus, id) -> CV group
    (replaces nd_group, so the val halves and the xeval folds keep each group in one place). split: (corpus, id)
    -> part that replaces the part of the unit set (units outside the split are dropped). train_only: corpora
    kept only in train. With a test part: val -> part val, half cal; test -> part test, half test. Without
    one (D-small): study-val is cut in two halves (cal, test) by a hash of the group."""
    from full import augment as A
    from full.study import atoms as AT
    want = AT.load_dsmall(dsmall)
    if split:
        want = {k: split[k] for k in want if k in split}
    want = {k: v for k, v in want.items() if not (k[0] in train_only and v != "train")}
    has_test = "test" in set(want.values())
    man = {(r["corpus"], r["id"]): r for r in csv.DictReader(open(P.BUILD / "manifest.csv"))
           if (r["corpus"], r["id"]) in want}
    sha = AT.static_sha(list(man.values()))
    camp = {r["hash"]: r["campaign"] for r in csv.DictReader(open(P.BUILD / "campaigns.csv"))}
    runs_csv = {f"{r['md5']}_{r['run_id']}": r for r in csv.DictReader(open(P.BUILD / "runs.csv"))
                if r["corpus"] == "paired"}

    def part_half(part, nd):
        if part == "train":
            return "train", ""
        if has_test:
            return (part, "cal" if part == "val" else "test")
        return "val", half_of(nd)

    S, seen = [], set()
    for key in sorted(man):
        if key not in sha or sha[key] in seen:
            continue
        r = man[key]
        seen.add(sha[key])
        nd0 = r["nd_group"] or r["image_group"] or sha[key]
        nd = (groups or {}).get(key, nd0)
        part, half = part_half(want[key], nd)
        size = int(r["size"] or 0)
        f5 = r["family5"] if r["family5"] in FAMILIES else ""
        S.append({"view": "static", "unit": sha[key], "corpus": key[0], "id": key[1], "md5": r["md5"],
                  "part": part, "half": half, "label": int(key[0] in MAL), "family": f5, "isa": r["isa"],
                  "linkage": r["linkage"], "stripped": r["stripped"], "upx": r["upx"],
                  "sizebin": int(size).bit_length() - 1 if size > 0 else 0, "size": size, "nd_group": nd, "nd_group_p0": nd0,
                  "fw_source": r["fw_source"], "campaign": camp.get(r["md5"], "none") if key[0] == "paired" else "none"})
    by_id = {(u["corpus"], u["id"]): u for u in S}
    train_ids = {k[1] for k, u in by_id.items() if u["part"] == "train"}
    natpos = A.StaticPositives([{"corpus": r["corpus"], "id": r["id"], "isa": r["isa"], "opt": r["opt"],
                                 "variant": r["variant"], "tlsh_cluster": r["tlsh_cluster"]} for r in man.values()],
                               allowed=train_ids)
    for u in S:
        u["nat"] = []
        if u["part"] != "train":
            continue
        if u["corpus"] == "msrc":
            inf = natpos.info.get(("msrc", u["id"]))
            if inf:
                own = natpos.msrc_isa_opt[u["id"]]
                u["nat"] = [by_id[("msrc", x)]["unit"] for x in natpos.var[inf[0]]
                            if x != u["id"] and natpos.msrc_isa_opt[x] != own and ("msrc", x) in by_id]
        elif u["corpus"] == "iotmal":
            inf = natpos.info.get(("iotmal", u["id"]))
            if inf:
                u["nat"] = [by_id[("iotmal", x)]["unit"] for x in natpos.cl[inf[0]]
                            if x != u["id"] and ("iotmal", x) in by_id][:50]
    pbin = {by_id[k]["md5"] or k[1]: by_id[k] for k in by_id if k[0] == "paired"}
    N = []
    with gzip.open(AT.CACHE / "network.jsonl.gz", "rt") as fh:
        for ln in fh:
            d = json.loads(ln)
            md5 = d["unit"].split("_", 1)[0]
            if md5 not in pbin:
                continue
            b = pbin[md5]
            rc = runs_csv.get(d["unit"], {})
            N.append({"view": "network", "unit": d["unit"], "md5": md5, "bin": b["unit"], "part": b["part"],
                      "half": b["half"], "label": 1, "family": b["family"], "isa": b["isa"],
                      "active": int(rc.get("active") == "1"), "n_kept": int(d.get("n_kept") or 0),
                      "nd_group": b["nd_group"], "campaign": b["campaign"]})
    runpos = A.RunPositives([{"md5": u["md5"], "run_id": u["unit"].split("_", 1)[1], "active": u["active"]}
                             for u in N if u["part"] == "train"])
    for u in N:
        u["runpos"] = [x for x in runpos.by.get(u["md5"], []) if x != u["unit"]] if u["part"] == "train" else []
    return S, N


def train_subset(S: list, N: list, frac: float, seed: int):
    """Keep round(frac * n) train static units per corpus (seeded random); drop the runs of dropped paired
    binaries and the natural positives that point to dropped units."""
    rng = random.Random(f"trainfrac|{seed}")
    keep, counts = set(), {}
    for c in sorted({u["corpus"] for u in S}):
        tr = sorted(u["unit"] for u in S if u["corpus"] == c and u["part"] == "train")
        k = round(frac * len(tr))
        keep.update(rng.sample(tr, k))
        counts[c] = {"train": len(tr), "kept": k}
    S = [u for u in S if u["part"] != "train" or u["unit"] in keep]
    for u in S:
        u["nat"] = [x for x in u.get("nat", []) if x in keep]
    bins = {u["unit"] for u in S}
    n0 = sum(u["part"] == "train" for u in N)
    N = [u for u in N if u["bin"] in bins]
    counts["runs"] = {"train": n0, "kept": sum(u["part"] == "train" for u in N)}
    return S, N, counts


def static_atoms_by_unit(want: set) -> dict:
    from full.study import atoms as AT
    out = {}
    with gzip.open(AT.CACHE / "static.jsonl.gz", "rt") as fh:
        for ln in fh:
            d = json.loads(ln)
            if d["unit"] in want:
                out[d["unit"]] = d["atoms"]
    return out


def net_atoms_by_unit(want: set) -> dict:
    from full.study import atoms as AT
    out = {}
    with gzip.open(AT.CACHE / "network.jsonl.gz", "rt") as fh:
        for ln in fh:
            d = json.loads(ln)
            if d["unit"] in want:
                out[d["unit"]] = d["atoms"]
    return out


def git_hash() -> str:
    import re
    import subprocess
    root = Path(__file__).resolve().parents[2]
    try:
        h = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=10).stdout.strip()
        if re.fullmatch(r"[0-9a-f]{40}", h):  # GPU-server copy without .git: git may print "HEAD"
            return h
    except (OSError, subprocess.SubprocessError):
        pass
    p = root / "GIT_COMMIT"
    return p.read_text().strip() if p.exists() else "unknown"


def new_run(name: str) -> Path:
    base = RUNS / f"{time.strftime('%Y-%m-%d-%H%M')}-xv-views-{name}"
    d, i = base, 1
    while True:
        try:
            d.mkdir(parents=True)
            return d
        except FileExistsError:
            i += 1
            d = Path(f"{base}-{i}")


def main():
    import numpy as np
    from full.study import atoms as AT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--k", type=int, default=4, help="augmented views per train unit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N train (N/2 val) static units per corpus")
    ap.add_argument("--dsmall", default=os.environ.get("DSMALL"))
    ap.add_argument("--split", default=None, help="split JSON whose parts replace the unit-set parts (e.g. "
                    "data/build/splits/s-camp.json)")
    ap.add_argument("--train-only", default="", help="comma list of corpora kept only in train (e.g. msrc)")
    ap.add_argument("--groups", default=None, help="CV group CSV (corpus, id, group), e.g. "
                    "data/study/groups_tlsh30_dsmall_msrctarget.csv; replaces nd_group")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="keep this share of the train static units per corpus (F3 training size)")
    ap.add_argument("--inject", type=float, default=0.0, help="E31 mitigation: inject benign items into a static "
                    "malware augmented view with this probability (0 = off)")
    ap.add_argument("--inject-pool", default=None, help="benign-item pool JSON (adv/attack.py prep cand_static.json)")
    ap.add_argument("--inject-k", type=int, default=8, help="benign symbols/imports added per injected view")
    ap.add_argument("--inject-pad", type=int, default=24, help="filler S3 strings added per injected view")
    a = ap.parse_args()
    spec = load_spec(a.spec)
    run = new_run(a.name)
    logf = open(run / "log.txt", "a")

    def log(*x):
        m = time.strftime("%H:%M:%S ") + " ".join(map(str, x))
        print(m, flush=True)
        logf.write(m + "\n")
        logf.flush()
    t0 = time.time()
    S, N = load_units(a.dsmall, load_groups(a.groups), load_split(a.split) if a.split else None,
                      tuple(x for x in a.train_only.split(",") if x))
    if a.limit:  # keep both parts in the debug set
        S = [u for c in ("paired", "iotmal", "msrc", "iotfw") for part, m in (("train", a.limit), ("val", a.limit // 2))
             for u in [x for x in S if x["corpus"] == c and x["part"] == part][:m]]
        bins = {u["unit"] for u in S}
        N = [u for u in N if u["bin"] in bins]
    frac_counts = None
    if a.train_frac < 1:
        S, N, frac_counts = train_subset(S, N, a.train_frac, a.seed)
        log("train-frac", a.train_frac, json.dumps(frac_counts))
    log(f"units: static {len(S)} network {len(N)} ({time.time() - t0:.0f}s)")
    sat = static_atoms_by_unit({u["unit"] for u in S})
    nat = net_atoms_by_unit({u["unit"] for u in N})
    S = [u for u in S if u["unit"] in sat]
    N = [u for u in N if u["unit"] in nat]
    tok = str(P.WORK / "hf/jina_tokenizer.json")
    dsmall = a.dsmall or str(P.WORK / "data/study/dsmall.json")
    cfg = {"kind": "xv-views", "args": vars(a), "spec": spec, "spec_path": os.path.abspath(a.spec),
           "git": git_hash(), "seed": a.seed, "atoms_cache": str(AT.CACHE),
           "groups_sha256": sha_file(a.groups) if a.groups else None,
           "split_sha256": sha_file(a.split) if a.split else None, "nhash": NHASH, "dsmall": dsmall, "dsmall_sha256": sha_file(dsmall),
           "atoms_meta": json.load(open(AT.CACHE / "meta.json")), "tokenizer": tok if os.path.exists(tok) else None,
           "train_frac": a.train_frac, "train_frac_counts": frac_counts,
           "inject": {"p": a.inject, "k": a.inject_k, "pad": a.inject_pad, "pool": a.inject_pool} if a.inject > 0 else None,
           "host": os.uname().nodename, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(cfg, open(run / "config.json", "w"), indent=1)
    with open(run / "units.jsonl", "w") as fh:
        for u in S + N:
            fh.write(json.dumps(u) + "\n")
    split = {}
    for u in S:
        p = u["part"] if u["part"] in ("train", "test") else f"val-{u['half']}"
        split.setdefault(p, {}).setdefault("static_sha256", []).append(u["unit"])
        if u["corpus"] == "paired":
            split[p].setdefault("paired_md5", []).append(u["md5"])
    for u in N:
        p = u["part"] if u["part"] in ("train", "test") else f"val-{u['half']}"
        split.setdefault(p, {}).setdefault("runs", []).append(u["unit"])
    json.dump({p: {k: sorted(v) for k, v in d.items()} for p, d in sorted(split.items())},
              open(run / "split.json", "w"))
    log("parts", {p: {k: len(v) for k, v in d.items()} for p, d in split.items()})
    inj = None
    if a.inject > 0:
        raw = json.load(open(a.inject_pool))
        inj = {"p": a.inject, "k": a.inject_k, "pad": a.inject_pad,
               "pool": {atom: [[atom.split(".")[0], x[0], x[1]] for x in cand] for atom, cand in raw.items()}}
    mal_tr = {u["unit"] for u in S if u["part"] == "train" and u["label"] == 1}
    jobs = [("static", u["unit"], sat[u["unit"]], a.k if u["part"] == "train" else 0, a.seed,
             a.inject > 0 and u["unit"] in mal_tr) for u in S]
    jobs += [("network", u["unit"], nat[u["unit"]], a.k if u["part"] == "train" else 0, a.seed, False) for u in N]
    jobs.sort(key=lambda j: (j[0] == "static", -j[3]))  # network augmentation (slow) first
    indptr, indices, data = [0], [], []
    n, need_cut = Counter(), Counter()
    with gzip.open(run / "texts.jsonl.gz.part", "wt") as fh, \
            ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(spec, tok, inj)) as ex:
        for i, res in enumerate(ex.map(_job, jobs, chunksize=4)):
            for view, unit, k, text, need, h in res:
                fh.write(json.dumps({"view": view, "unit": unit, "k": k, "text": text, "n_need": need},
                                    ensure_ascii=False) + "\n")
                indices.extend(x for x, _ in h)
                data.extend(c for _, c in h)
                indptr.append(len(indices))
                n[(view, k > 0)] += 1
                need_cut[view] += int(need > spec[view]["budget"])
            if i % 2000 == 0:
                log(f"views {i}/{len(jobs)} {time.time() - t0:.0f}s")
    os.replace(run / "texts.jsonl.gz.part", run / "texts.jsonl.gz")
    np.savez_compressed(run / "hash.npz", indptr=np.array(indptr, np.int64), indices=np.array(indices, np.int32),
                        data=np.array(data, np.float32), nhash=NHASH)
    rep = {"texts": {f"{v}|{'aug' if aug else 'base'}": c for (v, aug), c in sorted(n.items())},
           "need_over_budget": dict(need_cut), "seconds": round(time.time() - t0)}
    json.dump(rep, open(run / "done.json", "w"), indent=1)
    log("done", json.dumps(rep))
    print(run)


if __name__ == "__main__":
    main()
