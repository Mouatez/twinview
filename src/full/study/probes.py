"""Study Step 4: feature-set probes F1 (hashed bag-of-tokens) and F2 (frozen jina), decision rule, top sets.

    python -I src/full/study/probes.py f1    --name f1 [--seeds 5] [--jobs 90] [--sets all|smoke] [--resume <run>]
    python -I src/full/study/probes.py texts --f1 <F1 run> --name f2 [--top 8]     # candidate texts (CPU)
    $PY src/full/study/probes.py embed --run <F2 run> --gpus 0,1,2,3,4,6,7         # GPU env (scripts/env.sh)
    python -I src/full/study/probes.py f2    --run <F2 run> [--jobs 90]             # probes on the embeddings
    python -I src/full/study/probes.py decide --f1 <F1 run> [--write-top]          # -> <F1 run>/decision.json
    python -I src/full/study/probes.py final --f1 <F1 run> --f2 <F2 run>         # -> study/top_sets.json
    python -I src/full/study/probes.py spec  --f2 <F2 run>                         # -> study/spec_v1.json

Units: D-small study-train + study-val (study/dsmall.json), pooled; the test split stays closed. Static unit =
analysed sha256, network unit = sandbox run (paired). Atoms come from study/atoms/*.jsonl.gz (atoms.py).

Protocol: 5 CV seeds; per seed a 5-fold StratifiedGroupKFold, groups = nd_group (iotfw: image group via
nd_group), replaced for iotfw and msrc by the TLSH <= 30 single-linkage groups of groups.py when the groups file
exists (STUDY_GROUPS, default study/groups_tlsh30_dsmall_msrctarget.csv: iotfw TLSH groups, msrc = build
target of msrc.meta.db; STUDY_GROUPS=none = the P0 groups; run 2026-12-03-0915-study-f1-v2 used
groups_tlsh30_dsmall.csv, where TLSH also links msrc into 3 groups).
`f1 --tasks famM,loaoM` runs a subset of the tasks; `decide --override <run>` takes those tasks (oof, metrics
and task folds) from that run. All metrics use out-of-fold predictions; a seed's metric is computed on its own predictions and
the reported value is the mean over seeds. Tasks:
  famP   static family macro-F1, paired (AVClass family5, classes with >= 10 units)
  famM   static family macro-F1, iotmal + msrc (manifest family, classes with >= 10 units)
  detM   detection AUROC (malware = paired, iotmal, msrc vs iotfw) on the subset matched on
         ISA x linkage x stripped x size bin (log2): per cell the same number of malware and benign units
  detA   detection AUROC on all units (leakage gap = detA - detM, computed for every set)
  detH   iotfw source-holdout AUROC: per source s, train without iotfw of s, test = iotfw of s + one malware
         fold; mean over sources
  famN   network family macro-F1 on active runs (n_kept >= 10)
  loaoD  leave one ISA out (cross-ISA claim): train on the other ISAs (and no group of the test ISA), test on
         the units of one ISA (m68k + sh4 = one part, as splits/loao-m68k-sh4); detection AUROC per ISA, mean
  loaoP, loaoM  the same for famP and famM; macro-F1 of the pooled held-out predictions
         (seed-independent: one fit per ISA, the same predictions for every seed)
  ret    cross-view retrieval: CCA (pdim 128, k 32, reg 0.1, stage2_eval.cca_fit) fit on the train-fold
         pairs (static of the binary, each active run); F1 first reduces each view with a truncated SVD (256, Gram form, top 20 000 columns)
         on the train fold. Queries = test-fold binaries with an active run, gallery = test-fold active runs
         of the same ISA. Rank with half-rank ties (evaluate.retrieval). Metric MRR (s2n).
Probes: lr = logistic regression (F1: log1p counts, L2 rows, top 20 000 train columns by df, C=10; F2: evaluate.logreg) and
lgbm = LightGBM (100 trees, 31 leaves, max_bin 63, colsample 0.3, top 5 000 columns by df, 1 thread;
  not for detA and not for the field-level sets).
CIs: cluster bootstrap over nd_group (1 000 resamples), per resample the metric is averaged over seeds.

Run dir WORK/runs/<YYYY-MM-DD-HHMM>-study-<name>/: config.json (args, git commit, seeds, sets), units.json
(unit ids, part, labels), oof/<set>.npz (raw predictions per seed), metrics.json, log.txt; decide writes
decision.json + study/top_sets.json.
Resume: `f1 --resume <run>` reuses the run dir and its config; a (set, task, probe) job whose predictions are
in oof/<set>.npz for all seeds is skipped. metrics.json is computed from all oof files at the end.
Masks: every F1 set has the base masks (static c2 + tool + alias, network c2 + alias; leakage control 3 of the
plan) unless its name has `@raw` (no mask) or a mask variant (`:` + flags).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import multiprocessing as _mp

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per worker
    os.environ.setdefault(_v, os.environ.get("STUDY_THREADS", "1"))

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feas"))
from full import paths as P  # noqa: E402
try:  # the GPU python (embed) has no pyelftools; it does not need the atoms
    from full.study import atoms as AT  # noqa: E402
except ImportError:
    AT = None

FORK = _mp.get_context("fork")  # workers share the parent data (Python 3.14 default is forkserver)
RUNS = Path(os.environ.get("RUNS", P.WORK / "runs"))
STUDY = P.WORK / "data/study"
NFEAT = 1 << 18
SEEDS = 5
FOLDS = 5
MIN_CLASS = 10
ACTIVE = 10
LEAK_T = 0.15
LGBM_COLS = 5000
LR_COLS = 20000
STATIC_TASKS = ["famP", "famM", "detM", "detA", "detH", "loaoD", "loaoP", "loaoM"]
NET_TASKS = ["famN"]
PRIMARY = {"static": ["famP", "famM", "detM", "detH", "loaoD", "loaoP", "loaoM", "ret"], "network": ["famN", "ret"]}
BASE_FLAGS = {"static": ["alias", "c2", "tool"], "network": ["alias", "c2"]}
LOAO_PART = {"m68k": "m68k+sh4", "sh4": "m68k+sh4"}
GROUPS = os.environ.get("STUDY_GROUPS", "")
# iotfw: nd_group + TLSH <= 30 single linkage inside D-small; msrc: build target (groups.py --msrc target)
DEFAULT_GROUPS = "groups_tlsh30_dsmall_msrctarget.csv"
MAL = ("paired", "iotmal", "msrc")


# ---------------------------------------------------------------- utilities
def git_hash() -> str:
    import subprocess
    f = P.REPO / "GIT_COMMIT"
    if f.exists():
        return f.read_text().strip()
    try:
        return subprocess.run(["git", "-C", str(P.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def new_run(name: str) -> Path:
    base = RUNS / f"{time.strftime('%Y-%m-%d-%H%M')}-study-{name}"
    d, k = base, 1
    while True:
        try:
            d.mkdir(parents=True)
            return d
        except FileExistsError:
            k += 1
            d = Path(f"{base}-{k}")


class Log:
    def __init__(self, path):
        self.fh = open(path, "a")

    def __call__(self, *x):
        s = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(s, flush=True)
        self.fh.write(s + "\n")
        self.fh.flush()


def macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1)
    f = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    present = cm.sum(1) > 0
    return float(f[present].mean()) if present.any() else float("nan")


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    from scipy.stats import rankdata
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------------------------------------------------------------- units and labels
def load_units(cache: Path):
    """Static and network units of D-small with labels; atoms per unit."""
    want = AT.load_dsmall(os.environ.get("DSMALL"))
    man = {}
    for r in csv.DictReader(open(P.BUILD / "manifest.csv")):
        if (r["corpus"], r["id"]) in want:
            man[(r["corpus"], r["id"])] = r
    sha = AT.static_sha(list(man.values()))
    bysha = {}
    for key, s in sha.items():
        bysha.setdefault(s, key)
    S_at, S_u = {}, []
    with gzip.open(cache / "static.jsonl.gz", "rt") as fh:
        for ln in fh:
            d = json.loads(ln)
            if d["unit"] not in bysha:
                continue
            key = bysha[d["unit"]]
            r = man[key]
            S_at[d["unit"]] = d["atoms"]
            size = int(r["size"] or 0)
            S_u.append({"unit": d["unit"], "corpus": key[0], "id": key[1], "part": want[key], "md5": r["md5"],
                        "isa": r["isa"], "linkage": r["linkage"], "stripped": r["stripped"],
                        "sizebin": int(math.log2(max(size, 1))), "family": r["family5"] or r["family"] or "",
                        "family_m": r["family"], "nd_group": r["nd_group"] or r["image_group"] or d["unit"],
                        "fw_source": r["fw_source"], "ghidra": bool(d.get("ghidra"))})
    pbin = {r["md5"] or r["id"]: r for k, r in man.items() if k[0] == "paired"}
    N_at, N_u = {}, []
    with gzip.open(cache / "network.jsonl.gz", "rt") as fh:
        for ln in fh:
            d = json.loads(ln)
            md5 = d["unit"].split("_", 1)[0]
            if md5 not in pbin:
                continue
            r = pbin[md5]
            N_at[d["unit"]] = d["atoms"]
            N_u.append({"unit": d["unit"], "md5": md5, "isa": r["isa"], "family": r["family5"] or "",
                        "nd_group": r["nd_group"] or md5, "part": want[("paired", r["id"])],
                        "active": int(d.get("n_kept", 0) >= ACTIVE)})
    gf = GROUPS or str(STUDY / DEFAULT_GROUPS)
    if gf != "none" and Path(gf).exists():
        new = {(r["corpus"], r["id"]): r["group"] for r in csv.DictReader(open(gf))}
        for u in S_u:
            u["nd_group_p0"] = u["nd_group"]
            u["nd_group"] = new.get((u["corpus"], u["id"]), u["nd_group"])
    return S_u, S_at, N_u, N_at


def build_tasks(S_u, N_u, seeds):
    """Task -> {view, idx (unit rows), y (int), classes, groups, folds[seed] = fold id per row}."""
    from sklearn.model_selection import StratifiedGroupKFold
    T = {}

    def add(name, view, idx, ylab, groups, strat=None):
        idx = np.asarray(idx)
        classes = sorted(set(ylab))
        y = np.array([classes.index(v) for v in ylab])
        g = np.array(groups)
        st = y if strat is None else np.array([sorted(set(strat)).index(v) for v in strat])
        folds = {}
        for s in seeds:
            f = np.full(len(idx), -1)
            for j, (_, te) in enumerate(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=s).split(idx, st, g)):
                f[te] = j
            folds[s] = f
        T[name] = {"view": view, "idx": idx, "y": y, "classes": classes, "groups": g, "folds": folds}

    def fam(units, key, sel):
        rows = [i for i, u in enumerate(units) if sel(u) and u[key] not in ("", "other")]
        c = Counter(units[i][key] for i in rows)
        rows = [i for i in rows if c[units[i][key]] >= MIN_CLASS]
        return rows, [units[i][key] for i in rows]

    rows, ys = fam(S_u, "family", lambda u: u["corpus"] == "paired")
    add("famP", "static", rows, ys, [S_u[i]["nd_group"] for i in rows])
    rows, ys = fam(S_u, "family_m", lambda u: u["corpus"] in ("iotmal", "msrc"))
    add("famM", "static", rows, ys, [S_u[i]["nd_group"] for i in rows])
    det = [i for i, u in enumerate(S_u) if u["corpus"] in MAL + ("iotfw",)]
    lab = lambda i: int(S_u[i]["corpus"] != "iotfw")  # noqa: E731
    add("detA", "static", det, [lab(i) for i in det], [S_u[i]["nd_group"] for i in det])
    cell = defaultdict(lambda: ([], []))
    for i in det:
        u = S_u[i]
        cell[(u["isa"], u["linkage"], u["stripped"], u["sizebin"])][lab(i)].append(i)
    rng = np.random.default_rng(0)
    matched = []
    for k in sorted(cell):
        b, m = cell[k]
        n = min(len(b), len(m))
        if n:
            matched += list(rng.choice(sorted(b), n, replace=False)) + list(rng.choice(sorted(m), n, replace=False))
    matched = sorted(int(i) for i in matched)
    add("detM", "static", matched, [lab(i) for i in matched], [S_u[i]["nd_group"] for i in matched])
    T["detH"] = dict(T["detA"], holdout=[S_u[i]["fw_source"] for i in det])
    for name, base in (("loaoD", "detA"), ("loaoP", "famP"), ("loaoM", "famM")):
        T[name] = dict(T[base], holdout=[LOAO_PART.get(S_u[i]["isa"], S_u[i]["isa"]) for i in T[base]["idx"]],
                       holdout_mode="isa")
    rows = [i for i, u in enumerate(N_u) if u["active"]]
    c = Counter(N_u[i]["family"] for i in rows if N_u[i]["family"] not in ("", "other"))
    rows = [i for i in rows if c.get(N_u[i]["family"], 0) >= MIN_CLASS]
    add("famN", "network", rows, [N_u[i]["family"] for i in rows], [N_u[i]["nd_group"] for i in rows])
    # retrieval: binaries (static rows of paired units) with >= 1 active run
    srow = {u["md5"]: i for i, u in enumerate(S_u) if u["corpus"] == "paired"}
    runs = defaultdict(list)
    for j, u in enumerate(N_u):
        if u["active"] and u["md5"] in srow:
            runs[u["md5"]].append(j)
    bins = sorted(runs)
    add("ret", "pair", [srow[b] for b in bins], [S_u[srow[b]]["isa"] for b in bins],
        [S_u[srow[b]]["nd_group"] for b in bins])
    T["ret"]["runs"] = [runs[b] for b in bins]
    T["ret"]["bins"] = bins
    return T


# ---------------------------------------------------------------- feature sets
def default_sets(gh_ok: bool, smoke: bool = False) -> list[dict]:
    """F1 sets. view static/network: atoms + mask flags; subset 'gh' = units with Ghidra output only.
    All sets carry the base masks (BASE_FLAGS); `@raw` = no mask; `:<flags>` = a mask variant."""
    sg = [g for g in AT.STATIC_GROUPS if g not in AT.GH_GROUPS]
    ng = AT.NETWORK_GROUPS
    s_full = [a for g in sg for a in AT.atoms_of_group(g)]
    n_full = [a for g in ng for a in AT.atoms_of_group(g)]
    bridge_s = [a for g in ("SB1", "SB2", "SB3") for a in AT.atoms_of_group(g)]
    S = [{"name": "S.full", "view": "static", "atoms": s_full, "kind": "full"},
         {"name": "N.full", "view": "network", "atoms": n_full, "kind": "full"},
         {"name": "S.full@raw", "view": "static", "atoms": s_full, "flags": [], "kind": "variant", "unit": "raw"},
         {"name": "N.full@raw", "view": "network", "atoms": n_full, "flags": [], "kind": "variant", "unit": "raw"}]
    if smoke:
        S += [{"name": "S.-S3", "view": "static", "atoms": [a for a in s_full if not a.startswith("S3")], "kind": "loo",
               "unit": "S3"},
              {"name": "S.-SB1", "view": "static", "atoms": [a for a in s_full if not a.startswith("SB1")],
               "kind": "loo", "unit": "SB1"},
              {"name": "N.-NB1", "view": "network", "atoms": [a for a in n_full if a != "NB1.seq"], "kind": "loo",
               "unit": "NB1"}]
    else:
        for v, groups, full in (("S", sg, s_full), ("N", ng, n_full)):
            view = "static" if v == "S" else "network"
            for g in groups:
                ga = AT.atoms_of_group(g)
                S.append({"name": f"{v}.-{g}", "view": view, "atoms": [a for a in full if a not in ga], "kind": "loo",
                          "unit": g})
                S.append({"name": f"{v}.only-{g}", "view": view, "atoms": ga, "kind": "only", "unit": g})
        for g in ("S1", "S3", "N2", "SB1"):
            v, full = (("S", s_full) if g[0] == "S" else ("N", n_full))
            view = "static" if v == "S" else "network"
            for a in AT.atoms_of_group(g):
                S.append({"name": f"{v}.-{a}", "view": view, "atoms": [x for x in full if x != a], "kind": "loo",
                          "unit": a})
                S.append({"name": f"{v}.only-{a}", "view": view, "atoms": [a], "kind": "only", "unit": a})
        for a in AT.N9_VARIANTS:
            if a != AT.N9_DEFAULT:
                S.append({"name": f"N.only-{a}", "view": "network", "atoms": [a], "kind": "only", "unit": a})
                S.append({"name": f"N.full@{a}", "view": "network",
                          "atoms": [x for x in n_full if x != AT.N9_DEFAULT] + [a], "kind": "variant", "unit": a})
        # bridge block as one unit, and the bridge-only view pair (cross-view link without C2 identity)
        S.append({"name": "S.-SB", "view": "static", "atoms": [a for a in s_full if a not in bridge_s], "kind": "loo",
                  "unit": "SB"})
        S.append({"name": "S.only-SB", "view": "static", "atoms": bridge_s, "kind": "only", "unit": "SB"})
        for fl in (["c2", "tool"], ["alias", "c2"], ["alias", "tool"], ["alias", "c2", "ports", "tool"]):
            S.append({"name": "S.full:" + "+".join(fl), "view": "static", "atoms": s_full, "flags": fl,
                      "kind": "mask"})
        for fl in (["c2"], ["alias"], ["alias", "c2", "ports"], ["alias", "c2", "ports", "ts"]):
            S.append({"name": "N.full:" + "+".join(fl), "view": "network", "atoms": n_full, "flags": fl,
                      "kind": "mask"})
    if gh_ok and not smoke:
        s8 = AT.atoms_of_group("S8")
        sb4 = AT.atoms_of_group("SB4")
        S += [{"name": "S.full@gh", "view": "static", "atoms": s_full, "subset": "gh", "kind": "full"},
              {"name": "S.full+S8@gh", "view": "static", "atoms": s_full + s8, "subset": "gh", "kind": "add",
               "unit": "S8"},
              {"name": "S.only-S8@gh", "view": "static", "atoms": s8, "subset": "gh", "kind": "only", "unit": "S8"},
              {"name": "S.only-S5@gh", "view": "static", "atoms": AT.atoms_of_group("S5"), "subset": "gh",
               "kind": "only", "unit": "S5@gh"},
              {"name": "S.-S5+S8@gh", "view": "static", "atoms": [x for x in s_full if not x.startswith("S5")] + s8,
               "subset": "gh", "kind": "swap", "unit": "S8-for-S5"},
              {"name": "S.full+SB4@gh", "view": "static", "atoms": s_full + sb4, "subset": "gh", "kind": "add",
               "unit": "SB4"},
              {"name": "S.only-SB4@gh", "view": "static", "atoms": sb4, "subset": "gh", "kind": "only",
               "unit": "SB4"}]
        for a in s8:
            S.append({"name": f"S.only-{a}@gh", "view": "static", "atoms": [a], "subset": "gh", "kind": "only",
                      "unit": a})
            S.append({"name": f"S.full+{a}@gh", "view": "static", "atoms": s_full + [a], "subset": "gh",
                      "kind": "add", "unit": a})
    for s in S:
        s.setdefault("flags", list(BASE_FLAGS[s["view"]]))
        s.setdefault("subset", "")
    return S


def ret_partner(s: dict, sets: dict) -> str:
    """Static set -> network partner (and the reverse) for the retrieval task: the full set of the other view
    with the same masking state (masked or @raw)."""
    other = "N" if s["view"] == "static" else "S"
    want = f"{other}.full@raw" if not s["flags"] else f"{other}.full"
    return want if want in sets else f"{other}.full"


# ---------------------------------------------------------------- hashed matrices
_G: dict = {}


def atom_matrix(view: str, atom: str, flags: tuple):
    """Hashed count matrix [n_units, NFEAT] of one atom under masks (cached in _G)."""
    from sklearn.feature_extraction import FeatureHasher
    key = (view, atom, flags)
    if key not in _G["mat"]:
        units = _G["S_u"] if view == "static" else _G["N_u"]
        at = _G["S_at"] if view == "static" else _G["N_at"]
        docs = [AT.tokens(atom, AT.mask([tuple(x) for x in at[u["unit"]].get(atom, [])], set(flags))) for u in units]
        _G["mat"][key] = FeatureHasher(NFEAT, input_type="string", alternate_sign=False).transform(docs).tocsr()
    return _G["mat"][key]


MASK_GROUPS = {"c2": {"S3", "S8", "N1", "N2", "N5", "N9"}, "ports": {"N2", "N3", "N5", "N9"}, "ts": {"N6"},
               "alias": AT.ALIAS_GROUPS if AT else set(),
               "tool": {"S1", "S2", "S3", "S4", "S7", "S8", "S9"}}


def set_matrix(s: dict):
    from sklearn.preprocessing import normalize
    X = None
    for a in s["atoms"]:
        g = AT.GROUP.get(a, a[:2])
        fl = tuple(sorted(f for f in s["flags"] if g in MASK_GROUPS[f]))
        M = atom_matrix(s["view"], a, fl)
        X = M.copy() if X is None else X + M
    X = X.astype(np.float32)
    X.data = np.log1p(X.data)
    return normalize(X)


# ---------------------------------------------------------------- probes
def top_cols(Xtr, cap: int, min_df: int = 2):
    """Columns with >= min_df train units, at most cap by document frequency (sorted)."""
    df = np.bincount(Xtr.indices, minlength=Xtr.shape[1])
    nz = np.where(df >= min_df)[0]
    if len(nz) > cap:
        nz = np.sort(nz[np.argsort(-df[nz], kind="stable")[:cap]])
    return nz


class GramSVD:
    """Truncated SVD of a sparse train matrix through its Gram matrix (n_train << n_features); no centering."""

    def __init__(self, k: int, cap: int = 20000):
        self.k, self.cap = k, cap

    def fit(self, X):
        self.cols = top_cols(X, self.cap)
        Xc = X[:, self.cols]
        w, U = np.linalg.eigh((Xc @ Xc.T).toarray().astype(np.float64))
        o = np.argsort(-w)[: self.k]
        w, U = np.maximum(w[o], 1e-9), U[:, o]
        self.V = np.asarray(Xc.T @ (U / np.sqrt(w))).astype(np.float32)
        return self

    def transform(self, X):
        return np.asarray(X[:, self.cols] @ self.V)


def fit_predict(probe: str, Xtr, ytr, Xte, ncls: int, dense: bool):
    """-> score matrix [n_te, ncls] (class probabilities). No usable column (e.g. an atom that a mask
    removes in full): the train class shares (a constant score)."""
    if not dense and len(top_cols(Xtr, 1, 3 if probe == "lgbm" else 2)) == 0:
        out = np.zeros((Xte.shape[0], ncls))
        out[:] = np.bincount(ytr, minlength=ncls) / len(ytr)
        return out
    if len(set(ytr.tolist())) < 2:
        out = np.zeros((Xte.shape[0], ncls))
        out[:, ytr[0]] = 1
        return out
    if probe == "lr":
        from sklearn.linear_model import LogisticRegression
        if dense:
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
        else:
            nz = top_cols(Xtr, LR_COLS)
            Xtr, Xte = Xtr[:, nz], Xte[:, nz]
            clf = LogisticRegression(C=10.0, max_iter=500, tol=1e-3)
        clf.fit(Xtr, ytr)
        cl = list(clf.classes_)
    else:
        import lightgbm as lgb
        if not dense:  # columns with >= 3 train units, at most LGBM_COLS by document frequency
            nz = top_cols(Xtr, LGBM_COLS, 3)
            Xtr, Xte = Xtr[:, nz], Xte[:, nz]
        clf = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=31, min_child_samples=5,
                                 colsample_bytree=0.3, max_bin=63, subsample=0.8, subsample_freq=1, n_jobs=1, verbose=-1,
                                 random_state=0)
        clf.fit(Xtr, ytr)
        cl = list(clf.classes_)
    P_ = clf.predict_proba(Xte)
    out = np.zeros((Xte.shape[0], ncls))
    out[:, cl] = P_
    return out


def task_name_is_det(task: dict) -> bool:
    return task["classes"] == [0, 1]


def run_cls(X, task: dict, seed: int, probe: str, dense: bool, keep=None):
    """Out-of-fold scores [n, ncls] for one seed (rows of task idx; keep = bool mask of usable rows)."""
    idx, y, f = task["idx"], task["y"], task["folds"][seed]
    k = len(task["classes"])
    out = np.full((len(idx), k), np.nan)
    use = np.ones(len(idx), bool) if keep is None else keep
    Xi = X[idx]
    if task.get("holdout_mode") == "isa":  # LOAO: test = all units of one ISA, train = the other ISAs
        h, g = np.array(task["holdout"]), task["groups"]
        scores = {}
        for s in sorted(set(h)):
            te = use & (h == s)
            tr = use & (h != s) & ~np.isin(g, g[te])
            if te.any() and tr.any():
                p = fit_predict(probe, Xi[tr], y[tr], Xi[te], k, dense)
                scores[s] = (np.where(te)[0], p if not task_name_is_det(task) else p[:, 1])
        return scores
    if "holdout" in task:  # detH: per source, test = benign of the source + malware of one fold
        src = np.array(task["holdout"])
        srcs = sorted(s for s in set(src) if s)
        scores = {}
        for j, s in enumerate(srcs):
            mfold = j % FOLDS
            te = use & (((y == 0) & (src == s)) | ((y == 1) & (f == mfold)))
            tr = use & ~te & ~((y == 1) & (f == mfold)) & ~((y == 0) & (src == s))
            scores[s] = (np.where(te)[0], fit_predict(probe, Xi[tr], y[tr], Xi[te], k, dense)[:, 1])
        return scores
    for j in range(FOLDS):
        te = use & (f == j)
        tr = use & (f != j)
        if te.any() and tr.any():
            out[te] = fit_predict(probe, Xi[tr], y[tr], Xi[te], k, dense)
    return out


def run_ret(Xs, Xn, task: dict, seed: int, svd: bool, keep=None):
    """Reciprocal rank per query binary for one seed (nan = no query)."""
    from evaluate import retrieval
    from stage2_eval import cca_apply, cca_fit
    idx, f, runs = task["idx"], task["folds"][seed], task["runs"]
    isa = np.array(task["classes"])[task["y"]]
    use = np.ones(len(idx), bool) if keep is None else keep
    rr = np.full(len(idx), np.nan)
    for j in range(FOLDS):
        trb = np.where(use & (f != j))[0]
        teb = np.where(use & (f == j))[0]
        if not len(teb) or len(trb) < 20:
            continue
        ps = [idx[b] for b in trb for _ in runs[b]]
        pn = [r for b in trb for r in runs[b]]
        S_tr, N_tr = Xs[idx[trb]], Xn[sorted(set(pn))]
        if svd:
            sv_s = GramSVD(min(256, S_tr.shape[0] - 1)).fit(S_tr)
            sv_n = GramSVD(min(256, N_tr.shape[0] - 1)).fit(N_tr)
            fs, fn = sv_s.transform, sv_n.transform
        else:
            fs = fn = lambda Z: np.asarray(Z)  # noqa: E731
        m = cca_fit(fs(Xs[ps]), fn(Xn[pn]), 128, 32)
        q = cca_apply(m, fs(Xs[idx[teb]]), "s")
        gr = [r for b in teb for r in runs[b]]
        gk = [str(b) for b in teb for _ in runs[b]]
        ga = [isa[b] for b in teb for _ in runs[b]]
        g = cca_apply(m, fn(Xn[gr]), "n")
        res = retrieval(q, [str(b) for b in teb], g, gk, list(isa[teb]), ga)
        rk = np.asarray(res["ranks"])
        rr[teb] = np.where(rk > 0, 1.0 / np.maximum(rk, 1), np.nan)
    return rr


def metric_of(task_name: str, task: dict, pred, rows=None) -> float:
    """Metric of one seed's predictions (rows = resample of task rows, or None)."""
    if task_name == "ret":
        v = pred if rows is None else pred[rows]
        return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    y = task["y"]
    if task_name in ("loaoP", "loaoM"):  # pooled held-out predictions -> macro-F1
        k = len(task["classes"])
        full = np.full((len(y), k), np.nan)
        for te, sc in pred.values():
            full[te] = sc
        pred = full
    elif task_name in ("detH", "loaoD"):
        vals = []
        for s, (te, sc) in pred.items():
            if rows is None:
                vals.append(auroc(y[te], sc))
            else:
                pos = {r: i for i, r in enumerate(te)}
                sel = [pos[r] for r in rows if r in pos]
                vals.append(auroc(y[te][sel], sc[sel]))
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")
    sc = pred if rows is None else pred[rows]
    yy = y if rows is None else y[rows]
    ok = np.isfinite(sc).all(1)
    if not ok.any():
        return float("nan")
    if task_name.startswith("det") or task_name == "loaoD":
        return auroc(yy[ok], sc[ok, 1])
    return macro_f1(yy[ok], sc[ok].argmax(1), len(task["classes"]))


# ---------------------------------------------------------------- jobs
def _subset_keep(task, s):
    if s.get("subset") != "gh":
        return None
    S_u = _G["S_u"]
    return np.array([S_u[i]["ghidra"] for i in task["idx"]])


def job(args):
    """(set name, task, probe) -> (key, {seed: prediction})."""
    sname, tname, probe = args
    os.environ["OMP_NUM_THREADS"] = "1"
    s = _G["sets"][sname]
    task = _G["tasks"][tname]
    dense = _G["dense"]
    keep = _subset_keep(task, s)
    out = {}
    if tname == "ret":
        part = _G["sets"][ret_partner(s, _G["sets"])]
        st, nt = (s, part) if s["view"] == "static" else (part, s)
        Xs, Xn = _G["X"](st), _G["X"](nt)
        for seed in _G["seeds"]:
            out[seed] = run_ret(Xs, Xn, task, seed, svd=not dense, keep=keep)
    else:
        X = _G["X"](s)
        if task.get("holdout_mode") == "isa":
            p = run_cls(X, task, _G["seeds"][0], probe, dense, keep)
            out = {seed: p for seed in _G["seeds"]}
        else:
            for seed in _G["seeds"]:
                out[seed] = run_cls(X, task, seed, probe, dense, keep)
    return (sname, tname, probe), out


def _X_sparse(s):
    """Set matrix, built in the worker from the shared atom matrices (small per-worker cache)."""
    c = _G.setdefault("xcache", {})
    if s["name"] not in c:
        if len(c) >= 2:
            c.pop(next(iter(c)))
        c[s["name"]] = set_matrix(s)
    return c[s["name"]]


def _atom_job(key):
    view, a, fl = key
    return key, atom_matrix(view, a, fl)


def prebuild(sets, n_jobs):
    """All (atom, mask) matrices of all sets, in the parent before the fork (shared copy-on-write);
    hashed in a fork pool."""
    keys = sorted({(s["view"], a, tuple(sorted(f for f in s["flags"] if AT.GROUP.get(a, a[:2]) in MASK_GROUPS[f])))
                   for s in sets.values() for a in s["atoms"]})
    with ProcessPoolExecutor(n_jobs, mp_context=FORK) as ex:
        for key, m in ex.map(_atom_job, keys, chunksize=1):
            _G["mat"][key] = m


def plan_jobs(sets: dict, tasks: dict, probes) -> list:
    jobs = []
    for s in sets.values():
        tn = STATIC_TASKS if s["view"] == "static" else NET_TASKS
        if s["subset"] == "gh":
            tn = ["famP", "famM", "detM", "detH", "loaoD", "loaoP", "loaoM"]
        for t in tn:
            if t in tasks and len(tasks[t]["idx"]):
                # lgbm: not for detA (the leakage gap uses lr), not for LOAO and not for field-level sets (lr only)
                jobs += [(s["name"], t, p) for p in probes
                         if p != "lgbm" or (t != "detA" and not t.startswith("loao")
                                            and not (s["kind"] in ("loo", "only") and "." in s.get("unit", "")
                                                                  and not s["unit"].startswith(("S8", "N9"))))]
        if "ret" in tasks and len(tasks["ret"]["idx"]) and s["subset"] != "gh":
            jobs.append((s["name"], "ret", "cca"))
    return jobs


def save_oof(run: Path, key, preds):
    sname, tname, probe = key
    d = run / "oof"
    d.mkdir(exist_ok=True)
    arr = {}
    for seed, p in preds.items():
        if isinstance(p, dict):  # detH, loao*
            for src, (te, sc) in p.items():
                arr[f"{tname}__{probe}__s{seed}__{src}__rows"] = te
                arr[f"{tname}__{probe}__s{seed}__{src}__score"] = sc
        else:
            arr[f"{tname}__{probe}__s{seed}"] = p
    f = d / f"{sname}.npz"
    old = dict(np.load(f)) if f.exists() else {}
    tmp = d / f".{sname}.tmp.npz"
    np.savez_compressed(tmp, **{**old, **arr})
    os.replace(tmp, f)


def run_jobs(run, log, sets, tasks, jobs, n_jobs):
    """Fork workers after the matrices are built (copy-on-write)."""
    from concurrent.futures import as_completed
    res = {}
    t0 = time.time()
    with ProcessPoolExecutor(n_jobs, mp_context=FORK) as ex:
        futs = [ex.submit(job, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs)):
            try:
                key, preds = fu.result()
            except Exception as exc:  # noqa: BLE001  (one failed job must not stop the run; resume retries it)
                log(f"job failed: {type(exc).__name__}: {str(exc)[:300]}")
                continue
            res[key] = preds
            save_oof(run, key, preds)
            with open(run / "done_jobs.txt", "a") as fh:
                fh.write("\t".join(key) + "\n")
            if i % 25 == 0 or i + 1 == len(jobs):
                log(f"job {i + 1}/{len(jobs)} {key} {time.time() - t0:.0f}s")
    return res


def summarize_oof(run, sets, tasks, seeds):
    M = {}
    for sname in sets:
        for (t, p), preds in load_oof(run, sname, tasks, seeds).items():
            if t not in tasks:
                continue
            vals = [metric_of(t, tasks[t], preds[s]) for s in seeds]
            M.setdefault(sname, {})[f"{t}/{p}"] = {"mean": float(np.nanmean(vals)), "sd": float(np.nanstd(vals)),
                                                  "per_seed": vals}
    return M


def summarize(res, tasks, seeds):
    M = {}
    for (sname, tname, probe), preds in res.items():
        vals = [metric_of(tname, tasks[tname], preds[s]) for s in seeds]
        M.setdefault(sname, {})[f"{tname}/{probe}"] = {"mean": float(np.nanmean(vals)), "sd": float(np.nanstd(vals)),
                                                       "per_seed": vals}
    return M


def units_dump(run, S_u, N_u, tasks):
    json.dump({"static": S_u, "network": N_u,
               "tasks": {k: {"view": t["view"], "n": int(len(t["idx"])), "classes": t["classes"],
                             "rows": [int(i) for i in t["idx"]]} for k, t in tasks.items()}},
              open(run / "units.json", "w"))
    hashes = {p: {"static": sorted({u["unit"] for u in S_u if u["part"] == p}),
                  "network": sorted({u["unit"] for u in N_u if u["part"] == p})} for p in ("train", "val")}
    json.dump(hashes, open(run / "hashes.json", "w"))


# ---------------------------------------------------------------- F1
def cmd_f1(a):
    run = Path(a.resume) if a.resume else new_run(a.name)
    log = Log(run / "log.txt")
    if a.resume:
        old = json.load(open(run / "config.json"))
        log(f"resume {run} (first start git {old.get('git')})")
        for k in ("seeds", "sets", "probes", "tasks"):
            if k in old.get("args", {}):
                setattr(a, k, old["args"][k] if k != "seeds" else len(old["seeds"]))
    seeds = list(range(a.seeds))
    S_u, S_at, N_u, N_at = load_units(AT.CACHE)
    gh_ok = sum(u["ghidra"] for u in S_u) >= 50
    sets = default_sets(gh_ok and a.sets in ("all", "s8"), a.sets == "smoke")
    if a.sets == "s8":  # the Ghidra subset only (+ the anchors needed for retrieval partners)
        sets = [s for s in sets if s["subset"] == "gh" or s["name"] in ("S.full", "N.full")]
    sets = {s["name"]: s for s in sets}
    tasks = build_tasks(S_u, N_u, seeds)
    log(f"run {run}: static {len(S_u)} units, network {len(N_u)} runs, ghidra {sum(u['ghidra'] for u in S_u)}; "
        f"{len(sets)} sets; tasks " + ", ".join(f"{k}={len(t['idx'])}" for k, t in tasks.items()))
    cfg_f = run / ("config.json" if not a.resume else f"config.resume-{time.strftime('%Y%m%d-%H%M%S')}.json")
    if a.resume:
        assert [s["name"] for s in json.load(open(run / "config.json"))["sets"]] == list(sets), "set list changed"
    json.dump({"cmd": "f1", "args": vars(a), "git": git_hash(), "groups": GROUPS or str(STUDY / DEFAULT_GROUPS), "seeds": seeds, "folds": FOLDS, "nfeat": NFEAT,
               "atoms_cache": str(AT.CACHE), "atoms_meta": json.load(open(AT.CACHE / "meta.json")),
               "dsmall": os.environ.get("DSMALL", str(STUDY / "dsmall.json")), "sets": list(sets.values()),
               "tasks": {k: {"n": int(len(t["idx"])), "classes": t["classes"]} for k, t in tasks.items()}},
              open(cfg_f, "w"), indent=1)
    units_dump(run, S_u, N_u, tasks)
    _G.update(S_u=S_u, S_at=S_at, N_u=N_u, N_at=N_at, mat={}, sets=sets, tasks=tasks, seeds=seeds, dense=False,
              X=_X_sparse)
    t0 = time.time()
    prebuild(sets, a.jobs)
    nnz = sum(m.nnz for m in _G["mat"].values())
    log(f"{len(_G['mat'])} atom matrices built in {time.time() - t0:.0f}s, nnz {nnz}")
    _G["S_at"] = _G["N_at"] = None
    jobs = plan_jobs(sets, tasks, a.probes.split(","))
    if a.tasks:
        jobs = [j for j in jobs if j[1] in a.tasks.split(",")]
    if a.sets == "s8":
        jobs = [j for j in jobs if sets[j[0]]["subset"] == "gh"]
    jobs.sort(key=lambda j: (j[2] != "lgbm", j[1] != "detH"))  # long jobs first
    n_all = len(jobs)
    have = {}
    for sn in sets:
        have[sn] = set(load_oof(run, sn, tasks, seeds)) if (run / "oof" / f"{sn}.npz").exists() else set()
    jobs = [j for j in jobs if (j[1], j[2]) not in have[j[0]]]
    log(f"{n_all} jobs planned, {n_all - len(jobs)} finished before (skipped), {len(jobs)} to run")
    run_jobs(run, log, sets, tasks, jobs, a.jobs)
    M = summarize_oof(run, sets, tasks, seeds)
    json.dump(M, open(run / "metrics.json", "w"), indent=1)
    json.dump({"runtime_s": round(time.time() - t0)}, open(run / "done.json", "w"))
    log(f"done {run}")
    print(run)


# ---------------------------------------------------------------- bootstrap + decision
def cluster_boot(tasks, tname, pa, pb, seeds, n=1000, seed=0):
    """Delta (B - A) of the seed-mean metric with a cluster bootstrap over nd_group."""
    task = tasks[tname]
    g = task["groups"]
    ug, inv = np.unique(g, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(ug))]
    rng = np.random.default_rng(seed)
    a0 = np.nanmean([metric_of(tname, task, pa[s]) for s in seeds])
    b0 = np.nanmean([metric_of(tname, task, pb[s]) for s in seeds])
    d = []
    for _ in range(n):
        rows = np.concatenate([members[k] for k in rng.integers(0, len(ug), len(ug))])
        a = np.nanmean([metric_of(tname, task, pa[s], rows) for s in seeds])
        b = np.nanmean([metric_of(tname, task, pb[s], rows) for s in seeds])
        d.append(b - a)
    d = np.array(d)
    d = d[np.isfinite(d)]
    lo, hi = (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if len(d) else (float("nan"),) * 2
    return {"A": float(a0), "B": float(b0), "delta": float(b0 - a0), "ci95": [lo, hi],
            "sig": bool(len(d) and (lo > 0 or hi < 0))}


def load_oof(run: Path, sname: str, tasks, seeds):
    f = run / "oof" / f"{sname}.npz"
    if not f.exists():
        return {}
    z = dict(np.load(f))
    out = {}
    for k in z:
        parts = k.split("__")
        t, p, s = parts[0], parts[1], int(parts[2][1:])
        if len(parts) == 5:  # detH, loao*: per source / ISA rows + scores
            if parts[4] != "rows":
                continue
            src = parts[3]
            out.setdefault((t, p), {}).setdefault(s, {})[src] = (z[k], z[k.replace("__rows", "__score")])
        else:
            out.setdefault((t, p), {})[s] = z[k]
    return {k: v for k, v in out.items() if all(s in v for s in seeds)}


def rebuild_tasks(run: Path):
    cfg = json.load(open(run / "config.json"))
    U = json.load(open(run / "units.json"))
    seeds = cfg["seeds"]
    tasks = build_tasks(U["static"], U["network"], seeds)
    for k, t in tasks.items():  # same rows as the run (deterministic); check
        assert [int(i) for i in t["idx"]] == U["tasks"][k]["rows"], k
    return cfg, U, tasks, seeds


def best_probe(M, sname, tname, other=None):
    """Probe with the best mean metric on sname among the probes that both sets have."""
    c = {k.split("/")[1]: v["mean"] for k, v in M.get(sname, {}).items() if k.split("/")[0] == tname
         and (other is None or k in M.get(other, {}))}
    c = {k: v for k, v in c.items() if np.isfinite(v)}
    return max(c, key=c.get) if c else None


LEAK_ALIAS = {"S3dec": "S3.xor", "S5mode": "S5.mode"}


def read_leak():
    """Leakage criterion = detection gap (all - matched subset) from study/leak_scores.csv (L2, leak.py);
    corpus-ID AUROC is kept as a descriptive column only (coordinator decision 2026-12-02)."""
    f = STUDY / "leak_scores.csv"
    if not f.exists():
        return {}, None, {}
    out, desc = {}, {}
    for r in csv.DictReader(open(f)):
        a = LEAK_ALIAS.get(r["atom"], r["atom"])
        try:
            out[a] = float(r["det_gap"])
        except (KeyError, ValueError):
            continue
        desc[a] = {k: r.get(k) for k in ("corpus_id_auroc", "det_all", "det_matched", "det_gap", "run")}
    return out, str(f), desc


def _boot_job(args):
    run, tname, probe, sa, sb, nboot = args
    tasks, seeds = _G["tasks"], _G["seeds"]
    A = load_oof(Path(run), sa, tasks, seeds).get((tname, probe))
    B = load_oof(Path(run), sb, tasks, seeds).get((tname, probe))
    if A is None or B is None:
        return args, None
    return args, cluster_boot(tasks, tname, A, B, seeds, nboot)


def cmd_decide(a):
    run = Path(a.f1)
    cfg, U, tasks, seeds = rebuild_tasks(run)
    M = json.load(open(run / "metrics.json"))
    sets = {s["name"]: s for s in cfg["sets"]}
    log = Log(run / "log.txt")
    leak, leak_src, leak_desc = read_leak()
    src_run = {}
    if a.override:
        orun = Path(a.override)
        ocfg, _, otasks, oseeds = rebuild_tasks(orun)
        assert oseeds == seeds
        over = ocfg["args"]["tasks"].split(",")
        OM = json.load(open(orun / "metrics.json"))
        for t in over:
            tasks[t] = otasks[t]
            src_run[t] = str(orun)
            for sn in M:
                M[sn] = {k: v for k, v in M[sn].items() if k.split("/")[0] != t}
            for sn, v in OM.items():
                M.setdefault(sn, {}).update({k: x for k, x in v.items() if k.split("/")[0] == t})
        json.dump(M, open(run / f"metrics.override.json", "w"), indent=1)
        log(f"decide: tasks {over} from {orun}")
    _G.update(tasks=tasks, seeds=seeds)
    # comparisons: (unit, A = reference, B = without/with the unit); gain = metric(with) - metric(without)
    comps = []
    for s in sets.values():
        if s["kind"] == "loo":
            ref = "S.full" if s["view"] == "static" else "N.full"
            comps.append((s["unit"], s["view"], s["name"], ref))   # B - A = with - without
        elif s["kind"] == "add":
            comps.append((s["unit"], s["view"], "S.full@gh", s["name"]))
        elif s["kind"] == "swap":  # S8 in place of S5, and S8 alone vs S5 alone (same Ghidra subset)
            comps.append((s["unit"], s["view"], "S.full@gh", s["name"]))
            comps.append(("S8-vs-S5-only", s["view"], "S.only-S5@gh", "S.only-S8@gh"))
        elif s["kind"] in ("mask", "variant"):
            ref = "S.full" if s["view"] == "static" else "N.full"
            comps.append((s["name"], s["view"], ref, s["name"]))   # B - A = variant - full
    jobs = []
    for unit, view, sa, sb in comps:
        for t in PRIMARY[view] + (["detA"] if view == "static" else []):
            p = "cca" if t == "ret" else best_probe(M, sb, t, other=sa)
            if p and t in tasks and not (sets[sb]["subset"] == "gh" and t in ("ret", "detA")):
                jobs.append((src_run.get(t, str(run)), t, p, sa, sb, a.nboot))
    log(f"decide: {len(jobs)} bootstrap comparisons")
    boots = {}
    with ProcessPoolExecutor(a.jobs, mp_context=FORK) as ex:
        for args, r in ex.map(_boot_job, jobs, chunksize=1):
            if r is not None:
                boots[f"{args[4]} vs {args[3]} | {args[1]}/{args[2]}"] = r
    # leakage gap per only-one set (detA - detM) as the fallback leakage score
    gap = {}
    for s in sets.values():
        if s["kind"] == "only" and s["view"] == "static":
            vals = []
            for p in ("lr", "lgbm"):
                dA = M[s["name"]].get(f"detA/{p}", {}).get("mean")
                dM = M[s["name"]].get(f"detM/{p}", {}).get("mean")
                if dA is not None and dM is not None:
                    vals.append(dA - dM)
            if vals:
                gap[s["unit"]] = max(vals)
    decision = {}
    for unit, view, sa, sb in comps:
        if sets[sb]["kind"] in ("mask", "variant"):
            continue
        rows = {k: v for k, v in boots.items() if k.startswith(f"{sb} vs {sa} |") or k.startswith(f"{sa} vs {sb} |")}
        gains = {}
        for k, v in rows.items():
            t = k.split("| ")[1].split("/")[0]
            if t == "detA":
                continue
            sign = -1 if sets[sb]["kind"] == "loo" else 1  # loo: B = without -> gain = A - B
            lo, hi = v["ci95"]
            gains[t] = {"gain": sign * v["delta"], "ci95": sorted([sign * lo, sign * hi]), "probe": k.split("/")[1]}
        useful = [t for t, v in gains.items() if v["ci95"][0] > 0]
        harmful = [t for t, v in gains.items() if v["ci95"][1] < 0]
        ls = leak.get(unit)
        if ls is None:  # group-level unit: max over its atoms; fallback: detection gap
            sub = [v for k, v in leak.items() if k.startswith(unit + ".") or k == unit]
            ls = max(sub) if sub else None
        lsrc = "leak_scores.csv det_gap" if ls is not None else "F1 detA-detM gap"
        if ls is None:
            ls = gap.get(unit)
        leaky = ls is not None and ls > LEAK_T
        if useful and not leaky:
            rule = "1 keep"
        elif useful and leaky:
            rule = "2 keep masked / matched only"
        else:
            rule = "3 drop" if not useful else "?"
        decision[unit] = {"view": view, "useful_tasks": useful, "harmful_tasks": harmful, "gains": gains,
                          "leak_score": ls, "leak_source": lsrc, "f1_gap": gap.get(unit),
                          "leak_desc": leak_desc.get(unit), "rule": rule}
    out = {"f1": str(run), "override": src_run, "leak_file": leak_src, "leak_threshold": LEAK_T, "nboot": a.nboot,
           "comparisons": boots, "decision": decision, "leak_gap_detA_minus_detM": gap}
    top = propose(decision, sets, M, a)
    out["top_sets"] = top
    json.dump(out, open(run / "decision.json", "w"), indent=1)
    dst = STUDY / "top_sets.json"
    if a.write_top:
        json.dump({"source": str(run), "git": git_hash(), "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "sets": top},
                  open(dst, "w"), indent=1)
    log(f"decision: {Counter(d['rule'] for d in decision.values())}; top sets -> {dst if a.write_top else run}")
    for t in top:
        log(f"  {t['name']}: static {t['static']['atoms']} {t['static']['flags']} | network {t['network']['atoms']} "
            f"{t['network']['flags']}")


def propose(decision, sets, M, a):
    """Candidate (static, network) sets for F2/F3 from the F1 decisions (group level wins over field level)."""
    def view_atoms(view):
        groups = AT.STATIC_GROUPS if view == "static" else AT.NETWORK_GROUPS
        keep, masked = [], []
        for g in groups:
            d = decision.get(g)
            if d is None or g in AT.GH_GROUPS:  # not tested, or Ghidra-only (S8, SB4): see T8
                continue
            ga = AT.atoms_of_group(g, best_n9(sets, M) if g == "N9" else AT.N9_DEFAULT)
            if g in ("S1", "S3", "N2", "SB1"):  # field level inside the kept groups
                fk = [x for x in ga if decision.get(x, {}).get("rule", "").startswith("1")]
                fm = [x for x in ga if decision.get(x, {}).get("rule", "").startswith("2")]
                if d["rule"].startswith("3") and not fk and not fm:
                    continue
                keep += fk or (ga if d["rule"].startswith("1") else [])
                masked += fm or (ga if d["rule"].startswith("2") else [])
            elif d["rule"].startswith("1"):
                keep += ga
            elif d["rule"].startswith("2"):
                masked += ga
        return keep, masked

    sk, sm = view_atoms("static")
    nk, nm = view_atoms("network")
    s_full = sets["S.full"]["atoms"]
    n_full = sets["N.full"]["atoms"]
    bs, bn = BASE_FLAGS["static"], BASE_FLAGS["network"]
    bridge = [x for x in s_full if x.startswith("SB")]
    cands = [
        {"name": "T1-lean", "static": {"atoms": sk or s_full, "flags": bs}, "network": {"atoms": nk or n_full, "flags": bn},
         "why": "atoms with a significant utility gain and leakage below the threshold (rule 1), base masks"},
        {"name": "T2-masked", "static": {"atoms": sk + sm or s_full, "flags": bs},
         "network": {"atoms": nk + nm or n_full, "flags": bn},
         "why": "rule 1 + rule 2 atoms, base masks (c2, tool, alias)"},
        {"name": "T3-full-raw", "static": {"atoms": s_full, "flags": []}, "network": {"atoms": n_full, "flags": []},
         "why": "all groups, no mask (leaky upper bound, reference)"},
        {"name": "T4-ports", "static": {"atoms": sk + sm or s_full, "flags": bs + ["ports"]},
         "network": {"atoms": nk + nm or n_full, "flags": bn + ["ports"]},
         "why": "rule 1 + rule 2 atoms, base masks + port mask"},
        {"name": "T5-full-masked", "static": {"atoms": s_full, "flags": bs}, "network": {"atoms": n_full, "flags": bn},
         "why": "all groups, base masks"},
        {"name": "T6-bridge", "static": {"atoms": list(dict.fromkeys((sk + sm or s_full) + bridge)), "flags": bs},
         "network": {"atoms": list(dict.fromkeys((nk + nm or n_full) + ["NB1.seq"])), "flags": bn},
         "why": "rule 1 + rule 2 atoms + all bridge atoms (SB1-SB3, NB1), base masks"},
        {"name": "T8-lean+S8", "static": {"atoms": list(dict.fromkeys((sk or s_full) + [
            a for a in AT.atoms_of_group("S8") if decision.get(a, {}).get("rule", "").startswith("1")])), "flags": bs},
         "network": {"atoms": nk or n_full, "flags": bn},
         "why": "T1 + the S8 atoms of rule 1 (Ghidra; units outside the Ghidra subset have no S8 text)"},
        {"name": "T7-bridge-only", "static": {"atoms": bridge, "flags": bs},
         "network": {"atoms": ["NB1.seq", "N2.scan", "N3.mix", "N7.tags"], "flags": bn},
         "why": "bridge atoms only (no strings, no code text): the C2-free cross-view link"},
    ]
    for c in cands:
        c["static"]["atoms"] = list(dict.fromkeys(c["static"]["atoms"]))
        c["network"]["atoms"] = list(dict.fromkeys(c["network"]["atoms"]))
    return cands


def best_n9(sets, M):
    best, bv = AT.N9_DEFAULT, -1
    for v in AT.N9_VARIANTS:
        n = f"N.only-{v}"
        if n in M:
            x = np.nanmean([M[n].get("famN/lr", {}).get("mean", np.nan), M[n].get("ret/cca", {}).get("mean", np.nan)])
            if np.isfinite(x) and x > bv:
                best, bv = v, x
    return best


# ---------------------------------------------------------------- F2 (frozen jina)
def f2_candidates(top: list[dict]) -> list[dict]:
    """F2 text sets: per candidate and view, json texts at budget 512 and 1024."""
    out = []
    for c in top:
        for view in ("static", "network"):
            s = c[view]
            for b in (512, 1024):
                out.append({"name": f"{c['name']}.{view[0].upper()}.{b}", "cand": c["name"], "view": view,
                            "atoms": s["atoms"], "flags": s["flags"], "budget": b})
    return out  # no dedupe: every candidate keeps its own pair of views (embedding is cheap)


def _text_job(args):
    unit, atoms, todo = args
    out = []
    for name, names, flags, budget in todo:
        text, need = AT.render(AT.set_items(atoms, names, flags), budget, _G["count"])
        out.append((name, unit, text, need))
    return out


def _text_init(tok):
    from feas import serialize as SER
    _G["count"] = SER.Counter_(tok if tok and os.path.exists(tok) else None)


def cmd_texts(a):
    top = json.load(open(a.top))["sets"] if a.top else json.load(open(Path(a.f1) / "decision.json"))["top_sets"]
    cands = f2_candidates(top)
    run = new_run(a.name)
    log = Log(run / "log.txt")
    S_u, S_at, N_u, N_at = load_units(AT.CACHE)
    json.dump({"cmd": "texts", "args": vars(a), "git": git_hash(), "candidates": cands, "top": top,
               "dsmall": os.environ.get("DSMALL", str(STUDY / "dsmall.json"))}, open(run / "config.json", "w"), indent=1)
    (run / "texts").mkdir()
    tok = str(P.WORK / "hf/jina_tokenizer.json")
    fhs = {c["name"]: open(run / "texts" / f"{c['name']}.jsonl", "w") for c in cands}
    t0 = time.time()
    for view, units, at in (("static", S_u, S_at), ("network", N_u, N_at)):
        todo = [(c["name"], c["atoms"], c["flags"], c["budget"]) for c in cands if c["view"] == view]
        if not todo:
            continue
        jobs = [(u["unit"], at[u["unit"]], todo) for u in units]
        with ProcessPoolExecutor(a.jobs, initializer=_text_init, initargs=(tok,), mp_context=FORK) as ex:
            for res in ex.map(_text_job, jobs, chunksize=32):
                for name, unit, text, need in res:
                    fhs[name].write(json.dumps({"unit": unit, "text": text, "n_need": need}, ensure_ascii=False) + "\n")
        log(f"{view} texts: {len(jobs)} units x {len(todo)} sets, {time.time() - t0:.0f}s")
    for f in fhs.values():
        f.close()
    units_dump(run, S_u, N_u, build_tasks(S_u, N_u, list(range(a.seeds))))
    cfg = json.load(open(run / "config.json"))
    cfg["seeds"] = list(range(a.seeds))
    json.dump(cfg, open(run / "config.json", "w"), indent=1)
    print(run)


def _embed_worker(gpu: str, run: str, names: list[str], max_tokens: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import torch
    import model as M
    dev = torch.device("cuda")
    tok = M.load_tokenizer()
    model = M.load_model(device=dev).eval()
    cfg = json.load(open(Path(run) / "config.json"))
    cands = {c["name"]: c for c in cfg["candidates"]}
    for n in names:
        c = cands[n]
        rows = [json.loads(x) for x in open(Path(run) / "texts" / f"{n}.jsonl")]
        pre = M.PREFIXES["jina"]["static" if c["view"] == "static" else "net"]
        ids = M.tokenize(tok, [pre + r["text"] for r in rows], c["budget"] + 64)
        t0 = time.time()
        E = M.embed_ids(model, tok, ids, dev, "last", max_tokens=max_tokens)
        np.save(Path(run) / "emb" / f"{n}.npy", E)
        json.dump({"units": [r["unit"] for r in rows], "ntok": [len(x) for x in ids], "gpu": gpu,
                   "seconds": round(time.time() - t0, 1), "device": torch.cuda.get_device_name(dev)},
                  open(Path(run) / "emb" / f"{n}.json", "w"))
        print(f"gpu {gpu}: {n} {E.shape} {time.time() - t0:.0f}s", flush=True)


def cmd_embed(a):
    import multiprocessing as mp
    run = Path(a.run)
    (run / "emb").mkdir(exist_ok=True)
    cands = json.load(open(run / "config.json"))["candidates"]
    todo = [c["name"] for c in sorted(cands, key=lambda c: -c["budget"])
            if not (run / "emb" / f"{c['name']}.npy").exists()]
    gpus = a.gpus.split(",")
    share = [todo[i::len(gpus)] for i in range(len(gpus))]
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_embed_worker, args=(g, str(run), s, a.max_tokens)) for g, s in zip(gpus, share) if s]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    bad = [p.exitcode for p in ps if p.exitcode]
    print(json.dumps({"embedded": len(todo), "failed_workers": bad}))
    return 1 if bad else 0


def cmd_f2(a):
    run = Path(a.run)
    cfg = json.load(open(run / "config.json"))
    U = json.load(open(run / "units.json"))
    seeds = cfg["seeds"]
    log = Log(run / "log.txt")
    S_u, N_u = U["static"], U["network"]
    tasks = build_tasks(S_u, N_u, seeds)
    E = {}
    for c in cfg["candidates"]:
        meta = json.load(open(run / "emb" / f"{c['name']}.json"))
        units = S_u if c["view"] == "static" else N_u
        pos = {u: i for i, u in enumerate(meta["units"])}
        X = np.load(run / "emb" / f"{c['name']}.npy")
        E[c["name"]] = X[[pos[u["unit"]] for u in units]]
    sets = {}
    for c in cfg["candidates"]:
        sets[c["name"]] = {"name": c["name"], "view": c["view"], "flags": c["flags"], "subset": "", "kind": "f2",
                           "cand": c["cand"], "budget": c["budget"]}
    # retrieval partner: the same candidate's other view, same budget if present, else 512
    names = set(sets)

    def partner(s, _sets):
        other = "N" if s["view"] == "static" else "S"
        for b in (s["budget"], 512):
            n = f"{s['cand']}.{other}.{b}"
            if n in names:
                return n
        return next(n for n in names if n.startswith(f"{s['cand']}.{other}."))
    globals()["ret_partner"] = partner
    _G.update(S_u=S_u, N_u=N_u, sets=sets, tasks=tasks, seeds=seeds, dense=True, mat={},
              X=lambda s: E[s["name"]])
    jobs = plan_jobs(sets, tasks, a.probes.split(","))
    log(f"f2: {len(sets)} embedding sets, {len(jobs)} jobs")
    t0 = time.time()
    res = run_jobs(run, log, sets, tasks, jobs, a.jobs)
    M = summarize(res, tasks, seeds)
    json.dump(M, open(run / "metrics.json", "w"), indent=1)
    json.dump({"runtime_s": round(time.time() - t0)}, open(run / "done.json", "w"))
    log(f"done f2 {run}")


def cmd_final(a):
    """Rank the F2 candidates (mean of the primary metrics, best probe per task) -> top 3 (>= 1 masked)."""
    f1, f2 = Path(a.f1), Path(a.f2)
    dec = json.load(open(f1 / "decision.json"))
    cfg2 = json.load(open(f2 / "config.json"))
    M2 = json.load(open(f2 / "metrics.json"))
    M1 = json.load(open(f1 / "metrics.json"))
    top = {c["name"]: c for c in cfg2["top"]}
    rows = []
    for name, c in top.items():
        ev = {}
        for view, tasks in (("S", ["famP", "famM", "detM", "detH", "loaoD", "loaoP", "loaoM", "ret"]), ("N", ["famN"])):
            sets_ = [n for n in M2 if n.startswith(f"{name}.{view}.")]
            for t in tasks:
                best = None
                for n in sets_:
                    for k, v in M2[n].items():
                        if k.split("/")[0] == t and np.isfinite(v["mean"]) and (best is None or v["mean"] > best[0]):
                            best = (v["mean"], v["sd"], n, k.split("/")[1])
                if best:
                    ev[t] = {"mean": best[0], "sd": best[1], "set": best[2], "probe": best[3]}
        score = float(np.mean([v["mean"] for v in ev.values()])) if ev else float("nan")
        masked = bool(c["static"]["flags"] or c["network"]["flags"])
        rows.append({"name": name, "score": score, "masked": masked, "f2": ev, **c})
    rows.sort(key=lambda r: -r["score"])
    # the best set, the best tool-masked set and the best c2-masked set (coordinator rule), then by score
    is_tool = lambda r: "tool" in r["static"]["flags"]  # noqa: E731
    is_c2 = lambda r: "c2" in r["static"]["flags"] and "c2" in r["network"]["flags"]  # noqa: E731
    pick = [rows[0]]
    for cond in (is_tool, is_c2):
        if not any(cond(r) for r in pick):
            m = next((r for r in rows if cond(r) and r not in pick), None)
            if m:
                pick.append(m)
    pick += [r for r in rows if r not in pick][: 3 - len(pick)]
    out = {"f1": str(f1), "f2": str(f2), "git": git_hash(), "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "rule": "rank by the mean F2 primary metric (famP, famM, detM, detH, ret MRR, famN; best probe and "
                   "budget per task); top 3 = the best set + the best tool-masked + the best c2-masked set", "ranking": [(r["name"], r["score"]) for r in rows],
           "f1_anchor": {k: M1.get(k) for k in ("S.full", "N.full")},
           "decision": {k: {kk: v[kk] for kk in ("rule", "useful_tasks", "leak_score", "leak_source")}
                        for k, v in dec["decision"].items()},
           "sets": pick}
    json.dump(out, open(a.out or STUDY / "top_sets.json", "w"), indent=1)
    json.dump(out, open(f2 / "top_sets.json", "w"), indent=1)
    for r in rows:
        print(f"{r['name']:16s} {r['score']:.3f} masked={r['masked']} " +
              " ".join(f"{t}={v['mean']:.3f}" for t, v in r["f2"].items()))


def cmd_spec(a):
    """Spec v1: the best leak-free candidate of `final` (base masks on both views; rank by the F2 score) with
    its atoms, masks, text format and token budget -> study/spec_v1.json (+ a copy in the F2 run dir)."""
    f2 = Path(a.f2)
    fin = json.load(open(f2 / "top_sets.json"))
    cfg2 = json.load(open(f2 / "config.json"))
    M2 = json.load(open(f2 / "metrics.json"))
    rows = {r["name"]: r for r in fin["sets"]}
    allc = {c["name"]: c for c in cfg2["top"]}
    score = dict(fin["ranking"])

    def leak_free(c):
        return set(BASE_FLAGS["static"]) <= set(c["static"]["flags"]) and \
            set(BASE_FLAGS["network"]) <= set(c["network"]["flags"])
    def no_ghidra(c):  # Ghidra atoms (S8, SB4) cost ~30 s per sample: only with --allow-ghidra
        return a.allow_ghidra or not any(AT.GROUP.get(x) in AT.GH_GROUPS for x in c["static"]["atoms"])
    ok = sorted((n for n in allc if leak_free(allc[n]) and no_ghidra(allc[n])), key=lambda n: -score.get(n, -1))
    gh_best = max((n for n in allc if leak_free(allc[n]) and not no_ghidra(allc[n]) or
                   any(AT.GROUP.get(x) in AT.GH_GROUPS for x in allc[n]["static"]["atoms"])),
                  key=lambda n: score.get(n, -1), default=None)
    best = ok[0]
    c = allc[best]

    def budget(view):
        cand = [n for n in M2 if n.startswith(f"{best}.{view}.")]
        tasks = ["famP", "famM", "detM", "detH", "ret"] if view == "S" else ["famN", "ret"]
        val = {n: np.nanmean([max((v["mean"] for k, v in M2[n].items() if k.split("/")[0] == t), default=np.nan)
                              for t in tasks]) for n in cand}
        n = max(val, key=lambda k: val[k])
        return int(n.rsplit(".", 1)[1]), {k: float(v) for k, v in val.items()}
    bs, bsv = budget("S")
    bn, bnv = budget("N")
    upper = max((n for n in allc if not allc[n]["static"]["flags"]), key=lambda n: score.get(n, -1), default=None)
    spec = {"version": "spec_v1", "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git_hash(),
            "source": {"f1": fin["f1"], "f2": str(f2), "decision": str(Path(fin["f1"]) / "decision.json")},
            "candidate": best, "why": c.get("why"), "f2_score": score.get(best), "f2_metrics": rows.get(best, {}).get("f2"),
            "static": {"atoms": c["static"]["atoms"], "masks": c["static"]["flags"]},
            "network": {"atoms": c["network"]["atoms"], "masks": c["network"]["flags"], "noise_filter": True},
            "text": {"format": "json {group title: {key: value(s)}}, compact separators (atoms.render)",
                     "budget_rule": "fair-share token budget per group (serialize.fair_shares)",
                     "budget_static": bs, "budget_network": bn, "budget_scores": {"static": bsv, "network": bnv},
                     "prefix": "jina view prefixes (model.PREFIXES['jina'])", "tokenizer": "jina-code-embeddings-0.5b"},
            "cv_groups": "data/study/groups_tlsh30_dsmall.csv (nd_group + TLSH <= 30 single linkage, iotfw, msrc)",
            "leaky_upper_bound": {"candidate": upper, "f2_score": score.get(upper)} if upper else None,
            "ghidra_option": {"candidate": gh_best, "f2_score": score.get(gh_best),
                              "static_atoms": allc[gh_best]["static"]["atoms"]} if gh_best else None,
            "ranking": fin["ranking"]}
    for dst in (STUDY / "spec_v1.json", f2 / "spec_v1.json"):
        json.dump(spec, open(dst, "w"), indent=1)
    print(json.dumps({k: spec[k] for k in ("candidate", "f2_score", "static", "network")}, indent=1))
    print("text budgets", bs, bn)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("f1")
    p.add_argument("--name", default="f1")
    p.add_argument("--seeds", type=int, default=SEEDS)
    p.add_argument("--jobs", type=int, default=90)
    p.add_argument("--sets", default="all", choices=["all", "smoke", "main", "s8"],
                   help="main = all sets without S8; s8 = the S8 sets on the Ghidra subset")
    p.add_argument("--probes", default="lr,lgbm")
    p.add_argument("--resume", default="", help="run dir of an unfinished F1 run: skip its finished jobs")
    p.add_argument("--tasks", default="", help="comma list: run only these tasks (e.g. famM,loaoM)")
    p = sub.add_parser("decide")
    p.add_argument("--f1", required=True)
    p.add_argument("--override", default="", help="F1 run (f1 --tasks) whose tasks replace those of --f1")
    p.add_argument("--jobs", type=int, default=90)
    p.add_argument("--nboot", type=int, default=1000)
    p.add_argument("--write-top", action="store_true", help="write study/top_sets.json")
    p = sub.add_parser("texts")
    p.add_argument("--f1")
    p.add_argument("--top", help="top_sets.json (default: <f1>/decision.json)")
    p.add_argument("--name", default="f2")
    p.add_argument("--jobs", type=int, default=90)
    p.add_argument("--seeds", type=int, default=SEEDS)
    p = sub.add_parser("embed")
    p.add_argument("--run", required=True)
    p.add_argument("--gpus", default=os.environ.get("FEAS_GPUS", "0"))
    p.add_argument("--max-tokens", type=int, default=32768)
    p = sub.add_parser("f2")
    p.add_argument("--run", required=True)
    p.add_argument("--jobs", type=int, default=90)
    p.add_argument("--probes", default="lr,lgbm")
    p = sub.add_parser("final")
    p.add_argument("--f1", required=True)
    p.add_argument("--f2", required=True)
    p.add_argument("--out", default=None, help="default: WORK/data/study/top_sets.json")
    p = sub.add_parser("spec")
    p.add_argument("--f2", required=True)
    p.add_argument("--allow-ghidra", action="store_true", help="allow candidates with Ghidra atoms (S8, SB4)")
    a = ap.parse_args()
    return {"final": cmd_final, "spec": cmd_spec, "f1": cmd_f1, "decide": cmd_decide, "texts": cmd_texts, "embed": cmd_embed, "f2": cmd_f2}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
