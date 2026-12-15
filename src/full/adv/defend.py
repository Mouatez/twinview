"""E32 defences against the adaptive static attacker (E31). Static analysis only: the input is the atom cache.

D1  monotone item detector. The static atoms of a unit are split into their masked items (the items that the
    static text is made of, before the render cut). Each item is embedded alone (one-item text, static prefix) with
    the run encoder. Item head: standardized LR on item embeddings; item labels from the fit units (v2, default:
    the class-balanced malware rate of the item as a soft label; v1: 1 = only in malware fit units, 0 = in iotfw fit
    units; v0 (first try, kept as a trace in def-d1/): the unit label of every item, top-m mean, FPR 0.23).
    Unit score = MonoAgg: logistic with weights >= 0 on monotone features of the item probabilities (top-m means
    padded with 0, log(1 + count of items with p >= tau)), so adding an item can never lower the score. Every item
    is scored, not only the rendered ones, so padding cannot push items out. Threshold on cal (max F1).
D-ss v D1 (dssd1): the same OR with the base D-ss: the normal detector plus a monotone floor.
D1g per-group variant (comparison, not monotone): one embedding per atom group (the group rendered alone), one LR
    head over group embeddings, unit score = max over the groups.
D2  robust rendering (atoms.render_d2): a fixed token cap per group (mean clean fair share on the train units, so
    a group cannot lose budget to another group) and rarity order in a group (document frequency in the iotfw
    train units, rare first). Inference only: the static texts of all units are rendered again and embedded with
    the unchanged encoder; the D-ss LR and the kNN galleries are refit on the new fit embeddings (a run-layout dir,
    as drift/reembed.py).
D1+D2  detected when p_D1 >= t_D1 or p_D2 >= t_D2 (OR, c = 1): t_D1 at 1 % FPR on the cal iotfw units (a cheap
    monotone floor), t_D2 the D2 cal max-F1 threshold. (A first version chose c by max F1 on cal; c came out at
    1.6-2.3, so D1 could never fire alone and the floor was gone.)

Steps (W = $WORK; GPU steps: source scripts/env.sh, export WORK=$W):
  prep    (CPU)  python -I src/full/adv/defend.py prep --run <any S-rand run> --out $W/data/full/e32
                 -> items.jsonl.gz (unique items: key, group, text, tokens), unit_items.npz (units -> item ids),
                    df_iotfw.json, caps.json, config.json
  embed   (GPU)  defend.py embed <run> --e32 $W/data/full/e32            -> <run>/def-items/item_emb.npy
  d1      (CPU)  defend.py d1 <run> --e32 ...                             -> <run>/def-d1/ (head, item_prob, cal, metrics)
  d1g     (GPU)  defend.py d1g <run> --e32 ...                            -> <run>/def-d1g/
  d2embed (GPU)  defend.py d2embed <run> --e32 ...                        -> runs/<ts>-xv-e32-d2-<run name>/
  eval    (CPU)  defend.py eval <run or d2 run>                           -> <dir>/def-eval[-N]/metrics.json (D-ss, F-ss)
  combo   (CPU)  defend.py combo <run> --d2run <d2 run>                   -> <run>/def-d1d2/
                 defend.py combo <run>                                    -> <run>/def-dssd1/ (D-ss v D1)
  mono    (GPU)  defend.py mono <run> --e32 ... --prep <run>/adv-prep     -> <run>/def-mono/ (monotonicity test)
Clean metrics (one definition for every row): test = the static test units (paired, iotmal, msrc malware vs iotfw
benign); F1, recall and FPR (on iotfw test) at the cal threshold, AUROC, TPR at the 1 % FPR threshold of the iotfw
test scores; F-ss = fam3 cosine 10-NN macro-F1 of the paired test units (robust.score.Models).
Every output goes to a new dir (a dir that exists is never written again).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feas"))
from full import paths as P  # noqa: E402
from full import xv_views as XV  # noqa: E402

SPEC = str(P.REPO / "docs/full/spec_v1.json")
M_LIST = (1, 2, 3, 5, 10, 20)
CORP = ("paired", "iotmal", "msrc", "iotfw")


def git_commit() -> str | None:
    f = P.REPO / "GIT_COMMIT"
    if f.exists():
        return f.read_text().strip()
    import subprocess
    try:
        return subprocess.check_output(["git", "-C", str(P.REPO), "rev-parse", "HEAD"]).decode().strip()
    except Exception:  # noqa: BLE001
        return None


def new_dir(base: Path) -> Path:
    d, i = base, 1
    while d.exists():
        i += 1
        d = base.parent / f"{base.name}-{i}"
    d.mkdir(parents=True)
    return d


def latest(base: Path, name: str, need: str) -> Path | None:
    """Newest dir <name> or <name>-N with the file `need` (def-d1 never matches def-d1g / def-d1d2)."""
    import re
    ds = sorted([d for d in base.glob(f"{name}*") if (d / need).exists()
                 and re.fullmatch(re.escape(name) + r"(-\d+)?", d.name)], key=lambda d: (len(d.name), d.name))
    return ds[-1] if ds else None


def init_views(spec=SPEC):
    sp = XV.load_spec(spec) if isinstance(spec, str) else spec
    XV._init(sp, str(P.WORK / "hf/jina_tokenizer.json"))
    return sp


def unit_items(atoms: dict) -> list[tuple[str, str, str]]:
    """Masked static items (group, key, value) of one atom dict, in spec order (duplicates kept once)."""
    AT = XV._W["AT"]
    out = []
    for a, its in XV.masked_items({k: [list(x) for x in v] for k, v in atoms.items()}, "static").items():
        g = AT.GROUP.get(a, a[:2])
        out += [(g, k, v) for _, k, v in its]
    return list(dict.fromkeys(out))


def item_text(g: str, k: str, v) -> str:
    AT = XV._W["AT"]
    return AT.render({g: [(k, v)]}, XV._W["spec"]["static"]["budget"], XV._W["count"])[0]


def parts(units):
    fit = [u for u in units if u["part"] == "train" and u["corpus"] in CORP]
    cal = [u for u in units if u["part"] == "val" and u.get("half", "cal") in ("cal", "") and u["corpus"] in CORP]
    test = [u for u in units if u["part"] == "test" and u["corpus"] in CORP]
    return fit, cal, test


def static_units(run: Path) -> list[dict]:
    return [u for u in (json.loads(x) for x in open(run / "units.jsonl")) if u["view"] == "static"]


# ---------------------------------------------------------------- clean metrics (one definition for all rows)
def clean_metrics(y, s, thr) -> dict:
    from sklearn.metrics import f1_score, roc_auc_score
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    neg, pos = s[y == 0], s[y == 1]
    pred = (s >= thr).astype(int)
    t1 = float(np.quantile(neg, 0.99)) if len(neg) else None
    return {"n_pos": int(len(pos)), "n_neg": int(len(neg)), "threshold": float(thr),
            "F1": round(float(f1_score(y, pred)), 6), "AUROC": round(float(roc_auc_score(y, s)), 6),
            "recall": round(float(np.mean(pos >= thr)), 6), "FPR_iotfw": round(float(np.mean(neg >= thr)), 6),
            "TPR@1%FPR": round(float(np.mean(pos > t1)), 6) if t1 is not None else None}


def best_thr(y, s):
    from full.robust.score import best_threshold
    return float(best_threshold(list(y), np.asarray(s)))


def fss(run_like: Path) -> float | None:
    """F-ss (fam3 kNN macro-F1, paired test units) of a run-layout dir, as robust.score.Models."""
    from full.robust.score import FAM3, Models, Run, macro_f1
    R = Run(run_like)
    Mo = Models(R)
    tu, tX = R.static(lambda u: u["part"] == "test" and u["corpus"] == "paired" and u.get("family") in FAM3)
    return macro_f1([u["family"] for u in tu], Mo.fam(Mo.fam_s, tX)) if len(tu) else None


# ---------------------------------------------------------------- prep (CPU)
def cmd_prep(a):
    from full.study import atoms as AT
    init_views(a.spec)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; give a new --out")
    out.mkdir(parents=True)
    run = Path(a.run).resolve()
    U = static_units(run)
    by_unit = {u["unit"]: u for u in U}
    key_id, items, ulist, indptr, idx = {}, [], [], [0], []
    df = Counter()
    gneed = defaultdict(list)
    count = XV._W["count"]
    budget = XV._W["spec"]["static"]["budget"]
    ntok_v = {}
    n_train = 0
    t0 = time.time()
    with gzip.open(AT.CACHE / "static.jsonl.gz", "rt") as fh:
        for n, ln in enumerate(fh):
            d = json.loads(ln)
            u = by_unit.get(d["unit"])
            if u is None:
                continue
            its = unit_items(d["atoms"])
            ids = []
            for g, k, v in its:
                key = AT.item_key(g, k, v)
                i = key_id.get(key)
                if i is None:
                    i = key_id[key] = len(items)
                    items.append((key, g, k, v))
                ids.append(i)
            ulist.append(u["unit"])
            idx += ids
            indptr.append(len(idx))
            if u["corpus"] == "iotfw" and u["part"] == "train":
                df.update({items[i][0] for i in ids})
            if u["part"] == "train":  # clean fair-share need per group (for the D2 caps)
                n_train += 1
                need = Counter()
                lines = [json.dumps(v, ensure_ascii=False) for _, _, v in its]
                miss = [x for x in dict.fromkeys(lines) if x not in ntok_v]
                if miss:
                    ntok_v.update(zip(miss, count(miss)))
                for (g, _, _), x in zip(its, lines):
                    need[g] += ntok_v[x] + 1
                for g in need:
                    need[g] += 2
                gs = list(need)
                for g, sh in zip(gs, AT.SER.fair_shares([need[g] for g in gs], budget)):
                    gneed[g].append(sh)
            if n % 10000 == 0:
                print(f"prep {n} units {len(ulist)} items {len(items)} ({time.time() - t0:.0f}s)", flush=True)
    # one-item texts and their token counts
    with gzip.open(out / "items.jsonl.gz", "wt") as fh:
        for i, (key, g, k, v) in enumerate(items):
            fh.write(json.dumps({"id": i, "key": key, "g": g, "k": k, "v": v, "text": item_text(g, k, v)},
                                ensure_ascii=False) + "\n")
    np.savez(out / "unit_items.npz", indptr=np.array(indptr, dtype=np.int64), idx=np.array(idx, dtype=np.int32))
    json.dump(ulist, open(out / "units.json", "w"))
    json.dump(dict(df), open(out / "df_iotfw.json", "w"))
    mean_share = {g: float(np.sum(v)) / n_train for g, v in gneed.items()}  # absent group = share 0
    tot = sum(mean_share.values())
    caps = {g: int(round(budget * s / tot)) for g, s in mean_share.items()}
    json.dump({"budget": budget, "caps": caps, "mean_clean_share": mean_share}, open(out / "caps.json", "w"), indent=1)
    cfg = {"kind": "e32-prep", "run": str(run), "spec": a.spec, "git": git_commit(), "n_units": len(ulist),
           "n_items_unique": len(items), "n_item_instances": len(idx), "n_iotfw_train_keys": len(df), "caps": caps,
           "made": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    print(json.dumps(cfg, indent=1))


def load_e32(e32: Path):
    items = [json.loads(x) for x in gzip.open(e32 / "items.jsonl.gz", "rt")]
    z = np.load(e32 / "unit_items.npz")
    units = json.load(open(e32 / "units.json"))
    return items, z["indptr"], z["idx"], units


# ---------------------------------------------------------------- embedding (GPU)
def load_enc(run: Path):
    import torch
    import model as M
    from full.xembed import load_encoder
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, ra, cfg = load_encoder(run, dev)
    pre = M.PREFIXES[ra.get("prefix_set", "jina")]["static"]
    return M, model, tok, ra, dev, pre


def embed_texts(enc, texts, max_tokens=16384):
    M, model, tok, ra, dev, pre = enc
    seqs = [M.tokenize(tok, [pre + t], ra.get("max_len", 640))[0] for t in texts]
    return M.embed_ids(model, tok, seqs, dev, ra.get("pool", "mean"), max_tokens=max_tokens,
                       fp16=dev.type == "cuda"), [len(s) for s in seqs]


def cmd_embed(a):
    run = Path(a.run).resolve()
    e32 = Path(a.e32)
    items, _, _, _ = load_e32(e32)
    out = new_dir(run / "def-items")
    enc = load_enc(run)
    t0 = time.time()
    E, nt = embed_texts(enc, [it["text"] for it in items])
    np.save(out / "item_emb.npy", E.astype(np.float16))
    done = {"kind": "e32-item-emb", "run": str(run), "e32": str(e32), "n": len(items), "embed_s": round(time.time() - t0, 1),
            "tokens": int(sum(nt)), "git": git_commit()}
    json.dump(done, open(out / "config.json", "w"), indent=1)
    print(json.dumps(done))


# ---------------------------------------------------------------- D1 (CPU)
def topm(p: np.ndarray, m: int) -> float:
    if len(p) >= m:
        return float(np.sort(p)[-m:].sum() / m)
    return float(p.sum() / m)  # pad with 0: adding an item never lowers the score


TOP_M = (1, 3, 10)
TAUS = (0.5, 0.8, 0.9, 0.95, 0.99)


def feats(p: np.ndarray) -> np.ndarray:
    """Monotone unit features of the item probabilities: top-m means (padded with 0) and log(1 + count of items
    with p >= tau). Each feature can only rise when an item is added."""
    q = np.sort(p)[::-1]
    f = [q[:m].sum() / m for m in TOP_M] + [np.log1p(float((p >= t).sum())) for t in TAUS]
    return np.array(f, dtype=np.float64)


class MonoAgg:
    """Logistic aggregator with non-negative weights on monotone features: score = sigmoid(w . f / scale + b),
    w >= 0 (L-BFGS-B bounds). So the unit score is non-decreasing when items are added."""

    def fit(self, F, y, l2=1e-3):
        from scipy.optimize import minimize
        F, y = np.asarray(F, float), np.asarray(y, float)
        self.scale = F.std(0) + 1e-9
        X = F / self.scale
        n, d = X.shape

        def loss(theta):
            w, b = theta[:d], theta[d]
            z = X @ w + b
            lz = np.logaddexp(0, z)
            L = np.mean(lz - y * z) + l2 * (w @ w)
            g = (1 / (1 + np.exp(-z)) - y) / n
            return L, np.concatenate([X.T @ g + 2 * l2 * w, [g.sum()]])
        r = minimize(loss, np.zeros(d + 1), jac=True, method="L-BFGS-B",
                     bounds=[(0, None)] * d + [(None, None)])
        self.w, self.b = r.x[:d], float(r.x[d])
        return self

    def score(self, F):
        z = (np.atleast_2d(F) / self.scale) @ self.w + self.b
        return 1 / (1 + np.exp(-z))


class _AggUnpickler(pickle.Unpickler):
    """agg.pkl written by `defend.py d1` (run as __main__) names __main__.MonoAgg; map it to this module."""

    def find_class(self, module, name):
        if name == "MonoAgg":
            return MonoAgg
        return super().find_class(module, name)


def load_agg(d1: Path) -> MonoAgg:
    if (d1 / "agg_np.npz").exists():
        z = np.load(d1 / "agg_np.npz")
        m = MonoAgg()
        m.scale, m.w, m.b = z["scale"], z["w"], float(z["b"])
        return m
    with open(d1 / "agg.pkl", "rb") as fh:
        return _AggUnpickler(fh).load()


def cmd_d1(a):
    """D1 v1: item head on item labels from the fit units (1 = item seen in malware fit units and never in iotfw fit
    units; 0 = item seen in iotfw fit units), monotone aggregator on the unit features (MonoAgg)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    run = Path(a.run).resolve()
    e32 = Path(a.e32)
    items, indptr, idx, ulist = load_e32(e32)
    emb_dir = latest(run, "def-items", "item_emb.npy")
    E = np.load(emb_dir / "item_emb.npy").astype(np.float32)
    U = {u["unit"]: u for u in static_units(run)}
    pos_of = {u: i for i, u in enumerate(ulist)}
    fit, cal, test = parts([U[u] for u in ulist if u in U])
    n_mal, n_ben = np.zeros(len(items)), np.zeros(len(items))
    N = {0: 0, 1: 0}
    for u in fit:
        i = pos_of[u["unit"]]
        lab = int(u["label"])
        N[lab] += 1
        (n_mal if lab == 1 else n_ben)[idx[indptr[i]:indptr[i + 1]]] += 1
    in_mal, in_ben = set(np.flatnonzero(n_mal)), set(np.flatnonzero(n_ben))
    pos = np.array(sorted(in_mal - in_ben))
    neg = np.array(sorted(in_ben))
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    if a.item_labels == "exclusive":  # v1: 1 = only in malware fit units, 0 = seen in iotfw fit units
        pos_s = rng.choice(pos, size=min(len(pos), a.per_class), replace=False)
        neg_s = rng.choice(neg, size=min(len(neg), a.per_class), replace=False)
        Xi = np.concatenate([pos_s, neg_s])
        y, wt = [1] * len(pos_s) + [0] * len(neg_s), None
    else:  # v2 soft: class-balanced malware rate r of the item; weighted LR (r as positive, 1 - r as negative)
        seen = np.flatnonzero(n_mal + n_ben)
        seen = rng.choice(seen, size=min(len(seen), 2 * a.per_class), replace=False)
        fm, fb = n_mal[seen] / N[1], n_ben[seen] / N[0]
        r = fm / (fm + fb)
        Xi = np.concatenate([seen, seen])
        y = [1] * len(seen) + [0] * len(seen)
        wt = np.concatenate([r, 1 - r])
    head = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    head.fit(E[Xi], y, logisticregression__sample_weight=wt)
    j = list(head.classes_).index(1)
    prob = head.predict_proba(E)[:, j].astype(np.float32)
    F = np.stack([feats(prob[idx[indptr[i]:indptr[i + 1]]]) for i in range(len(ulist))])
    fi = [pos_of[u["unit"]] for u in fit]
    agg = MonoAgg().fit(F[fi], [int(u["label"]) for u in fit])
    S = agg.score(F)
    fit_s = time.time() - t0
    out = new_dir(run / "def-d1")
    pickle.dump(head, open(out / "head.pkl", "wb"))
    pickle.dump(agg, open(out / "agg.pkl", "wb"))
    np.savez(out / "agg_np.npz", scale=agg.scale, w=agg.w, b=agg.b)  # plain arrays (no pickle of a __main__ class)
    sc_, lr_ = head.named_steps["standardscaler"], head.named_steps["logisticregression"]
    sgn = 1.0 if j == 1 else -1.0  # the same head as plain arrays (no sklearn pickle across the CPU/GPU envs)
    np.savez(out / "head_np.npz", mu=sc_.mean_, sd=sc_.scale_, w=sgn * lr_.coef_[0], b=sgn * lr_.intercept_[0])
    np.save(out / "item_prob.npy", prob)
    cal_i = [pos_of[u["unit"]] for u in cal]
    test_i = [pos_of[u["unit"]] for u in test]
    y_cal = [int(u["label"]) for u in cal]
    thr = best_thr(y_cal, S[cal_i])
    np.savez(out / "unit_scores.npz", units=np.array(ulist), score=S, feats=F)
    met = clean_metrics([int(u["label"]) for u in test], S[test_i], thr)
    met["F-ss"] = None  # family path unchanged (the base unit embeddings): see def-eval of the run
    cal_d = {"version": "v2" if a.item_labels == "soft" else "v1", "item_labels": a.item_labels, "thr": thr, "cal_F1": round(float(f1_score(y_cal, (S[cal_i] >= thr).astype(int))), 6),
             "agg_w": agg.w.round(5).tolist(), "agg_b": agg.b, "features": [f"top{m}" for m in TOP_M] +
             [f"log1p_n_ge_{t}" for t in TAUS], "items_per_unit_mean": float(np.mean(np.diff(indptr))),
             "n_item_pos": int(len(pos)), "n_item_neg": int(len(neg))}
    json.dump(cal_d, open(out / "cal.json", "w"), indent=1)
    json.dump(met, open(out / "metrics.json", "w"), indent=1)
    json.dump({"kind": "e32-d1", "version": cal_d["version"], "item_labels": a.item_labels, "run": str(run), "e32": str(e32), "item_emb": str(emb_dir),
               "per_class": a.per_class, "n_fit_items": len(Xi), "seed": a.seed, "fit_s": round(fit_s, 1),
               "git": git_commit()}, open(out / "config.json", "w"), indent=1)
    print(json.dumps({"agg_w": cal_d["agg_w"], **met}))


# ---------------------------------------------------------------- D1g (GPU)
def cmd_d1g(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from full.study import atoms as AT
    init_views(a.spec)
    run = Path(a.run).resolve()
    U = {u["unit"]: u for u in static_units(run)}
    texts, owner = [], []
    with gzip.open(AT.CACHE / "static.jsonl.gz", "rt") as fh:
        for ln in fh:
            d = json.loads(ln)
            if d["unit"] not in U:
                continue
            it = XV.masked_items({k: [list(x) for x in v] for k, v in d["atoms"].items()}, "static")
            byg = defaultdict(dict)
            for at, its in it.items():
                byg[AT.GROUP.get(at, at[:2])][at] = its
            for g, sub in byg.items():
                texts.append(XV.render(sub, "static")[0])
                owner.append((d["unit"], g))
    enc = load_enc(run)
    t0 = time.time()
    E, _ = embed_texts(enc, texts)
    emb_s = time.time() - t0
    out = new_dir(run / "def-d1g")
    np.save(out / "group_emb.npy", E.astype(np.float16))
    json.dump(owner, open(out / "owner.json", "w"))
    rows_of = defaultdict(list)
    for i, (u, g) in enumerate(owner):
        rows_of[u].append(i)
    fit, cal, test = parts([U[u] for u in rows_of])
    fi = [i for u in fit for i in rows_of[u["unit"]]]
    fy = [int(U[owner[i][0]]["label"]) for i in fi]
    head = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(E[fi], fy)
    j = list(head.classes_).index(1)
    gp = head.predict_proba(E)[:, j]

    def score(us):
        return np.array([gp[rows_of[u["unit"]]].max() for u in us])
    y_cal = [int(u["label"]) for u in cal]
    thr = best_thr(y_cal, score(cal))
    met = clean_metrics([int(u["label"]) for u in test], score(test), thr)
    pickle.dump(head, open(out / "head.pkl", "wb"))
    json.dump(met, open(out / "metrics.json", "w"), indent=1)
    json.dump({"kind": "e32-d1g", "run": str(run), "n_texts": len(texts), "embed_s": round(emb_s, 1), "thr": thr,
               "git": git_commit()}, open(out / "config.json", "w"), indent=1)
    print(json.dumps(met))


# ---------------------------------------------------------------- D2 (GPU embed, run-layout dir)
def set_d2(e32: Path):
    caps = json.load(open(e32 / "caps.json"))["caps"]
    df = json.load(open(e32 / "df_iotfw.json"))
    XV._W["d2"] = {"caps": caps, "df": df}


def cmd_d2embed(a):
    import shutil
    from full.study import atoms as AT
    import model as M0
    init_views(a.spec)
    e32 = Path(a.e32)
    set_d2(e32)
    parent = Path(a.run).resolve()
    name = parent.name[16:] if parent.name[:4].isdigit() else parent.name
    run = Path(M0.new_run_dir(str(parent.parent), "xv-e32-d2-" + name.replace("xv-", "", 1)))
    for f in ("units.jsonl", "split.json"):
        shutil.copy(parent / f, run / f)
    for f in ("emb_net.npy", "ids_net.json", "ntok_net.json"):  # network texts do not change
        os.link(parent / f, run / f)
    U = {u["unit"]: u for u in static_units(parent)}
    ids, texts = [], []
    with gzip.open(AT.CACHE / "static.jsonl.gz", "rt") as fh:
        for ln in fh:
            d = json.loads(ln)
            if d["unit"] in U:
                it = XV.masked_items({k: [list(x) for x in v] for k, v in d["atoms"].items()}, "static")
                texts.append(XV.render(it, "static")[0])
                ids.append(d["unit"])
    pcfg = json.load(open(parent / "config.json"))
    enc = load_enc(parent)
    t0 = time.time()
    E, nt = embed_texts(enc, texts)
    np.save(run / "emb_static.npy", E)
    json.dump(ids, open(run / "ids_static.json", "w"))
    json.dump(nt, open(run / "ntok_static.json", "w"))
    with gzip.open(run / "texts_static.jsonl.gz", "wt") as fh:  # the D2 texts (trace)
        for u, t in zip(ids, texts):
            fh.write(json.dumps({"unit": u, "text": t}, ensure_ascii=False) + "\n")
    cfg = {"kind": "e32-d2", "args": dict(pcfg["args"], name="e32-d2-" + name), "git": git_commit(), "seed": pcfg.get("seed"),
           "parent_run": str(parent), "parent_git": pcfg.get("git"), "e32": str(e32), "render": "atoms.render_d2"}
    json.dump(cfg, open(run / "config.json", "w"), indent=1)
    json.dump({"kind": "e32-d2", "n_emb": {"static": len(ids)}, "embed_s": round(time.time() - t0, 1),
               "parent_run": str(parent)}, open(run / "done.json", "w"), indent=1)
    print(run)


# ---------------------------------------------------------------- clean eval of a run-layout dir (CPU)
def cmd_eval(a):
    from full.robust.score import Models, Run
    run = Path(a.run).resolve()
    R = Run(run)
    Mo = Models(R)
    tu, tX = R.static(lambda u: u["part"] == "test" and u["corpus"] in CORP)
    met = clean_metrics([int(u["label"]) for u in tu], Mo.det(tX), Mo.t)
    met["F-ss"] = fss(run)
    out = new_dir(run / "def-eval")
    json.dump(met, open(out / "metrics.json", "w"), indent=1)
    json.dump({"kind": "e32-eval", "run": str(run), "git": git_commit()}, open(out / "config.json", "w"), indent=1)
    print(json.dumps(met))


# ---------------------------------------------------------------- D1 + D2 (CPU)
def cmd_combo(a):
    from full.robust.score import Models, Run
    run = Path(a.run).resolve()
    d1 = latest(run, "def-d1", "unit_scores.npz")
    z = np.load(d1 / "unit_scores.npz")
    s1 = dict(zip(z["units"].tolist(), z["score"]))
    U0 = {u["unit"]: u for u in static_units(run)}
    cal_ben = [s1[u] for u in s1 if u in U0 and U0[u]["part"] == "val" and U0[u].get("half", "cal") in ("cal", "")
               and U0[u]["corpus"] == "iotfw"]
    t1 = float(np.quantile(cal_ben, 0.99))  # D1 floor at 1 % FPR on the cal iotfw units
    R2 = Run(Path(a.d2run).resolve() if a.d2run else run)  # no --d2run: D-ss v D1 (the base D-ss as the 2nd score)
    Mo2 = Models(R2)
    t2 = Mo2.t
    U = {u["unit"]: u for u in static_units(run)}
    fit, cal, test = parts([U[u] for u in s1 if u in U and u in R2.ES])

    def comb(us):
        p2 = Mo2.det(np.stack([R2.ES[u["unit"]] for u in us]))
        return np.maximum(np.array([s1[u["unit"]] for u in us]) / t1, p2 / t2)
    c = 1.0  # a real OR: each part fires at its own threshold (a max-F1 c removed the D1 floor)
    met = clean_metrics([int(u["label"]) for u in test], comb(test), c)
    name = "def-d1d2" if a.d2run else "def-dssd1"
    out = new_dir(run / name)
    json.dump({"t1": t1, "t2": float(t2), "c": c, "rule": "OR: D1 >= t1 (cal iotfw FPR 1 %) or D-ss/D2 >= t2 (cal max F1)",
               "d1": str(d1), "d2run": str(a.d2run)}, open(out / "cal.json", "w"), indent=1)
    json.dump(met, open(out / "metrics.json", "w"), indent=1)
    json.dump({"kind": "e32-" + name[4:], "run": str(run), "git": git_commit()}, open(out / "config.json", "w"), indent=1)
    print(json.dumps(met))


# ---------------------------------------------------------------- defended scorers for adv/attack.py
class D1Scorer:
    """D1 score of atoms: top-m mean of item probabilities (cache from def-d1; new items embedded with the run
    encoder and scored with the item head). Family (G2) and every other method: the wrapped base scorer `sc`."""

    def __init__(self, sc, run: Path, e32: Path):
        from full.study import atoms as AT
        self.sc, self.AT = sc, AT
        d1 = latest(run, "def-d1", "agg.pkl")
        cal = json.load(open(d1 / "cal.json"))
        self.thr_d1 = float(cal["thr"])
        self.agg = load_agg(d1)
        self.d1dir = d1
        h = np.load(d1 / "head_np.npz")
        self.h_mu, self.h_sd, self.h_w, self.h_b = h["mu"], h["sd"], h["w"], float(h["b"])
        prob = np.load(d1 / "item_prob.npy")
        self.cache = {}
        for x in gzip.open(e32 / "items.jsonl.gz", "rt"):
            it = json.loads(x)
            self.cache[it["key"]] = float(prob[it["id"]])
        self.enc = (sc.M, sc.model, sc.tok, sc.ra, sc.dev, sc.pre["static"])
        self.n_new = 0
        self._cand = {}
        self.thr = self.thr_d1

    def __getattr__(self, k):  # everything else from the base scorer (text, family, model, tok, ...)
        return getattr(self.sc, k)

    def head_prob(self, E) -> np.ndarray:
        z = ((np.asarray(E, dtype=np.float64) - self.h_mu) / self.h_sd) @ self.h_w + self.h_b
        return 1 / (1 + np.exp(-z))

    def probs(self, atoms) -> np.ndarray:
        its = unit_items(atoms)
        keys = [self.AT.item_key(g, k, v) for g, k, v in its]
        miss = [(key, it) for key, it in zip(keys, its) if key not in self.cache]
        if miss:
            E, _ = embed_texts(self.enc, [item_text(*it) for _, it in miss])
            p = self.head_prob(E)
            for (key, _), x in zip(miss, p):
                self.cache[key] = float(x)
            self.n_new += len(miss)
        return np.array([self.cache[k] for k in keys])

    def agg_score(self, p) -> float:
        return float(self.agg.score(feats(np.asarray(p)))[0])

    def d1(self, atoms) -> float:
        return self.agg_score(self.probs(atoms))

    @staticmethod
    def logit(p):
        p = min(max(p, 1e-7), 1 - 1e-7)
        return float(np.log(p / (1 - p)))

    def state(self, atoms, need_z=True):
        p = self.d1(atoms)
        st = {"logit": self.logit(p), "prob": p, "detected": p >= self.thr_d1}
        if need_z:
            st["z"] = self.sc.embed_text(self.sc.text(atoms, "static"), "static")
        return st

    def state_many(self, atoms_list):
        return [self.state(x, need_z=False) for x in atoms_list]

    def rank_exact(self, atoms, cand_items, used_mask, lens, topn, M=None):
        """Exact candidate order: the D1 score after adding each candidate (least increase per token first)."""
        base = self.probs(atoms)
        s0 = self.agg_score(base)
        free = [i for i in range(len(cand_items)) if not used_mask[i]]
        its = [self.cand_item(*cand_items[i]) for i in free]  # masked as in the text (None: masked out)
        miss = list(dict.fromkeys(self.AT.item_key(*it) for it in its if it and self.AT.item_key(*it) not in self.cache))
        if miss:
            todo = {self.AT.item_key(*it): it for it in its if it}
            E, _ = embed_texts(self.enc, [item_text(*todo[kk]) for kk in miss])
            for kk, x in zip(miss, self.head_prob(E)):
                self.cache[kk] = float(x)
            self.n_new += len(miss)
        inc = [((self.agg_score(np.append(base, self.cache[self.AT.item_key(*it)])) - s0) if it else 0.0) / lens[i]
               for it, i in zip(its, free)]
        return [free[k] for k in np.argsort(inc, kind="stable")[:topn]]

    def cand_item(self, atom, k, v):
        key = (atom, k, v)
        if key not in self._cand:
            its = unit_items({atom: [[atom.split(".")[0], k, v]]})
            self._cand[key] = its[0] if its else None
        return self._cand[key]


class D1gScorer:
    """D1g: max over the atom groups of the group-head probability of the group text (each group rendered alone).
    Group texts are cached; an added item changes one group, so a candidate needs one new embedding."""

    def __init__(self, sc, run: Path):
        from full.study import atoms as AT
        self.sc, self.AT = sc, AT
        d = latest(run, "def-d1g", "head.pkl")
        self.head = pickle.load(open(d / "head.pkl", "rb"))  # fit in the GPU env (d1g runs there)
        self.j = list(self.head.classes_).index(1)
        self.thr = float(json.load(open(d / "config.json"))["thr"])
        self.enc = (sc.M, sc.model, sc.tok, sc.ra, sc.dev, sc.pre["static"])
        self.cache = {}
        self.adaptive = False
        self._wt = None

    def __getattr__(self, k):
        return getattr(self.sc, k)

    def group_texts(self, atoms):
        it = XV.masked_items({k: [list(x) for x in v] for k, v in atoms.items()}, "static")
        byg = defaultdict(dict)
        for at, its in it.items():
            byg[self.AT.GROUP.get(at, at[:2])][at] = its
        return [XV.render(sub, "static")[0] for sub in byg.values()]

    def probs_many(self, atoms_list):
        tl = [self.group_texts(x) for x in atoms_list]
        miss = list(dict.fromkeys(t for ts in tl for t in ts if t not in self.cache))
        if miss:
            E, _ = embed_texts(self.enc, miss)
            for t, p in zip(miss, self.head.predict_proba(E)[:, self.j]):
                self.cache[t] = float(p)
        return [max(self.cache[t] for t in ts) if ts else 0.0 for ts in tl]

    def state(self, atoms, need_z=True):
        p = self.probs_many([atoms])[0]
        st = {"logit": D1Scorer.logit(p), "prob": p, "detected": p >= self.thr}
        if need_z:
            st["z"] = self.sc.embed_text(self.sc.text(atoms, "static"), "static")
        return st

    def state_many(self, atoms_list):
        return [{"logit": D1Scorer.logit(p), "prob": p, "detected": p >= self.thr} for p in self.probs_many(atoms_list)]

    EDIT = {"S3.path": "S3", "S4.functions": "S4", "SB1.bag": "SB1"}

    def rank_exact(self, atoms, cand_items, used_mask, lens, topn, M=None):
        """D1g-specific candidate filter (only with --d1g-filter): target the editable group with the highest
        probability; rank its free candidates by the input-embedding gradient of the D1g head on that group text."""
        import torch
        if not self.adaptive or M is None:
            return None
        it = XV.masked_items({k: [list(x) for x in v] for k, v in atoms.items()}, "static")
        byg = defaultdict(dict)
        for at, its in it.items():
            byg[self.AT.GROUP.get(at, at[:2])][at] = its
        texts = {g: XV.render(sub, "static")[0] for g, sub in byg.items()}
        self.probs_many([atoms])  # fills the cache of every group text
        edit = [g for g in ("S3", "S4", "SB1") if g in texts]
        free = [i for i in range(len(cand_items)) if not used_mask[i]]
        if not edit:
            return free[:topn]
        g = max(edit, key=lambda x: self.cache[texts[x]])
        if self._wt is None:
            sc_, lr_ = self.head.named_steps["standardscaler"], self.head.named_steps["logisticregression"]
            sgn = 1.0 if self.j == 1 else -1.0
            w = sgn * lr_.coef_[0] / sc_.scale_
            b = sgn * float(lr_.intercept_[0] - (lr_.coef_[0] * sc_.mean_ / sc_.scale_).sum())
            self._wt = (torch.tensor(w, dtype=torch.float32, device=self.sc.dev),
                        torch.tensor(b, dtype=torch.float32, device=self.sc.dev))
        w0, b0 = self.sc.w, self.sc.b
        self.sc.w, self.sc.b = self._wt
        try:
            _, grad, _, npre = self.sc.score_grad(texts[g], "static")
        finally:
            self.sc.w, self.sc.b = w0, b0
        gm = torch.tensor(grad[npre:].mean(0) if len(grad) > npre else grad.mean(0), device=self.sc.dev)
        cand = [i for i in free if self.EDIT.get(cand_items[i][0]) == g]
        if not cand:
            return free[:topn]
        sc_v = (M[cand] @ gm).detach().cpu().numpy()  # approx. logit change of the group (most negative first)
        return [cand[k] for k in np.argsort(sc_v, kind="stable")[:topn]]


class ComboScorer:
    """D1+D2: detected when max(p1/t1, p2/t2) >= c (cal). `sc` is the D2 scorer (D2 text, D2 head, same encoder);
    the gradient filter of the attack uses the D2 head; the exact re-score uses the combined score."""

    def __init__(self, sc_d2, d1: D1Scorer, run: Path, name="def-d1d2"):
        self.sc, self.d1s = sc_d2, d1
        cal = json.load(open(latest(run, name, "cal.json") / "cal.json"))
        self.t1, self.t2, self.c = cal["t1"], cal["t2"], cal["c"]
        self.thr = self.c

    def __getattr__(self, k):
        return getattr(self.sc, k)

    def _st(self, atoms, need_z):
        p1 = self.d1s.d1(atoms)
        z = self.sc.embed_text(self.sc.text(atoms, "static"), "static")
        p2 = float(self.sc.dss_prob(z)[0])
        v = max(p1 / self.t1, p2 / self.t2)
        st = {"logit": float(np.log(max(v, 1e-9))), "prob": v, "detected": v >= self.c, "p1": p1, "p2": p2}
        if need_z:
            st["z"] = z
        return st

    def state(self, atoms, need_z=True):
        return self._st(atoms, need_z)

    def state_many(self, atoms_list):
        return [self._st(x, False) for x in atoms_list]


def make_scorer(run, spec, defence: str, e32=None):
    """The scorer that adv/attack.py attacks: none (base D-ss), d1, d2, d1d2, dssd1 (D-ss v D1)."""
    from full.adv.score1 import Scorer
    run = Path(run).resolve()
    e32 = Path(e32 or P.WORK / "data/full/e32")
    if defence == "none":
        return Scorer(run, spec)
    if defence == "d1":
        return D1Scorer(Scorer(run, spec), run, e32)
    if defence in ("d1g", "d1gx"):  # d1gx: the same D1g with the D1g-specific candidate filter
        s1 = D1gScorer(Scorer(run, spec), run)
        s1.adaptive = defence == "d1gx"
        return s1
    if defence == "dssd1":  # D-ss v D1: the base D-ss text and head as the 2nd score
        sc = Scorer(run, spec)
        return ComboScorer(sc, D1Scorer(sc, run, e32), run, name="def-dssd1")
    d2run = d2run_of(run)
    sc2 = Scorer(run, spec, head_run=d2run)
    set_d2(e32)
    if defence == "d2":
        return sc2
    if defence == "d1d2":
        return ComboScorer(sc2, D1Scorer(sc2, run, e32), run)
    raise SystemExit(f"unknown defence {defence}")


def d2run_of(run: Path) -> Path:
    name = run.name[16:].replace("xv-", "", 1)
    ds = sorted(run.parent.glob(f"*-xv-e32-d2-{name}"))
    if not ds:
        raise SystemExit(f"no D2 run for {run.name}")
    return ds[-1]


# ---------------------------------------------------------------- monotonicity test (GPU for new items)
def cmd_mono(a):
    from full.adv.score1 import Scorer
    run = Path(a.run).resolve()
    sc = D1Scorer(Scorer(run, a.spec), run, Path(a.e32))
    prep = Path(a.prep)
    cand = json.load(open(prep / "cand_static.json"))
    pool = [(atom, x[0], x[1]) for atom in ("S3.path", "S4.functions", "SB1.bag") for x in cand.get(atom, [])]
    tat = [json.loads(x) for x in gzip.open(prep / "target_atoms.jsonl.gz", "rt")]
    U = {u["unit"]: u for u in static_units(run)}
    test_b = [u["unit"] for u in U.values() if u["part"] == "test" and u["corpus"] == "iotfw"]
    rng = np.random.default_rng(a.seed)
    rows, viol, n_steps = [], 0, 0
    # malware targets (adv-prep) + benign test units from the atom cache
    from full.study import atoms as AT
    want = set(rng.choice(test_b, size=min(a.n // 2, len(test_b)), replace=False).tolist())
    ben = []
    with gzip.open(AT.CACHE / "static.jsonl.gz", "rt") as fh:
        for ln in fh:
            d = json.loads(ln)
            if d["unit"] in want:
                ben.append(d)
    for d in tat[: a.n - len(ben)] + ben:
        atoms = {k: [list(x) for x in v] for k, v in d["atoms"].items()}
        s_prev = sc.d1(atoms)
        trail = [s_prev]
        for _ in range(a.steps):
            atom, k, v = pool[rng.integers(len(pool))]
            atoms.setdefault(atom, []).append([atom.split(".")[0], k, v])
            s = sc.d1(atoms)
            n_steps += 1
            if s < s_prev - 1e-12:
                viol += 1
            s_prev = s
            trail.append(s)
        rows.append({"unit": d["unit"], "scores": [round(x, 7) for x in trail]})
    out = new_dir(run / "def-mono")
    res = {"kind": "e32-mono", "run": str(run), "n_units": len(rows), "steps": a.steps, "n_checks": n_steps,
           "violations": viol, "new_items_embedded": sc.n_new, "git": git_commit()}
    json.dump(res, open(out / "metrics.json", "w"), indent=1)
    with gzip.open(out / "trails.jsonl.gz", "wt") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps(res))
    if viol:
        raise SystemExit(f"monotonicity violated {viol} times")


def cmd_a3remove(a):
    """Which removal edits of A3 evade a defence: per detected target, the defended decision after the header edits
    only (S1 osabi/flags), after the strip only (S4 functions/objects/needed emptied), and after both."""
    run = Path(a.run).resolve()
    sc = make_scorer(run, a.spec, a.defence, a.e32)
    tat = [json.loads(x) for x in gzip.open(Path(a.prep) / "target_atoms.jsonl.gz", "rt")][: a.n]

    def header(at):
        at = dict(at)
        for k, benign in (("osabi", "SYSV"), ("flags", "0x0")):
            if f"S1.{k}" in at:
                at[f"S1.{k}"] = [["S1", k, benign]]
        return at

    def strip(at):
        at = dict(at)
        for k in ("S4.functions", "S4.objects", "S4.needed"):
            if at.get(k):
                at[k] = []
        return at
    cnt = Counter()
    rows = []
    for d in tat:
        at = {k: [list(x) for x in v] for k, v in d["atoms"].items()}
        s0 = sc.state(at, need_z=False)
        if not s0["detected"]:
            continue
        cnt["detected"] += 1
        r = {"unit": d["unit"], "p0": s0["prob"]}
        for name, f in (("header", header), ("strip", strip), ("both", lambda x: strip(header(x)))):
            st = sc.state(f(at), need_z=False)
            r[name] = st["prob"]
            if not st["detected"]:
                cnt[f"evade_{name}"] += 1
        rows.append(r)
    n = max(1, cnt["detected"])
    res = {"kind": "e32-a3remove", "defence": a.defence, "run": str(run), "n_detected": cnt["detected"],
           **{f"rate_evade_{k}": round(cnt[f"evade_{k}"] / n, 4) for k in ("header", "strip", "both")},
           "git": git_commit()}
    out = new_dir(run / f"def-a3remove-{a.defence}")
    json.dump(res, open(out / "metrics.json", "w"), indent=1)
    with gzip.open(out / "rows.jsonl.gz", "wt") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps(res))


def cmd_d1gbound(a):
    """Search-free upper bound of the add-only ASR against D1g: the attacker can change only the groups that it
    edits (add: S3, S4, SB1; A3 also S1 and the strip of S4). If a group that it cannot edit is at or above the
    threshold, the max stays above it whatever the search. Bound = share of detected targets whose non-editable
    groups are all below the threshold."""
    from full.adv.score1 import Scorer
    run = Path(a.run).resolve()
    sc = D1gScorer(Scorer(run, a.spec), run)
    tat = [json.loads(x) for x in gzip.open(Path(a.prep) / "target_atoms.jsonl.gz", "rt")][: a.n]
    cnt, rows = Counter(), []
    for d in tat:
        atoms = {k: [list(x) for x in v] for k, v in d["atoms"].items()}
        it = XV.masked_items(atoms, "static")
        byg = defaultdict(dict)
        for at, its in it.items():
            byg[sc.AT.GROUP.get(at, at[:2])][at] = its
        names = list(byg)
        texts = [XV.render(byg[g], "static")[0] for g in names]
        miss = [t for t in dict.fromkeys(texts) if t not in sc.cache]
        if miss:
            E, _ = embed_texts(sc.enc, miss)
            for t, p in zip(miss, sc.head.predict_proba(E)[:, sc.j]):
                sc.cache[t] = float(p)
        gp = {g: sc.cache[t] for g, t in zip(names, texts)}
        if max(gp.values()) < sc.thr:
            continue
        cnt["detected"] += 1
        fixed_add = [p for g, p in gp.items() if g not in ("S3", "S4", "SB1")]
        fixed_a3 = [p for g, p in gp.items() if g not in ("S1", "S3", "S4", "SB1")]
        if not fixed_add or max(fixed_add) < sc.thr:
            cnt["open_add"] += 1
        if not fixed_a3 or max(fixed_a3) < sc.thr:
            cnt["open_a3"] += 1
        top = max(gp, key=gp.get)
        cnt[f"argmax_{top}"] += 1
        rows.append({"unit": d["unit"], "group_prob": {g: round(p, 6) for g, p in gp.items()}})
    n = max(1, cnt["detected"])
    res = {"kind": "e32-d1gbound", "run": str(run), "thr": sc.thr, "n_detected": cnt["detected"],
           "bound_add_only": round(cnt["open_add"] / n, 4), "bound_a3": round(cnt["open_a3"] / n, 4),
           "argmax_group": {k[7:]: v for k, v in cnt.items() if k.startswith("argmax_")}, "git": git_commit()}
    out = new_dir(run / "def-d1gbound")
    json.dump(res, open(out / "metrics.json", "w"), indent=1)
    with gzip.open(out / "rows.jsonl.gz", "wt") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps(res))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--spec", default=SPEC)
    for name in ("embed", "d1", "d1g", "d2embed", "mono", "a3remove", "d1gbound"):
        q = sub.add_parser(name)
        q.add_argument("run")
        q.add_argument("--e32", default=str(P.WORK / "data/full/e32"))
        q.add_argument("--spec", default=SPEC)
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--per-class", type=int, default=150000)
        q.add_argument("--item-labels", default="soft", choices=["soft", "exclusive"],
                       help="D1 item labels: soft class-balanced malware rate (v2) or malware-only items (v1)")
        q.add_argument("--prep", default=None)
        q.add_argument("--n", type=int, default=200)
        q.add_argument("--steps", type=int, default=32)
        q.add_argument("--defence", default="d1", choices=["none", "d1", "d1g", "d2", "d1d2", "dssd1"])
    q = sub.add_parser("eval")
    q.add_argument("run")
    q = sub.add_parser("combo")
    q.add_argument("run")
    q.add_argument("--d2run", default=None, help="D1+D2; without it: D-ss v D1 (def-dssd1)")
    a = ap.parse_args()
    {"prep": cmd_prep, "embed": cmd_embed, "d1": cmd_d1, "d1g": cmd_d1g, "d2embed": cmd_d2embed, "eval": cmd_eval,
     "combo": cmd_combo, "mono": cmd_mono, "a3remove": cmd_a3remove,
     "d1gbound": cmd_d1gbound}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
