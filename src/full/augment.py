"""(s,s) and (p,p) augmentation for the tri-pair option F (plan §5c). Pure functions, seeded RNG, CPU only.

Every function takes a `random.Random` and does not change its inputs (copy on write). The same seed gives
the same output, so a data loader can derive the RNG from (seed, epoch, sample id).

(s,s) on a static feature JSON (src/feas/extract_static.py):
    group_dropout(groups, p, rng)              drop each group with probability p (keep >= 1)
    subsample_strings(sample, frac, rng)       keep each S3 string (plain and XOR-decoded) with probability frac
    truncation_offset(sample, frac, rng)       skip the first k items of the long lists (k <= frac * len), so that
                                               the serializer's truncation keeps another part
    field_order(groups, rng)                   shuffled group order
    static_view(sample, groups, rng, ...)      all four -> one text (src/feas/serialize.py)
    StaticPositives(manifest rows).partner()   natural positives: msrc same source variant, other ISA or
                                               optimization level; iotmal same TLSH cluster
(p,p) on the per-packet row store (src/full/rows.py):
    net_rows(rows, rng, t_first, t_last, cfg)  packet drop, time crop, flow subsample, noise re-add
    net_view(store, base_json, rng, cfg)       -> network feature JSON (extract_network.extract_rows)
    RunPositives(runs.csv).partner()           the other active run of the same binary (52 binaries)
Large runs: net_view reads at most cfg.max_kept kept packets (default 20 000, about 2 % of the runs are
larger). The view of such a run is a view of its first max_kept kept packets.
"""
from __future__ import annotations

import csv
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feas import extract_network as EN  # noqa: E402
from feas import serialize as SER  # noqa: E402
from full import rows as R  # noqa: E402

LONG_LISTS = {"S2": ("sections",), "S4": ("functions", "objects"), "S5": ("functions",)}


# ---------------------------------------------------------------- (s,s)
def group_dropout(groups: list[str], p: float, rng: random.Random) -> list[str]:
    keep = [g for g in groups if rng.random() >= p]
    return keep or [rng.choice(groups)]


def field_order(groups: list[str], rng: random.Random) -> list[str]:
    g = list(groups)
    rng.shuffle(g)
    return g


def subsample_strings(sample: dict, frac: float, rng: random.Random) -> dict:
    s3 = sample.get("S3")
    if not s3 or frac >= 1:
        return sample
    def sub(cats):
        return {k: [x for x in v if rng.random() < frac] for k, v in cats.items()}
    n3 = dict(s3)
    n3["cats"] = sub(s3.get("cats", {}))
    if s3.get("decoded"):
        n3["decoded"] = dict(s3["decoded"], cats=sub(s3["decoded"].get("cats", {})))
    return {**sample, "S3": n3}


def truncation_offset(sample: dict, frac: float, rng: random.Random) -> dict:
    if frac <= 0:
        return sample
    out = dict(sample)
    for g, keys in LONG_LISTS.items():
        x = sample.get(g)
        if not x:
            continue
        x = dict(x)
        for k in keys:
            v = x.get(k) or []
            if len(v) > 4:
                x[k] = v[rng.randint(0, int(frac * len(v))):]
        out[g] = x
    s3 = sample.get("S3")
    if s3 and len(s3.get("cats", {}).get("other", [])) > 4:
        oth = s3["cats"]["other"]
        out["S3"] = dict(s3, cats=dict(s3["cats"], other=oth[rng.randint(0, int(frac * len(oth))):]))
    return out


@dataclass
class StaticAug:
    p_group: float = 0.15          # group dropout probability
    str_frac: tuple = (0.5, 1.0)   # S3 keep fraction, uniform in this range
    offset: float = 0.3            # max truncation offset (fraction of a list)
    shuffle: float = 0.5           # probability to shuffle the group order


def static_view(sample: dict, groups: list[str], rng: random.Random, cfg: StaticAug = StaticAug(),
                fmt: str = "json", budget: int = 512, counter=None) -> str:
    s = subsample_strings(sample, rng.uniform(*cfg.str_frac), rng)
    s = truncation_offset(s, cfg.offset, rng)
    gs = group_dropout(groups, cfg.p_group, rng)
    order = field_order(gs, rng) if rng.random() < cfg.shuffle else gs
    return SER.serialize(s, gs, fmt, order, budget, counter)


class StaticPositives:
    """Natural (s,s) positives from manifest rows (dicts with corpus, id, isa, opt, variant, tlsh_cluster).
    `allowed`: ids that may be returned (for example the train split); None = all."""

    def __init__(self, manifest_rows, allowed: set | None = None):
        self.var, self.cl, self.info = defaultdict(list), defaultdict(list), {}
        for r in manifest_rows:
            if allowed is not None and r["id"] not in allowed:
                continue
            if r["corpus"] == "msrc" and r.get("variant"):
                self.var[r["variant"]].append(r["id"])
                self.info[("msrc", r["id"])] = (r["variant"], r.get("isa"), r.get("opt"))
            elif r["corpus"] == "iotmal" and r.get("tlsh_cluster"):
                self.cl[r["tlsh_cluster"]].append(r["id"])
                self.info[("iotmal", r["id"])] = (r["tlsh_cluster"],)
        self.msrc_isa_opt = {i: (inf[1], inf[2]) for (c, i), inf in self.info.items() if c == "msrc"}

    def partner(self, corpus: str, id_: str, rng: random.Random) -> str | None:
        inf = self.info.get((corpus, id_))
        if inf is None:
            return None
        if corpus == "msrc":
            own = self.msrc_isa_opt[id_]
            cand = [x for x in self.var[inf[0]] if x != id_ and self.msrc_isa_opt[x] != own]
        else:
            cand = self.cl[inf[0]]
            if len(cand) < 2:
                return None
            for _ in range(8):  # big clusters: sample instead of building the list without id_
                x = rng.choice(cand)
                if x != id_:
                    return x
            cand = [x for x in cand if x != id_]
        return rng.choice(cand) if cand else None


# ---------------------------------------------------------------- (p,p)
@dataclass
class NetAug:
    p_drop: tuple = (0.0, 0.3)     # packet drop probability range
    p_crop: float = 0.5            # probability to apply a time crop
    crop: tuple = (0.5, 1.0)       # kept window, as a fraction of the active span
    p_flow: float = 0.5            # probability to subsample flows
    flow_frac: tuple = (0.6, 1.0)
    noise: tuple = (0.0, 0.2)      # noise re-add ratio range
    max_kept: int = 20000          # read cap for large runs


def net_rows(rows, rng: random.Random, t_first, t_last, cfg: NetAug = NetAug()):
    it = R.noise_readd(rows, rng.uniform(*cfg.noise), rng)
    if t_first is not None and t_last is not None and t_last > t_first and rng.random() < cfg.p_crop:
        span = t_last - t_first
        w = span * rng.uniform(*cfg.crop)
        a = t_first + rng.uniform(0, span - w)
        it = R.time_crop(it, a, a + w)
    if rng.random() < cfg.p_flow:
        it = R.flow_subsample(it, rng.uniform(*cfg.flow_frac), rng)
    return R.drop(it, rng.uniform(*cfg.p_drop), rng)


def net_view(store: str, base_json: dict, rng: random.Random, cfg: NetAug = NetAug()) -> dict:
    """Augmented network feature JSON of one run. base_json = the default JSON (for the N6 time span)."""
    n6 = base_json.get("N6") or {}
    rows = R.read_store(store, cfg.max_kept)
    js = EN.extract_rows(net_rows(rows, rng, n6.get("t_first"), n6.get("t_last"), cfg))
    return {"hash": base_json.get("hash"), "run_id": base_json.get("run_id"), **js}


class RunPositives:
    """Two active runs of one binary (runs.csv rows: md5, run_id, active)."""

    def __init__(self, runs_rows, allowed_md5: set | None = None):
        by = defaultdict(list)
        for r in runs_rows:
            if str(r["active"]) == "1" and (allowed_md5 is None or r["md5"] in allowed_md5):
                by[r["md5"]].append(f"{r['md5']}_{r['run_id']}")
        self.by = {k: sorted(v) for k, v in by.items() if len(v) >= 2}

    def partner(self, stem: str, rng: random.Random) -> str | None:
        v = self.by.get(stem.split("_", 1)[0])
        if not v:
            return None
        return rng.choice([x for x in v if x != stem])

    @classmethod
    def from_csv(cls, path, allowed_md5=None):
        return cls(csv.DictReader(open(path)), allowed_md5)
