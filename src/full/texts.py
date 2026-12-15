"""P1 texts: feature JSON -> serialized JSONL per spec (src/feas/serialize.py), data/texts/<spec>.jsonl.

Spec grammar:  <V><group digits>-<fmt>-<budget>[-<flag>]...
  V = S (static, groups S1..S7) or N (network, groups N1..N6); fmt = json | kv | sent; budget = tokens.
  Examples: S123456-json-512, N234-json-512, N234-json-512-c2-ports, N234-json-512-v.n5, N123456-json-512-hdr
Flags (masks are item filters on the serializer; all masks are documented in MASKS below):
  c2     IPs and domains removed: N1 names -> <dom> (answers dropped), N2 IPs -> <ip>, nets -> <net>,
         N5 and S3 strings: IPv4 -> <ip>, domain names -> <dom>, URLs -> <url>
  ports  port numbers -> <port> in N2, N3, N5 (tcp/23 -> tcp/<port>)
  ts     timestamps removed: N6 first_packet_s, last_packet_s
  tool   toolchain and link type removed (static): S1 interp, linkage; S2 .comment/.interp/.note*/.gnu.version*/
         .dynamic/.dynsym/.dynstr/.got*/.plt*/.rel* sections and interp/dynamic segments; S3 strings with a
         compiler/libc marker (gcc, GCC:, uClibc, glibc, GLIBC_, musl, ld-linux, ld-uClibc, libc.so,
         crtstuff); S4 interp and needed, and libc-version symbols (GLIBC_*, __uClibc*, __libc_*)
  hdr    network header-only: keep N2, N3, N4, N6 of the spec groups (no DNS names, no payload)
  pay    network payload-only: keep N1, N5 of the spec groups
  v.<x>  network variant: read features/network_var/<x>/ (src/full/rows.py VARIANTS: n<N>, t<T>, drop<p>, ...)
Row sets (--rows):
  all    every row with a feature JSON (static: static_index.csv status ok/err; network: network_index ok)
  h1     static: paired (all splits) + S-rand train and val of iotmal, iotfw, msrc; network: all runs
  var    network rows that have the variant file (v.<x> specs only)
Row fields: id, corpus, view, sha256 (static) or md5 + run_id (network), text, n_tokens (final text),
n_need (tokens before truncation, sum over groups), trunc (some group was cut). Token counts use the real
jina tokenizer (WORK/hf/jina_tokenizer.json, exported from the pinned HF snapshot); without it,
1 token per 3.2 characters. <spec>.meta.json records which.

    python -I src/full/texts.py build --specs S123456-json-512,N234-json-512 --rows all --jobs 90
    python -I src/full/texts.py build --specs @h1 --rows h1 --jobs 90
    python -I src/full/texts.py list @h1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feas import serialize as SER  # noqa: E402
from feas.extract_static import RE_DOMAIN, RE_IP, RE_URL  # noqa: E402
from full import paths as P  # noqa: E402

FEAT = P.WORK / "data/features"
TEXTS = P.WORK / "data/texts"
TOKENIZER = P.WORK / "hf/jina_tokenizer.json"
SPEC_RE = re.compile(r"^([SN])(\d+)-(json|kv|sent)-(\d+)((?:-[a-z0-9.]+)*)$")
FLAGS = {"c2", "ports", "ts", "tool", "hdr", "pay"}

ANCHORS = ["S123456-json-512", "N234-json-512"]


def h1_specs() -> list[str]:
    s_all, n_all = "123456", "123456"
    out = []
    for v, full in (("S", s_all), ("N", n_all)):
        out.append(f"{v}{full}-json-512")
        out += [f"{v}{full.replace(d, '')}-json-512" for d in full]   # leave one out
        out += [f"{v}{d}-json-512" for d in full]                      # only one
    for a in ANCHORS:
        g = a.split("-")[0]
        out += [f"{g}-kv-512", f"{g}-sent-512", f"{g}-json-256", f"{g}-json-1024", f"{g}-json-512-c2"]
    out.append("N123456-json-512-c2")
    return list(dict.fromkeys(x for x in out if x not in ANCHORS))


def parse_spec(name: str) -> dict:
    m = SPEC_RE.match(name)
    if not m:
        raise SystemExit(f"bad spec {name!r}")
    v, digits, fmt, budget, rest = m.groups()
    flags = [f for f in rest.split("-") if f]
    var = None
    for f in flags:
        if f.startswith("v."):
            var = f[2:]
        elif f not in FLAGS:
            raise SystemExit(f"bad flag {f!r} in {name!r}")
    groups = [v + d for d in digits]
    if "hdr" in flags:
        groups = [g for g in groups if g in ("N2", "N3", "N4", "N6")]
    if "pay" in flags:
        groups = [g for g in groups if g in ("N1", "N5")]
    if var and v != "N":
        raise SystemExit(f"variant flag only for network specs: {name}")
    return {"name": name, "view": "static" if v == "S" else "network", "groups": groups, "fmt": fmt,
            "budget": int(budget), "flags": set(flags) - {f"v.{var}"}, "variant": var}


# ---------------------------------------------------------------- masks
RE_PORT = re.compile(r"\b(tcp|udp)/\d+")
RE_TOOL = re.compile(r"(?i)gcc|GCC:|uclibc|glibc|GLIBC_|musl|ld-linux|ld-uClibc|libc\.so|crtstuff|GNU C Library")
RE_TOOLSYM = re.compile(r"^(?:GLIBC_|__uClibc|__libc_)")
TOOL_SECTIONS = re.compile(r"^(?:\.comment|\.interp|\.note|\.gnu\.version|\.dynamic|\.dynsym|\.dynstr|\.got|\.plt|"
                           r"\.rel|\.gnu\.hash|\.hash)")


def mask_c2_str(v: str) -> str:
    v = RE_URL.sub("<url>", v)
    v = RE_IP.sub("<ip>", v)
    return RE_DOMAIN.sub("<dom>", v)


def make_filter(flags: set):
    if not flags - {"hdr", "pay"}:
        return None
    c2, ports, ts, tool = "c2" in flags, "ports" in flags, "ts" in flags, "tool" in flags

    def f(g, k, v):
        if c2:
            if g == "N1":
                if k == "answer":
                    return None
                if k == "query":
                    m = re.search(r" x\d+$", v)
                    return "<dom>" + (m.group() if m else "")
            elif g == "N2":
                if k == "dst":
                    v = re.sub(r"^\S+", "<ip>", v)
                elif k == "dst_net":
                    v = re.sub(r"^\S+", "<net>", v)
            elif g in ("N5", "S3"):
                v = mask_c2_str(v)
        if ports and g in ("N2", "N3", "N5"):
            v = RE_PORT.sub(r"\1/<port>", v)
        if ts and g == "N6" and k in ("first_packet_s", "last_packet_s"):
            return None
        if tool:
            if g == "S1" and k in ("interp", "linkage"):
                return None
            if g == "S2" and ((k == "section" and TOOL_SECTIONS.match(v)) or
                              (k == "segment" and v.split(" ", 1)[0] in ("interp", "dynamic"))):
                return None
            if g == "S3" and RE_TOOL.search(v):
                return None
            if g == "S4" and (k in ("interp", "needed") or RE_TOOLSYM.match(v)):
                return None
        return v
    return f


# ---------------------------------------------------------------- rows
def static_rows(rowset: str) -> list[dict]:
    idx = [r for r in csv.DictReader(open(P.BUILD / "static_index.csv")) if r["status"] in ("ok", "err")]
    if rowset == "all":
        return idx
    sp = json.load(open(P.SPLITS / "s-rand.json"))
    keep = {(c, i) for part in ("train", "val") for c in ("iotmal", "iotfw", "msrc") for i in sp[part].get(c, [])}
    return [r for r in idx if r["corpus"] == "paired" or (r["corpus"], r["id"]) in keep]


def network_rows(variant: str | None) -> list[dict]:
    idx = [r for r in csv.DictReader(open(P.BUILD / "network_index.csv")) if r["status"].endswith("ok")]
    if variant:
        d = FEAT / "network_var" / variant
        have = {p.name[:-5] for p in d.glob("*.json")}
        idx = [r for r in idx if r["stem"] in have]
    return idx


# ---------------------------------------------------------------- worker
_W: dict = {}


def _init(tok_path: str):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _W["count"] = SER.Counter_(tok_path if tok_path else None)


def _job(args):
    """One feature JSON -> {spec: jsonl line} for all specs of this unit."""
    kind, row, specs = args
    out = {}
    cache: dict = {}
    for sp in specs:
        if kind == "static":
            path = FEAT / "static" / f"{row['sha256']}.json"
            base = {"id": row["id"], "corpus": row["corpus"], "view": "static", "sha256": row["sha256"]}
        else:
            sub = f"network_var/{sp['variant']}" if sp["variant"] else "network"
            path = FEAT / sub / f"{row['stem']}.json"
            base = {"id": row["stem"], "corpus": row["corpus"], "view": "network", "md5": row["md5"],
                    "run_id": row["run_id"]}
        if path not in cache:
            try:
                cache[path] = json.load(open(path))
            except (OSError, ValueError):
                cache[path] = None
        js = cache[path]
        if js is None or "_fatal" in js:
            continue
        text, meta = SER.serialize(js, sp["groups"], sp["fmt"], None, sp["budget"], _W["count"], "raw+scan",
                                   return_meta=True, item_filter=make_filter(sp["flags"]))
        need = sum(meta["need"].values())
        trunc = any(meta["need"][g] > meta["share"][g] for g in meta["need"])
        out[sp["name"]] = json.dumps({**base, "text": text, "n_tokens": meta["n_tokens"], "n_need": need,
                                      "trunc": trunc}, ensure_ascii=False)
    return out


def expand(specs: str) -> list[str]:
    out = []
    for s in specs.split(","):
        if s == "@h1":
            out += h1_specs()
        elif s == "@anchors":
            out += ANCHORS
        elif s:
            out.append(s)
    return list(dict.fromkeys(out))


def cmd_build(a):
    names = expand(a.specs)
    specs = [parse_spec(n) for n in names]
    tok = str(TOKENIZER) if TOKENIZER.exists() and not a.chars else ""
    TEXTS.mkdir(parents=True, exist_ok=True)
    jobs = []
    st = [s for s in specs if s["view"] == "static"]
    if st:
        for r in static_rows(a.rows):
            jobs.append(("static", r, st))
    by_var = defaultdict(list)
    for s in specs:
        if s["view"] == "network":
            by_var[s["variant"]].append(s)
    for var, ss in by_var.items():
        for r in network_rows(var):
            jobs.append(("network", r, ss))
    if a.limit:
        jobs = jobs[: a.limit]
    t0 = time.time()
    tmp = {n: f"{TEXTS / n}.jsonl.part" for n in names}
    fhs = {n: open(tmp[n], "w") for n in names}
    cnt = Counter()
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(tok,)) as ex:
        for i, res in enumerate(ex.map(_job, jobs, chunksize=32)):
            for n, line in res.items():
                fhs[n].write(line + "\n")
                cnt[n] += 1
            if i % 20000 == 0:
                print(f"texts {i}/{len(jobs)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    for n in names:
        fhs[n].close()
        os.replace(tmp[n], TEXTS / f"{n}.jsonl")
        sp = next(s for s in specs if s["name"] == n)
        json.dump({"spec": n, "view": sp["view"], "groups": sp["groups"], "fmt": sp["fmt"], "budget": sp["budget"],
                   "flags": sorted(sp["flags"]), "variant": sp["variant"], "rows": a.rows, "n": cnt[n],
                   "token_count": "jina tokenizer (WORK/hf/jina_tokenizer.json)" if tok else "chars/3.2",
                   "built": time.strftime("%Y-%m-%dT%H:%M:%S")},
                  open(TEXTS / f"{n}.meta.json", "w"), indent=1)
    print(json.dumps({"specs": len(names), "rows": dict(cnt), "jobs": len(jobs),
                      "token_count": "jina" if tok else "chars/3.2", "seconds": round(time.time() - t0)}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--specs", required=True, help="comma list; @h1 and @anchors expand")
    b.add_argument("--rows", default="all", choices=["all", "h1", "var"])
    b.add_argument("--jobs", type=int, default=90)
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--chars", action="store_true", help="count tokens as chars/3.2 (no tokenizer)")
    ls = sub.add_parser("list")
    ls.add_argument("specs")
    a = ap.parse_args()
    if a.cmd == "list":
        for n in expand(a.specs):
            print(n, json.dumps({k: (sorted(v) if isinstance(v, set) else v) for k, v in parse_spec(n).items()}))
        return
    cmd_build(a)


if __name__ == "__main__":
    main()
