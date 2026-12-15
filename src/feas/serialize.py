"""Feature JSON (extract_static.py / extract_network.py) -> text for the encoder.

    serialize(sample, groups, fmt="kv", order=None, token_budget=1024, tokenizer=None, dst="raw+scan")

- Every group becomes a list of (key, value) items with stable key names. The three formats render the
  same items: `kv` (`## <group>` header + `key: value` lines), `json` (one compact object per group,
  keys -> lists), `sent` (one template sentence per item).
- `order`: None = the order of `groups`; a list = that order.
- Truncation: each group gets a fair share of the token budget (water-filling: a group that needs less
  than its share gives the rest to the others). Inside a group, items stay in their order and the last
  kept item is cut. The token count uses `tokenizer` (a `tokenizers.Tokenizer`, an HF tokenizer, or a
  path to tokenizer.json); without one it estimates 1 token per 3.2 characters.
- Network text never holds the sandbox hostname or an architecture word: noise.scrub() and ARCH_RE
  replace them (`mask_arch=True`, default).
- `dst` picks the N2 endpoint variants: any '+'-joined subset of raw, masked, scan.

CLI (writes JSONL {id, text, n_tokens, groups}):
    python -I src/feas/serialize.py --features data/features/network --groups N1,N2,N5 --fmt kv \
        --budget 512 --tokenizer <dir>/tokenizer.json --out <file>.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from noise import scrub  # noqa: E402

TITLE = {"S1": "header", "S2": "layout", "S3": "strings", "S4": "symbols", "S5": "disasm", "S6": "bytes",
         "S7": "packer", "S8": "decompiled", "N1": "dns", "N2": "endpoints", "N3": "protocols", "N4": "flows", "N5": "payload",
         "N6": "timing"}
STATIC = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
NETWORK = ["N1", "N2", "N3", "N4", "N5", "N6"]
ARCH_RE = re.compile(r"(?i)\b(?:x86[_-]64|amd64|i[3-6]86|x86|mips(?:el|64|64el)?|arm(?:v\d+\w*|el|hf|eb|64)?|"
                     r"aarch64|powerpc(?:64)?|ppc(?:64|440fp)?(?:le)?|sparc|m68k|sh4|spc|mpsl|arc)\b")
STR_CATS = ["ip", "domain", "url", "user_agent", "shell", "credential", "path", "other"]


def _kb(n):
    return f"{round(n / 1024)}k" if n >= 1024 else str(n)


# ---------- items per group ----------
def items_static(g: str, s: dict) -> list[tuple[str, str]]:
    x = s.get(g)
    if not x:
        return []
    if g == "S1":
        return [(k, str(x[k]).lower()) for k in ("class", "endian", "machine", "type", "osabi", "flags", "entry",
                                                 "interp", "linkage", "stripped", "has_shdr") if x.get(k) not in (None, "")] \
            + [("size", _kb(x.get("size", 0)))]
    if g == "S2":
        out = [("section", f"{c['name'] or '-'} {c['type'].lower()} {c['flags'] or '-'} size={_kb(c['size'])} "
                           f"ent={c['entropy']:.1f}") for c in x["sections"]]
        out += [("segment", f"{c['type'].lower()} {c['flags'] or '-'} file={_kb(c['filesz'])} mem={_kb(c['memsz'])} "
                            f"ent={c['entropy']:.1f}") for c in x["segments"]]
        return out
    if g == "S3":
        out = []
        dec = x.get("decoded", {}).get("cats", {})
        for c in STR_CATS[:-1]:  # informative categories first, then decoded, then "other"
            out += [(c, v) for v in x["cats"].get(c, [])]
            out += [(f"xor_{c}", v) for v in dec.get(c, [])]
        out += [("other", v) for v in x["cats"].get("other", [])]
        return out
    if g == "S4":
        out = [("interp", x["interp"])] if x.get("interp") else []
        out += [("needed", v) for v in x.get("needed", [])]
        out += [("function", v) for v in x.get("functions", [])]
        out += [("object", v) for v in x.get("objects", [])]
        return out or [("symbols", "none")]
    if g == "S5":
        out = [("mode", x["mode"])]
        if x.get("histogram"):
            out.append(("mnemonics", " ".join(f"{k}:{v}" for k, v in list(x["histogram"].items())[:30])))
        for f in x.get("functions", []):
            out.append((f"fn {f['name'][:40]}", "; ".join(f["insns"])))
        return out
    if g == "S6":
        return [("entropy", f"{x['entropy']:.2f}"), ("zero", f"{x['frac_zero']:.2f}"),
                ("printable", f"{x['frac_printable']:.2f}"), ("high", f"{x['frac_high']:.2f}"),
                ("window_entropy", " ".join(f"{v:.1f}" for v in x["win_entropy_q"])),
                ("high_entropy_windows", f"{x['frac_win_gt7']:.2f}")]
    if g == "S8":  # Ghidra pseudo-C (probe only): list of {name, size, c}; whitespace collapsed
        return [(f"fn {f['name'][:40]}", " ".join(f["c"].split())) for f in x if f.get("c")]
    if g == "S7":
        return [("upx", "yes" if x["upx"] else "no"), ("upx_magic", str(x["upx_magic_count"])),
                ("upx_version", x["upx_version"] or "none"), ("upx_info", "yes" if x["upx_info"] else "no"),
                ("packed_heuristic", "yes" if x["packed_heuristic"] else "no")]
    raise KeyError(g)


def items_network(g: str, s: dict, dst: str = "raw+scan") -> list[tuple[str, str]]:
    x = s.get(g)
    if x is None:
        return []
    if g == "N1":
        out = [("query", f"{n} x{c}" if c > 1 else n) for n, c in x["queries"]]
        out += [("answer", f"{n} -> {','.join(a)}") for n, a in x["answers"].items()]
        if x.get("rcodes"):
            out.append(("rcodes", " ".join(f"{k}:{v}" for k, v in x["rcodes"].items())))
        return out or [("dns", "none")]
    if g == "N2":
        want = set(dst.split("+"))
        out = []
        if "scan" in want:
            out += [("scan", f"{c['n_ips']} IPs on {c['proto']}/{c['port']}") for c in x["scan"]]
        if "raw" in want:
            out += [("dst", f"{c['ip']} {c['proto']}/{c['port']} pkts={c['pkts']} "
                            f"{'established' if c['est'] else 'no-answer'} {c['type']}") for c in x["raw"]]
        if "masked" in want:
            out += [("dst_net", f"{c['net']} {c['proto']}/{c['port']} pkts={c['pkts']}") for c in x["masked"]]
        return out or [("endpoints", "none")]
    if g == "N3":
        return ([("protocol", f"{k} {v:.2f}") for k, v in x["protocols"].items()]
                + [("port", f"{k} {v:.2f}") for k, v in x["ports"].items()]) or [("protocols", "none")]
    if g == "N4":
        keys = ("n_flows", "n_tcp", "n_udp", "n_icmp", "n_out", "n_established", "n_syn_only", "n_rst",
                "n_remote_ips", "n_remote_ports")
        out = [(k[2:] if k.startswith("n_") else k, str(x[k])) for k in keys]
        out += [("bytes_out", _kb(x["bytes_out"])), ("bytes_in", _kb(x["bytes_in"])),
                ("pkts_per_flow", " ".join(str(v) for v in x["pkts_per_flow_q"])),
                ("dur_per_flow", " ".join(f"{v:.0f}" for v in x["dur_per_flow_q"]))]
        return out
    if g == "N5":
        out = [("http", v) for v in x["http"]]
        out += [("telnet", v) for v in x["telnet"]]
        for c in x["c2"]:
            out.append(("c2", f"{c['ep']} {c['ip']} out={c['out_hex'] or '-'} {c['out_txt']} | in={c['in_hex'] or '-'} "
                              f"{c['in_txt']}".strip()))
        for c in x["udp"]:
            out.append(("udp", f"{c['ep']} {c['ip']} out={c['out_hex'] or '-'} {c['out_txt']}".strip()))
        return out or [("payload", "none")]
    if g == "N6":
        if x.get("t_first") is None:
            return [("timing", "no traffic")]
        return [("first_packet_s", f"{x['t_first']:.0f}"), ("last_packet_s", f"{x['t_last']:.0f}"),
                ("active_seconds", str(x["active_s"])), ("max_pps", str(x["max_pps"])),
                ("bursts", str(x["n_bursts"])), ("burst_len", " ".join(str(v) for v in x["burst_len_q"])),
                ("iat_out", " ".join(f"{v:.2f}" for v in x.get("iat_out_q", []))),
                ("retry_period_s", "none" if x["retry_period_s"] is None else f"{x['retry_period_s']:.0f}")]
    raise KeyError(g)


def group_items(g: str, sample: dict, dst: str = "raw+scan", mask_arch: bool = True) -> list[tuple[str, str]]:
    if g.startswith("S"):
        return items_static(g, sample)
    its = items_network(g, sample, dst)
    clean = []
    for k, v in its:
        v = scrub(v)
        if mask_arch:
            v = ARCH_RE.sub("<arch>", v)
        clean.append((k, v))
    return clean


# ---------- rendering ----------
def render_header(g: str, fmt: str) -> str:
    if fmt == "kv":
        return f"## {TITLE[g]}"
    if fmt == "sent":
        return f"{TITLE[g].capitalize()}:"
    return ""


def render_item(g: str, k: str, v: str, fmt: str) -> str:
    if fmt == "kv":
        return f"{k}: {v}"
    if fmt == "sent":
        return sentence(g, k, v)
    return json.dumps(v, ensure_ascii=False)  # json: values only; keys are added by the group renderer


SENT = {
    "S1": "The ELF {k} is {v}.", "S2": "The file has a {k} {v}.", "S4": "It has the {k} {v}.",
    "S6": "The byte statistic {k} is {v}.", "S7": "The packer check {k} is {v}.",
    "N1": "The sample sends the DNS {k} {v}.", "N2": "The traffic has the {k} {v}.",
    "N3": "The traffic has the {k} share {v}.", "N4": "The flow count {k} is {v}.",
    "N5": "The {k} payload is {v}.", "N6": "The timing value {k} is {v}.",
}


def sentence(g: str, k: str, v: str) -> str:
    if g == "S3":
        kind = k.replace("xor_", "")
        pre = "an XOR-decoded" if k.startswith("xor_") else "a"
        return f'It contains {pre} {kind.replace("_", " ")} string "{v}".'
    if g == "S8":
        return f"The decompiled function {k[3:]} is: {v}."
    if g == "S5":
        if k == "mode":
            return f"The disassembly uses {v}."
        if k == "mnemonics":
            return f"The most frequent instructions are {v}."
        return f"The function {k[3:]} starts with: {v}."
    return SENT[g].format(k=k.replace("_", " "), v=v)


class Counter_:
    """Token counter: real tokenizer when given, else 1 token per 3.2 characters."""

    def __init__(self, tokenizer=None):
        if isinstance(tokenizer, str):
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(tokenizer)
        self.t = tokenizer

    def __call__(self, texts: list[str]) -> list[int]:
        if not texts:
            return []
        if self.t is None:
            return [max(1, round(len(x) / 3.2)) for x in texts]
        if hasattr(self.t, "encode_batch"):
            return [len(e.ids) for e in self.t.encode_batch(texts, add_special_tokens=False)]
        return [len(ids) for ids in self.t(texts, add_special_tokens=False)["input_ids"]]


def _cut(text: str, ntok: int, have: int) -> str:
    if have <= 0 or ntok <= 0:
        return ""
    return text[: max(0, int(len(text) * ntok / have) - 1)]


def fair_shares(need: list[int], budget: int) -> list[int]:
    share = [0] * len(need)
    left = list(range(len(need)))
    rem = budget
    while left:
        s = rem // len(left)
        small = [i for i in left if need[i] <= s]
        if not small:
            for i in left:
                share[i] = s
            break
        for i in small:
            share[i] = need[i]
            rem -= need[i]
        left = [i for i in left if i not in small]
    return share


def serialize(sample: dict, groups: list[str], fmt: str = "kv", order: list[str] | None = None,
              token_budget: int = 1024, tokenizer=None, dst: str = "raw+scan", mask_arch: bool = True,
              return_meta: bool = False, item_filter=None):
    """item_filter(group, key, value) -> new value, or None to drop the item (masking; default: none)."""
    assert fmt in ("kv", "json", "sent"), fmt
    count = tokenizer if isinstance(tokenizer, Counter_) else Counter_(tokenizer)
    gs = list(order) if order else list(groups)
    lines = {}
    for g in gs:
        its = group_items(g, sample, dst, mask_arch)
        if item_filter is not None:
            its = [(k, v2) for k, v in its if (v2 := item_filter(g, k, v)) is not None]
        lines[g] = [(k, render_item(g, k, v, fmt)) for k, v in its]
    flat = [ln for g in gs for _, ln in lines[g]]
    ntok = dict(zip(flat, count(flat))) if flat else {}
    head = {g: render_header(g, fmt) for g in gs}
    hcost = dict(zip(gs, count([head[g] or " " for g in gs])))
    need = [hcost[g] + sum(ntok[ln] + 1 for _, ln in lines[g]) for g in gs]
    shares = fair_shares(need, token_budget)
    kept = {}
    for g, share in zip(gs, shares):
        left = share - hcost[g]
        out = []
        for k, ln in lines[g]:
            c = ntok[ln] + 1
            if c <= left:
                out.append((k, ln))
                left -= c
            else:
                part = _cut(ln, left - 1, ntok[ln]) if fmt != "json" else ""
                if part:
                    out.append((k, part))
                left = 0
                break
        kept[g] = out
    if fmt == "json":
        obj = {}
        for g in gs:
            d: dict = {}
            for k, ln in kept[g]:
                d.setdefault(k, []).append(json.loads(ln))
            obj[TITLE[g]] = {k: (v[0] if len(v) == 1 else v) for k, v in d.items()}
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    else:
        blocks = []
        for g in gs:
            body = [ln for _, ln in kept[g]]
            blocks.append("\n".join([head[g]] + body) if fmt == "kv" else " ".join([head[g]] + body))
        text = "\n".join(blocks) if fmt == "kv" else "\n".join(blocks)
    if not return_meta:
        return text
    return text, {"n_tokens": count([text])[0], "need": dict(zip(gs, need)), "share": dict(zip(gs, shares)),
                  "items": {g: (len(kept[g]), len(lines[g])) for g in gs}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="dir of feature JSON files")
    ap.add_argument("--groups", required=True)
    ap.add_argument("--fmt", default="kv")
    ap.add_argument("--budget", type=int, default=1024)
    ap.add_argument("--dst", default="raw+scan")
    ap.add_argument("--tokenizer")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    groups = a.groups.split(",")
    count = Counter_(a.tokenizer)
    with open(a.out, "w") as fh:
        for f in sorted(glob.glob(os.path.join(a.features, "*.json"))):
            s = json.load(open(f))
            text, meta = serialize(s, groups, a.fmt, None, a.budget, count, a.dst, return_meta=True)
            fh.write(json.dumps({"id": Path(f).stem, "text": text, "n_tokens": meta["n_tokens"],
                                 "groups": groups}) + "\n")


if __name__ == "__main__":
    main()
