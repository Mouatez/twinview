"""G11 polar bars of the E27 integrated-gradient share per feature group: (a) static view, (b) network view.
Source: explain/tokens.jsonl.gz of the S-rand v2 runs s0-s2 (200 test samples each; target = the partner-view
embedding). A token's group is the stored `group`; its sub-group is the second-level JSON key of the view text
(for example strings/url, endpoints/dns), found by a scan of the JSON structure of the text. Share = sum |IG| of the
sub-group / sum |IG| of the view text (prefix excluded), mean over samples; bar = mean over seeds, dots = seeds."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, SRAND, jsonl, rp  # noqa: E402
from full.paper.tops import TW, save, style  # noqa: E402

MIN_SHARE = 0.01
GCOL = {"strings": C["blue"], "symbols": C["aqua"], "syscalls": C["yellow"], "net_constants": C["red"],
        "header": C["green"], "string_table": C["ink"], "endpoints": C["orange"], "protocols": C["violet"]}


def char_paths(text: str):
    """(first-level, second-level) JSON key at each char of text (scan from the first '{'); '' outside."""
    out = [("", "")] * len(text)
    i0 = text.find("{")
    if i0 < 0:
        return out
    stack = []  # [type, key]
    in_str, esc, buf, last_str = False, False, [], None
    pending_key = None
    for i in range(i0, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                last_str = "".join(buf)
                pending_key = last_str if stack and stack[-1][0] == "o" else None
            else:
                buf.append(ch)
        else:
            if ch == '"':
                in_str, buf = True, []
            elif ch == ":" and pending_key is not None:
                stack[-1][1] = pending_key
                pending_key = None
            elif ch in "{[":
                stack.append(["o" if ch == "{" else "a", None])
                pending_key = None
            elif ch in "}]":
                if stack:
                    stack.pop()
                pending_key = None
            elif ch == ",":
                pending_key = None
        keys = [k for t, k in stack if t == "o" and k is not None]
        out[i] = (keys[0] if keys else "", keys[1] if len(keys) > 1 else "")
    return out


def tok_text(t: str) -> str:
    return t.replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")


def shares(run):
    """view -> sub-group -> list of per-sample shares."""
    res = {"static": defaultdict(list), "network": defaultdict(list)}
    nsamp = {"static": 0, "network": 0}
    for rec in jsonl(run / "explain" / "tokens.jsonl.gz"):
        toks = [tok_text(t) for t in rec["tokens"]]
        starts = np.cumsum([0] + [len(t) for t in toks[:-1]])
        text = "".join(toks)
        # skip the instruction prefix: scan from the first token that is not 'prefix'
        first = next((k for k, g in enumerate(rec["group"]) if g != "prefix"), 0)
        cp = char_paths(text[starts[first]:] if first < len(starts) else text)
        off = starts[first] if first < len(starts) else 0
        acc = defaultdict(float)
        tot = 0.0
        for k, (g, ig) in enumerate(zip(rec["group"], rec["ig"])):
            if not g or g == "prefix":
                continue
            a = abs(ig)
            mid = starts[k] + len(toks[k]) // 2 - off
            k1, k2 = cp[mid] if 0 <= mid < len(cp) else ("", "")
            name = f"{g}/{k2}" if k1 == g and k2 else f"{g}/(keys, syntax)"
            acc[name] += a
            tot += a
        if tot <= 0:
            continue
        nsamp[rec["view"]] += 1
        for name, v in acc.items():
            res[rec["view"]][name].append(v / tot)
        res[rec["view"]]["_n"].append(1)
    # mean share per sample (missing sub-group in a sample = 0)
    out = {}
    for view, d in res.items():
        n = len(d.pop("_n", []))
        out[view] = {name: float(np.sum(v) / max(n, 1)) for name, v in d.items()}
        out[view]["_n"] = n
    return out


def main():
    plt = style()
    runs = [rp(r) for r in SRAND[:3]]
    per = [shares(r) for r in runs]
    fig = plt.figure(figsize=(TW, 3.2))
    key = {}
    for pi, (view, title, top) in enumerate((("static", "(a) static view", 2), ("network", "(b) network view", 4))):
        names = set().union(*[set(p[view]) for p in per]) - {"_n"}
        mean = {n: float(np.mean([p[view].get(n, 0.0) for p in per])) for n in names}
        grp = {}
        for n in names:
            grp.setdefault(n.split("/")[0], []).append(n)
        gorder = sorted(grp, key=lambda g_: -sum(mean[n] for n in grp[g_]))
        labels, vals, seeds = [], [], []
        for g_ in gorder:
            subs = sorted(grp[g_], key=lambda n: -mean[n])
            keep = [n for n in subs if not n.endswith("(keys, syntax)") and mean[n] >= MIN_SHARE][:top]
            rest = [n for n in subs if n not in keep]
            for n in keep:
                labels.append(n)
                vals.append(mean[n])
                seeds.append([p[view].get(n, 0.0) for p in per])
            if rest and sum(mean[n] for n in rest) >= MIN_SHARE:
                labels.append(f"{g_}/other ({len(rest)})")
                vals.append(sum(mean[n] for n in rest))
                seeds.append([sum(p[view].get(n, 0.0) for n in rest) for p in per])
        ax = fig.add_subplot(1, 2, pi + 1, projection="polar")
        th = np.linspace(0, 2 * np.pi, len(vals), endpoint=False)
        wdt = 2 * np.pi / len(vals) * 0.82
        cols = [GCOL.get(n.split("/")[0], C["gray"]) for n in labels]
        rmax = max(vals) * 1.08
        ax.bar(th, vals, width=wdt, color=cols, alpha=0.85, edgecolor="white", lw=0.6)
        for t, sv in zip(th, seeds):
            ax.scatter([t] * len(sv), sv, s=3, color=C["ink"], zorder=3, lw=0)
        ax.set_ylim(0, rmax)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_xticks(th)
        ax.set_xticklabels([])
        rt = [x for x in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6) if x < rmax]
        ax.set_yticks(rt, [f"{x:.1f}" for x in rt], fontsize=6.5)
        ax.set_rlabel_position(90 / len(vals) * 2)
        ax.grid(color="#e6e6e6", lw=0.5)
        ax.spines["polar"].set_visible(False)
        for t, lab, v in zip(th, labels, vals):
            ang = np.degrees(t)
            ha = "left" if 5 < ang < 175 else "right" if 185 < ang < 355 else "center"
            sub = lab.split("/", 1)[1].replace("_", " ")
            ax.text(t, rmax * 1.13, f"{sub}\n{v:.2f}", ha=ha, va="center", fontsize=6.5, color=C["ink"],
                    linespacing=0.95)
        ax.set_title(title + f", {per[0][view]['_n']} samples × {len(per)} seeds", fontsize=7, pad=18, loc="center")
        from matplotlib.patches import Patch
        gl = [Patch(color=GCOL.get(g_, C["gray"]), label=f"{g_.replace('_', ' ')} "
                    f"{sum(v for l_, v in zip(labels, vals) if l_.split('/')[0] == g_):.2f}") for g_ in gorder
              if any(l_.split('/')[0] == g_ for l_ in labels)]
        ax.legend(handles=gl, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3 if view == "static" else 2,
                  fontsize=6.5, handlelength=0.9, handletextpad=0.3, columnspacing=0.7)
        key[view] = {"shares_mean": {l: v for l, v in zip(labels, vals)}, "per_seed": {l: s for l, s in zip(labels, seeds)},
                     "group_totals": {g: float(sum(v for l, v in zip(labels, vals) if l.split("/")[0] == g))
                                      for g in {l.split("/")[0] for l in labels}}}
    try:
        from full.paper.common import f5m
        M = f5m("srand")
        key["f5_group_ig_share"] = {k.split("group_ig_share/")[1]: v for k, v in M.items()
                                    if k.startswith("E27/group_ig_share/") and not k.endswith("/")}
    except Exception as e:  # noqa: BLE001
        key["f5_group_ig_share"] = f"not read: {e}"
    fig.subplots_adjust(left=0.08, right=0.92, top=0.82, bottom=0.2, wspace=0.6)
    save(fig, "g11_polar", {
        "shows": "E27 |IG| share per sub-group (second-level JSON key) of the static and the network view",
        "sources": [str(r / "explain" / "tokens.jsonl.gz") for r in runs], "seeds": [0, 1, 2], "values": key,
        "note": "colour = first-level group (stored token group); bar = second-level JSON key inside the group "
                "(top 2 per static group, top 4 per network group, share >= 0.01; the rest of the group, with its key "
                "names, brackets and quotes, summed as 'other (n)'); legend = group total of the drawn bars. "
                "f5_group_ig_share = the stored E27 aggregate (T9/F15) for comparison; it may differ slightly in the "
                "aggregation (this figure: mean over samples of the per-sample share)"})


if __name__ == "__main__":
    main()
