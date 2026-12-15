"""F1 system overview (hand-written SVG -> PDF + PNG with rsvg-convert): two views, one encoder, three pair types,
downstream tasks. No data is read."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from full.paper.common import C, FIGS, missing  # noqa: E402

W, H = 720, 345  # px; 7.16 in wide at ~100 px/in


def box(x, y, w, h, title, lines=(), fill="#ffffff", stroke=C["ink2"], bold=True):
    t = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>',
         f'<text x="{x + w / 2}" y="{y + 16}" text-anchor="middle" class="{"b" if bold else "t"}">{title}</text>']
    for i, ln in enumerate(lines):
        t.append(f'<text x="{x + w / 2}" y="{y + 31 + 12 * i}" text-anchor="middle" class="s">{ln}</text>')
    return "\n".join(t)


def arrow(x1, y1, x2, y2, col=C["ink2"], dash=False, label=None, lx=0, ly=-4):
    d = ' stroke-dasharray="4 3"' if dash else ""
    s = f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="1.4" marker-end="url(#a)"{d}/>'
    if label:
        s += f'<text x="{(x1 + x2) / 2 + lx}" y="{(y1 + y2) / 2 + ly}" text-anchor="middle" class="s">{label}</text>'
    return s


def svg() -> str:
    blue, orange, aqua = C["blue"], C["orange"], C["aqua"]
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         "<defs><marker id='a' markerWidth='8' markerHeight='8' refX='7' refY='4' orient='auto'>"
         f"<path d='M0,0 L8,4 L0,8 z' fill='{C['ink2']}'/></marker></defs>",
         "<style>text{font-family:'DejaVu Sans',Arial,sans-serif;fill:#191919}.b{font-size:11px;font-weight:bold}"
         ".t{font-size:11px}.s{font-size:9px;fill:#444}</style>",
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    # inputs
    p.append(box(10, 30, 150, 92, "ELF binary (static)", ["header S1, strings S3,", "imports S4, syscall /", "net-constant atoms SB",
                                                         "(capstone, no execution)"], fill="#eaf2fc", stroke=blue))
    p.append(box(10, 190, 150, 92, "Sandbox pcap (network)", ["endpoints, ports, TCP state N2,", "protocol / port mix N3,",
                                                             "noise filter, C2 masks", "(offline, tshark)"], fill="#fdeee5", stroke=orange))
    # texts
    p.append(box(185, 48, 120, 56, "static text", ["JSON, ≤ 1 024 tokens", "prefix: binary view"]))
    p.append(box(185, 208, 120, 56, "network text", ["JSON, ≤ 1 024 tokens", "prefix: traffic view"]))
    p.append(arrow(160, 76, 185, 76))
    p.append(arrow(160, 236, 185, 236))
    # encoder
    p.append(box(335, 105, 130, 100, "one shared encoder", ["jina-code-embeddings-0.5b", "+ LoRA (rank 16)", "mean pool, L2 norm",
                                                            "same weights, both views"], fill="#f4f4f4"))
    p.append(arrow(305, 76, 335, 135))
    p.append(arrow(305, 236, 335, 175))
    # space + losses
    p.append(box(495, 12, 215, 172, "one embedding space", [], fill="#ffffff"))
    for i, (txt, col) in enumerate((("(s, p) binary ↔ its run: L_sp", blue), ("(s, s) two views of a binary: L_ss", aqua),
                                    ("(p, p) two views of a run: L_pp", orange), ("iotfw static ↔ malware: L_neg", C["gray"]),
                                    ("cross-view family term: L_fam", C["violet"]))):
        y = 50 + 20 * i
        p.append(f'<circle cx="510" cy="{y - 3}" r="4" fill="{col}"/>')
        p.append(f'<text x="520" y="{y}" class="t">{txt}</text>')
    p.append('<text x="602" y="158" text-anchor="middle" class="s">L = L_sp + αL_ss + βL_pp + γL_neg + λL_fam</text>')
    p.append('<text x="602" y="172" text-anchor="middle" class="s">(InfoNCE; SupCon for L_neg and L_fam)</text>')
    p.append(arrow(465, 140, 495, 110))
    # downstream
    p.append(box(495, 205, 215, 112, "frozen encoder → tasks", ["R: binary ↔ traffic retrieval (s→p, p→s)",
                                                                "D-ss: malware vs iotfw (static)",
                                                                "D-ps: pcap-only threshold, static query",
                                                                "F-xy: family in / across views",
                                                                "open set, few-shot, linking, kNN"], fill="#f4f4f4"))
    p.append(arrow(465, 170, 495, 250))
    p.append('<text x="250" y="333" text-anchor="middle" class="s">benign iotfw binaries have no traffic: they get only '
             '(s, s) pairs, so "has a pcap" is no label</text>')
    p.append("</svg>")
    return "\n".join(p)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    s = FIGS / "f1_overview.svg"
    s.write_text(svg())
    exe = shutil.which("rsvg-convert")
    if not exe:
        missing("F1 PDF/PNG", "rsvg-convert not found (run in nix/paper.nix); the SVG is written")
        return
    subprocess.run([exe, "-f", "pdf", "-o", str(FIGS / "f1_overview.pdf"), str(s)], check=True)
    subprocess.run([exe, "-f", "png", "-z", "3", "-o", str(FIGS / "f1_overview.png"), str(s)], check=True)
    print("fig f1_overview")


if __name__ == "__main__":
    main()
