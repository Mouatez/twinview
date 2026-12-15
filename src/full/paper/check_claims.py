"""Check the numbers of the paper against their sources; stdlib only, no run dir needed.

    python3 -I src/full/paper/check_claims.py [--claims paper/repro/claims.tsv] [--tables paper/repro/tables.tsv]

1. Claims (claims.tsv, one headline number per row): id, tex (file under paper/), printed (the number as the
   text prints it), source (repo-relative file), locator, scale, note. Locators:
     json:k1|k2|...      value at that key path of a JSON file (keys may contain '/')
     md:<row text>|<col>[#n]  n-th (default first) number in column <col> (1 = first cell) of the first table row
                         that contains <row text>
     expr:<python>       arithmetic over v["<claim id>"] of earlier rows (e.g. a ratio)
   A claim passes when value * scale, rounded to the decimals of `printed`, equals `printed`, and `printed` occurs
   in the tex file.
2. Tables (tables.tsv: label, tex, sources): every decimal number inside the LaTeX table with that label must equal a
   number of its sources (';'-separated: generated paper/shared/tables/*.md, aggregate JSON) rounded to the printed decimals.
Exit code 1 on any failure. Output: one line per check and a summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PAPER = REPO / "paper"
NUM = re.compile(r"(?<![\w.])-?\d*\.?\d+")


def first_num(s: str) -> float:
    m = NUM.search(s.replace(",", ""))
    if not m:
        raise ValueError(f"no number in {s!r}")
    return float(m.group())


def locate(src: Path, loc: str, v: dict) -> float:
    kind, _, arg = loc.partition(":")
    if kind == "json":
        o = json.loads(src.read_text())
        for k in arg.split("|"):
            o = o[int(k)] if isinstance(o, list) else o[k]
        return float(o)
    if kind == "md":
        row, col = arg.rsplit("|", 1)
        col, _, nth = col.partition("#")
        for ln in src.read_text().splitlines():
            if ln.startswith("|") and row in ln:
                cells = [c.strip() for c in ln.strip().strip("|").split("|")]
                nums = NUM.findall(cells[int(col) - 1].replace(",", ""))
                return float(nums[int(nth or 1) - 1])
        raise KeyError(f"row {row!r} not in {src}")
    if kind == "expr":
        return float(eval(arg, {"__builtins__": {}}, {"v": v}))  # noqa: S307 (own claim file)
    raise ValueError(f"unknown locator {loc}")


def decimals(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


def tex_text(name: str) -> str:
    t = (PAPER / name).read_text()
    return re.sub(r"\\num\{([^}]*)\}", r"\1", t).replace("\\,", "")


def check_claims(path: Path) -> list[str]:
    fails, v = [], {}
    for r in csv.DictReader(path.open(), delimiter="\t"):
        if not r["id"] or r["id"].startswith("#"):
            continue
        src = REPO / r["source"] if r["source"] else None
        try:
            val = locate(src, r["locator"], v) * float(r["scale"] or 1)
        except Exception as e:  # noqa: BLE001
            fails.append(f"FAIL {r['id']}: {type(e).__name__}: {e}")
            continue
        v[r["id"]] = val
        p = r["printed"]
        if not p:  # helper row: value for a later expr
            continue
        ok_val = abs(val - float(p)) <= 0.5 * 10 ** -decimals(p) + 1e-9  # half-up rounding of the source
        ok_tex = p in tex_text(r["tex"]) if r["tex"] else True
        tag = "ok  " if ok_val and ok_tex else "FAIL"
        msg = f"{tag} {r['id']}: printed {p}, source {val:.6g}" + ("" if ok_tex else f" (not in {r['tex']})")
        print(msg)
        if tag == "FAIL":
            fails.append(msg)
    return fails


def table_env(tex: str, label: str) -> str:
    i = tex.index(f"\\label{{{label}}}")
    a = max(tex.rfind("\\begin{table", 0, i), tex.rfind("\\begin{table*", 0, i))
    b = tex.find("\\end{table", i)
    return tex[a:b]


def norm(x: str) -> str:
    x = x.lstrip("-")
    return "0" + x if x.startswith(".") else x


def check_tables(path: Path) -> list[str]:
    """Each decimal number of the LaTeX table must equal a number of the sources after rounding the source to the
    decimals that the table prints (half-up tolerance). Sources: ';'-separated repo files (md tables, JSON)."""
    fails = []
    for r in csv.DictReader(path.open(), delimiter="\t"):
        if not r["label"] or r["label"].startswith("#"):
            continue
        env = table_env((PAPER / r["tex"]).read_text(), r["label"])
        body = env[env.find("\\midrule"):] if "\\midrule" in env else env
        body = re.sub(r"\\(label|caption|ref|cite)\{[^}]*\}", "", body)
        nums = sorted({norm(m) for m in re.findall(r"(?<![\w])-?\d*\.\d+", body)})
        src = []
        for f in r["source"].split(";"):
            src += [float(norm(m)) for m in re.findall(r"-?\d*\.\d+", (REPO / f).read_text().replace(",", ""))]
        miss = [n for n in nums
                if not any(abs(x - float(n)) <= 0.5 * 10 ** -decimals(n) + 1e-9 for x in src)]
        tag = "ok  " if not miss else "FAIL"
        msg = f"{tag} table {r['label']}: {len(nums)} numbers, {len(miss)} without a source" + (
            f": {' '.join(miss[:12])}" if miss else "")
        print(msg)
        if miss:
            fails.append(msg)
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--claims", type=Path, default=PAPER / "repro" / "claims.tsv")
    ap.add_argument("--tables", type=Path, default=PAPER / "repro" / "tables.tsv")
    a = ap.parse_args()
    fails = check_claims(a.claims) + check_tables(a.tables)
    print(f"\n{len(fails)} failure(s)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
