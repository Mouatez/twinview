"""Figure-data bundle: trace the files that the paper generators read, pack them, scan them, compare rebuilds.

  trace  (in the drivers)  make_tops.py / make_all.py --trace <file.json>: per item, every regular file read under
         WORK or the repo (sha256, size) and every path probe under WORK (exists, is_file, is_dir, glob, iterdir).
  pack     python -I src/full/paper/figdata.py pack --trace t1.json [--trace t2.json] --dest <bundle>
         links (or copies) the traced WORK files and probed paths to <bundle>/<rel path> (WORK=<bundle> works),
         writes <bundle>/MANIFEST.json and <bundle>/SHA256SUMS, then replays every probe on the bundle.
  scan     python -I src/full/paper/figdata.py scan --dest <bundle>   magic-byte scan (ELF, pcap, pcapng, zip members)
  compare  python -I src/full/paper/figdata.py compare --got <PAPER_OUT> --exp-figs <dir> ... --out <file.md>

No sample is read or run. The generators read only run dirs and aggregates.
"""
from __future__ import annotations

import argparse
import contextlib
import glob as _glob
import gzip
import hashlib
import json
import os
import pathlib
import shutil
import sys
import threading
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SKIP_REPO = ("src/", ".git/")
_tl = threading.local()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Tracer:
    """Audit-hook tracer. Use `with tracer.item(name): ...` around each generator; `tracer.write(file)` at the end."""

    def __init__(self, work: Path):
        self.work = os.path.abspath(str(work))
        self.repo = str(REPO)
        self.cur: str | None = None
        self.reads: dict[str, set] = {}
        self.probes: dict[str, list] = {}
        sys.addaudithook(self._hook)
        self._patch()

    # ------------------------------------------------------------ classification
    def _where(self, p) -> tuple[str, str] | None:
        if isinstance(p, int):
            return None
        if isinstance(p, bytes):
            p = os.fsdecode(p)
        p = os.path.abspath(os.fspath(p))
        if p == self.work or p.startswith(self.work + "/"):
            return "work", os.path.relpath(p, self.work)
        if p.startswith(self.repo + "/"):
            r = os.path.relpath(p, self.repo)
            if r.startswith(SKIP_REPO) or r.endswith(".pyc") or "__pycache__" in r:
                return None
            return "repo", r
        return None

    def _hook(self, event, args):
        if event != "open" or self.cur is None or getattr(_tl, "busy", False):
            return
        path, mode, flags = args
        if mode is not None:
            if any(c in mode for c in "wax+"):
                return
        elif flags is not None and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            return
        _tl.busy = True
        try:
            w = self._where(path)
            if w and (w[0] == "repo" or os.path.isfile(os.path.join(self.work, w[1]))):
                self.reads.setdefault(self.cur, set()).add(w)
        except Exception:  # noqa: BLE001
            pass
        finally:
            _tl.busy = False

    # ------------------------------------------------------------ path probes
    def _probe(self, kind, path, arg, res):
        if self.cur is None:
            return
        w = self._where(path)
        if not w or w[0] != "work":
            return
        if kind in ("glob", "rglob", "iterdir", "listdir", "globmod"):
            base = os.path.abspath(os.fspath(path))
            res = sorted(os.path.relpath(os.path.abspath(os.fspath(x)), base) for x in res)
        self.probes.setdefault(self.cur, []).append([kind, w[1], arg, res])

    def _patch(self):
        tr = self

        def wrap(owner, name, kind, listy=False, glb=False):
            orig = getattr(owner, name)

            def f(*a, **k):
                if getattr(_tl, "busy", False):
                    return orig(*a, **k)
                _tl.busy = True
                try:
                    r = orig(*a, **k)
                    if listy:
                        r = list(r)
                    if glb:  # glob.glob(pattern): base = WORK, result paths are absolute
                        tr._probe(kind, tr.work, a[0], [x for x in r if tr._where(x)])
                    else:
                        path = a[0] if a else k.get("path", ".")
                        tr._probe(kind, path, (a[1] if len(a) > 1 else k.get("pattern")) if kind in ("glob", "rglob")
                                  else None, r)
                finally:
                    _tl.busy = False
                return iter(r) if listy and kind != "listdir" else r
            setattr(owner, name, f)

        for n in ("exists", "is_file", "is_dir"):
            wrap(pathlib.Path, n, n)
        wrap(pathlib.Path, "glob", "glob", listy=True)
        wrap(pathlib.Path, "rglob", "rglob", listy=True)
        wrap(pathlib.Path, "iterdir", "iterdir", listy=True)
        wrap(os.path, "exists", "exists")
        wrap(os.path, "isfile", "is_file")
        wrap(os.path, "isdir", "is_dir")
        wrap(os, "listdir", "listdir", listy=True)
        wrap(_glob, "glob", "globmod", glb=True)

    # ------------------------------------------------------------ items
    @contextlib.contextmanager
    def item(self, name: str):
        for mod in list(sys.modules.values()):  # clear lru caches: each item must read its own inputs
            if getattr(mod, "__name__", "").startswith("full."):
                for v in list(vars(mod).values()):
                    if callable(getattr(v, "cache_clear", None)):
                        v.cache_clear()
        self.cur = name
        self.reads.setdefault(name, set())
        self.probes.setdefault(name, [])
        try:
            yield
        finally:
            self.cur = None

    def write(self, out: Path, status: list | None = None):
        _tl.busy = True
        cache: dict[tuple, dict] = {}

        def info(w):
            if w not in cache:
                p = Path(self.work if w[0] == "work" else self.repo) / w[1]
                cache[w] = {"where": w[0], "rel": w[1], "size": p.stat().st_size, "sha256": sha256(p)}
            return cache[w]
        doc = {"work": self.work, "repo": self.repo, "status": status or [],
               "items": {it: {"reads": [info(w) for w in sorted(self.reads[it])], "probes": self.probes.get(it, [])}
                         for it in self.reads}}
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(doc, indent=1) + "\n")
        _tl.busy = False
        print("trace", out)


# ---------------------------------------------------------------- pack
def _place(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return "kept"
    real = src.resolve(strict=True)
    try:
        os.link(real, dst)
        return "link"
    except OSError:
        shutil.copy2(real, dst)
        return "copy"


def _replay(base: Path, kind, rel, arg):
    p = base / rel
    if kind in ("exists", "is_file", "is_dir"):
        return getattr(p, kind)()
    if kind in ("glob", "rglob"):
        return sorted(os.path.relpath(str(x), str(p)) for x in getattr(p, kind)(arg))
    if kind in ("iterdir", "listdir"):
        return sorted(x.name for x in p.iterdir()) if p.is_dir() else []
    return None


def pack(traces: list[Path], dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    docs = [json.loads(Path(t).read_text()) for t in traces]
    work = Path(docs[0]["work"])
    items: dict[str, dict] = {}
    files: dict[str, dict] = {}
    dirs: set[str] = set()
    for d in docs:
        assert Path(d["work"]) == work, "all traces must use the same WORK"
        for it, v in d["items"].items():
            e = items.setdefault(it, {"files": [], "repo": [], "probed": []})
            for r in v["reads"]:
                if r["where"] == "work":
                    e["files"].append({k: r[k] for k in ("rel", "size", "sha256")})
                    files[r["rel"]] = r
                else:
                    e["repo"].append({"rel": "repo:" + r["rel"], "size": r["size"], "sha256": r["sha256"]})
            for kind, rel, arg, res in v["probes"]:
                paths = []
                if kind in ("exists", "is_file", "is_dir") and res:
                    paths = [rel]
                elif kind in ("glob", "rglob", "iterdir", "listdir"):
                    paths = [os.path.normpath(os.path.join(rel, x)) for x in res]
                elif kind == "globmod":
                    paths = list(res)
                for q in paths:
                    p = work / q
                    if p.is_dir():
                        dirs.add(q)
                    elif p.is_file():
                        if q not in files:
                            files[q] = {"rel": q, "size": p.stat().st_size, "sha256": sha256(p)}
                            e["probed"].append(q)
    how = {"link": 0, "copy": 0, "kept": 0}
    for q in sorted(dirs):
        (dest / q).mkdir(parents=True, exist_ok=True)
    for q in sorted(files):
        how[_place(work / q, dest / q)] += 1
    # replay every probe on the bundle: same answer as on WORK
    bad = []
    for d in docs:
        for it, v in d["items"].items():
            for kind, rel, arg, res in v["probes"]:
                if kind == "globmod":
                    got = sorted(x for x in _glob.glob(str(dest / os.path.relpath(arg, str(work))))) if \
                        str(arg).startswith(str(work)) else None
                    want = sorted(str(dest / os.path.relpath(x, str(work))) for x in res)
                    if got is not None and got != want:
                        bad.append([it, kind, rel, arg])
                    continue
                if _replay(dest, kind, rel, arg) != res:
                    bad.append([it, kind, rel, arg])
    total = 0
    sums = []
    for q in sorted(files):
        f = dest / q
        h = sha256(f)
        if h != files[q]["sha256"]:
            bad.append(["sha256", q])
        sums.append(f"{h}  {q}")
        total += f.stat().st_size
    man = {"what": "data bundle for the paper figures and tables (WORK=<this dir>)",
           "source_work": "$WORK", "n_files": len(files), "n_dirs_probed": len(dirs), "bytes": total,
           "items": {it: {"files": sorted(e["files"], key=lambda r: r["rel"]),
                          "repo": sorted({r["rel"]: r for r in e["repo"]}.values(), key=lambda r: r["rel"]),
                          "probed_only": sorted(set(e["probed"]))}
                     for it, e in sorted(items.items())},
           "probe_mismatch": bad}
    for e in man["items"].values():
        e["files"] = sorted({r["rel"]: r for r in e["files"]}.values(), key=lambda r: r["rel"])
    (dest / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n")
    (dest / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(json.dumps({"files": len(files), "dirs": len(dirs), "bytes": total, "how": how, "probe_mismatch": len(bad)}))
    for b in bad[:50]:
        print("MISMATCH", b)
    return 1 if bad else 0


# ---------------------------------------------------------------- scan
PCAP = {b"\xd4\xc3\xb2\xa1", b"\xa1\xb2\xc3\xd4", b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d", b"\x0a\x0d\x0d\x0a"}


def _kind(head: bytes) -> str | None:
    if head[:4] == b"\x7fELF":
        return "ELF"
    if head[:4] in PCAP:
        return "pcap"
    return None


def scan(dest: Path) -> int:
    bad, zips, n = [], [], 0
    for f in sorted(dest.rglob("*")):
        if not f.is_file() or f.name in ("MANIFEST.json", "SHA256SUMS"):
            continue
        n += 1
        with open(f, "rb") as fh:
            head = fh.read(8)
        k = _kind(head)
        if k:
            bad.append([str(f.relative_to(dest)), k])
        if head[:2] == b"\x1f\x8b":
            with gzip.open(f, "rb") as fh:
                k = _kind(fh.read(8))
            if k:
                bad.append([str(f.relative_to(dest)), "gzip:" + k])
        if head[:4] == b"PK\x03\x04":
            with zipfile.ZipFile(f) as z:
                names = z.namelist()
                for m in names:
                    with z.open(m) as fh:
                        k = _kind(fh.read(8))
                    if k:
                        bad.append([f"{f.relative_to(dest)}:{m}", k])
            zips.append({"file": str(f.relative_to(dest)), "members": len(names),
                         "kinds": sorted({os.path.splitext(m)[1] or Path(m).name for m in names})[:12]})
    res = {"files": n, "sample_bytes": bad, "zip_files": zips}
    print(json.dumps(res, indent=1))
    return 1 if bad else 0


# ---------------------------------------------------------------- compare
IGN_KEYS = {"git", "work", "time"}


def _norm(o, roots):
    if isinstance(o, dict):
        d = {k: _norm(v, roots) for k, v in o.items() if k not in IGN_KEYS}
        if isinstance(d.get("sources"), list) and all(isinstance(x, str) for x in d["sources"]):
            d["sources"] = sorted(d["sources"])  # source order must not depend on the path layout
        return d
    if isinstance(o, list):
        return [_norm(v, roots) for v in o]
    if isinstance(o, str):
        for r, t in roots:
            if o.startswith(r):
                return "<path>" + o[len(r):].lstrip("/")
        return o
    return o


def _diff(a, b, path="", out=None):
    out = [] if out is None else out
    if type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        out.append((path, a, b))
    elif isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((f"{path}.{k}", a.get(k, "<absent>"), b.get(k, "<absent>")))
            else:
                _diff(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append((f"{path}[len]", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append((path, a, b))
    return out


def _short(v, n=80):
    s = json.dumps(v) if not isinstance(v, str) else v
    return s if len(s) <= n else s[:n] + "…"


def _png_same(a: Path, b: Path):
    import matplotlib.image as mi
    import numpy as np
    x, y = mi.imread(a), mi.imread(b)
    if x.shape != y.shape:
        return f"shape {y.shape} vs {x.shape}"
    d = np.abs(x.astype(float) - y.astype(float))
    return "identical" if d.max() == 0 else f"differ: {int((d.max(axis=-1) > 0).sum())} px, max {d.max():.3f}"


def compare(got: Path, exp_figs: list[Path], exp_tables: list[Path], names: list[str], out: Path, work_roots):
    roots = [(r, "<path>") for r in work_roots] + [(str(REPO), "")]
    lines = ["# Compare: rebuilt items vs expected", "", f"- rebuilt: `{got}`",
             "- expected: " + ", ".join(f"`{p}`" for p in exp_figs + exp_tables),
             "- JSON sidecars: keys `git`, `work`, `time` ignored; path prefixes (`$WORK`, `repo:`, "
             "local roots) normalized.", "- PNG: decoded pixels compared. PDF: not compared (creation date).", "",
             "| item | file | result |", "|---|---|---|"]
    details = []
    n_same = n_diff = 0
    for nm in names:
        for ext in ("json", "csv", "md", "png"):
            g = got / ("tables" if ext == "md" else "figs") / f"{nm}.{ext}"
            if ext in ("csv",):
                cands = [got / "figs" / f for f in sorted(os.listdir(got / "figs")) if f.startswith(nm) and
                         f.endswith(".csv")] if (got / "figs").is_dir() else []
            else:
                cands = [g]
            for g in cands:
                e = next((d / g.name for d in (exp_tables if ext == "md" else exp_figs) if (d / g.name).exists()), None)
                if e is None and not g.exists():
                    continue
                if e is None:
                    res = "no expected file"
                elif not g.exists():
                    res = "NOT REBUILT"
                elif ext == "json":
                    A = _norm(json.loads(e.read_text()), roots)
                    B = _norm(json.loads(g.read_text()), roots)
                    d = _diff(A, B)
                    res = "identical values" if not d else f"{len(d)} differences"
                    if d:
                        details.append(f"### {g.name}\n")
                        details += [f"- `{p}`: expected `{_short(x)}`, rebuilt `{_short(y)}`" for p, x, y in d[:40]]
                        if len(d) > 40:
                            details.append(f"- … {len(d) - 40} more")
                        details.append("")
                elif ext == "png":
                    res = _png_same(e, g)
                else:
                    a, b = e.read_text(), g.read_text()
                    res = "identical" if a == b else "text differs"
                    if a != b:
                        import difflib
                        details.append(f"### {g.name}\n\n```diff")
                        details += list(difflib.unified_diff(a.splitlines(), b.splitlines(), "expected", "rebuilt",
                                                             lineterm="", n=0))[:60]
                        details += ["```", ""]
                ok = res.startswith("identical")
                n_same += ok
                n_diff += not ok
                lines.append(f"| {nm} | {g.name} | {res} |")
    lines = lines[:2] + [f"Same: {n_same}. Different or missing: {n_diff}.", ""] + lines[2:]
    if details:
        lines += ["", "## Differences", ""] + details
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"same {n_same} diff {n_diff} -> {out}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pack")
    p.add_argument("--trace", action="append", required=True)
    p.add_argument("--dest", required=True)
    p = sp.add_parser("scan")
    p.add_argument("--dest", required=True)
    p = sp.add_parser("compare")
    p.add_argument("--got", required=True)
    p.add_argument("--exp-figs", action="append", default=[])
    p.add_argument("--exp-tables", action="append", default=[])
    p.add_argument("--names", required=True, help="comma list of output names (g01_forest,f3_recall,t3_main,...)")
    p.add_argument("--work-root", action="append", default=["$WORK"])
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "pack":
        sys.exit(pack([Path(t) for t in a.trace], Path(a.dest)))
    if a.cmd == "scan":
        sys.exit(scan(Path(a.dest)))
    sys.exit(compare(Path(a.got), [Path(x) for x in a.exp_figs], [Path(x) for x in a.exp_tables],
                     a.names.split(","), Path(a.out), a.work_root))


if __name__ == "__main__":
    main()
