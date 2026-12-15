"""Reproducibility check of xeval test passes: compare the first test pass (<run>/xeval) with a later test pass.

    python -I src/full/xcmp.py <run dir> [<run dir> ...]
    python -I src/full/xcmp.py --pair <metrics.json or dir> <metrics.json or dir>   (two passes, any dirs)

The later pass is the newest xeval* dir whose config has eval_on = test (val-only passes are skipped). Only the
keys that both metrics.json files have are compared (a newer xeval can add tasks); the values must be identical.
Prints one JSON line per run: identical, number of common leaf values, the differing paths (first 20), and the
keys that only one pass has. Exit code 1 when a run differs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, path + (str(k),))
    else:
        yield "/".join(path), x


def is_test(d: Path) -> bool:
    try:
        return json.load(open(d / "config.json"))["args"].get("eval_on", "test") == "test"
    except (OSError, ValueError, KeyError):
        return True


def compare(pa, pb, tol: float = 1e-9) -> dict:
    """Compare two metrics.json files (or dirs with one) on their common leaf values. Numbers that differ by at
    most tol count as 'close' (reported apart); the values must be identical for 'identical'."""
    pa, pb = (Path(p) / "metrics.json" if Path(p).is_dir() else Path(p) for p in (pa, pb))
    a = dict(leaves(json.load(open(pa))))
    b = dict(leaves(json.load(open(pb))))
    common = sorted(set(a) & set(b))
    diff = [k for k in common if a[k] != b[k]]
    num = [k for k in diff if isinstance(a[k], (int, float)) and isinstance(b[k], (int, float))
           and not isinstance(a[k], bool)]
    dmax = max((abs(a[k] - b[k]) for k in num), default=0.0)
    return {"a": str(pa), "b": str(pb), "identical": not diff, "n_common": len(common), "n_diff": len(diff),
            "n_diff_num": len(num), "max_abs_diff": dmax, "n_close": sum(abs(a[k] - b[k]) <= tol for k in num),
            "diff": diff[:20], "only_a": len(set(a) - set(b)), "only_b": len(set(b) - set(a))}


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--pair":
        r = compare(sys.argv[2], sys.argv[3])
        print(json.dumps(r))
        sys.exit(0 if r["identical"] else 1)
    bad = 0
    for run in map(Path, sys.argv[1:]):
        first = run / "xeval"
        later = [d for d in run.glob("xeval-*") if (d / "metrics.json").exists() and is_test(d)]
        if not (first / "metrics.json").exists() or not later:
            print(json.dumps({"run": str(run), "status": "no pair"}))
            continue
        last = max(later, key=lambda d: int(d.name.split("-")[1]))
        a = dict(leaves(json.load(open(first / "metrics.json"))))
        b = dict(leaves(json.load(open(last / "metrics.json"))))
        common = sorted(set(a) & set(b))
        diff = [k for k in common if a[k] != b[k]]
        bad += bool(diff)
        print(json.dumps({"run": run.name, "first": first.name, "rerun": last.name, "identical": not diff,
                          "n_common": len(common), "diff": diff[:20], "n_diff": len(diff),
                          "only_first": len(set(a) - set(b)), "only_rerun": len(set(b) - set(a))}))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
