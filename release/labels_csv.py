"""Write the public label table from the build manifest (one row per unit, selected columns).

    python3 -I release/labels_csv.py <manifest.csv> <labels.csv>
"""
import csv
import sys
from pathlib import Path

COLS = [("id", "id"), ("corpus", "corpus"), ("label", "label"), ("sha256", "sha256"), ("md5", "md5"),
        ("isa", "isa"), ("family", "family"), ("family_source", "family_source"), ("vt_known", "vt_known"),
        ("vt_first_submission_date", "first_submission_date"), ("vt_malicious", "vt_malicious"),
        ("vt_threat_label", "vt_threat_label")]


def main(src, dst):
    csv.field_size_limit(1 << 30)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(src, newline="") as fi, open(dst, "w", newline="") as fo:
        w = csv.writer(fo, lineterminator="\n")
        w.writerow([c for c, _ in COLS])
        for r in csv.DictReader(fi):
            row = {c: r.get(s, "") for c, s in COLS}
            if not row["family"]:
                row["family_source"] = ""  # no family, so no source
            w.writerow([row[c] for c, _ in COLS])
            n += 1
    print(f"{dst}: {n} rows")


if __name__ == "__main__":
    main(*sys.argv[1:3])
