#!/usr/bin/env bash
# Build the three local release folders (no upload). Steps in order; each one writes only below $OUT.
#   PATTERNS=<private pattern file> WORK_SRC=<original work dir> REL2=<release-v2 dir> ADDON=<E30-E32 add-on dir> FIGDATA=<figure-data dir> \
#   RAWMETA=<dir with input SHA256SUMS and pcaponly/SHA256SUMS.pcaps> \
#   OUT=<output root> [OVERRIDE=<dir of re-saved pickles>] [COMPARE=<compare.md of a second-host rebuild>] \
#   bash release/build_release.sh
# Output: $OUT/hf-twinview-iot-malware/, $OUT/hf-twinview-lora/ and the leak gate report $OUT/leak_gate_report.md.
# The code folder (this repository) is made by hand from `git archive` (see release/README.md).
set -euo pipefail
: "${PATTERNS:?}" "${REL2:?}" "${ADDON:?}" "${FIGDATA:?}" "${WORK_SRC:?}" "${RAWMETA:?}" "${OUT:?}"
REL=$(cd "$(dirname "$0")" && pwd)
D=$OUT/hf-twinview-iot-malware
M=$D/metadata
ST="python3 -I $REL/stage_tree.py --patterns $PATTERNS --jobs 12"
OV=${OVERRIDE:+--override $OVERRIDE}

# 1. Experiment outputs: one sanitized tar.zst per group, runs_index.csv.
python3 -I "$REL/pack_outputs.py" --patterns "$PATTERNS" --release-v2 "$REL2" --addon "$ADDON" --out "$D" --jobs 6 $OV
mv "$D/pack_report.json" "$OUT/pack_report.json"

# 2. Figure inputs and expected outputs (public names of the sub dirs).
$ST --src "$FIGDATA" --dst "$D/figure-inputs"
python3 -I "$REL/make_sums.py" "$D/figure-inputs" --manifest MANIFEST.json
# Expected outputs = the versions in the paper (this repository): paper/figs and paper/shared/*.
E=$D/expected-figures; P=$REL/../paper
mkdir -p "$E"/{figs,shared-figs,shared-tables,shared-data,shared-extra}
( cd "$P/figs" && cp -p g*.json g*.pdf g*.png g*.csv f3_recall.* f7_early_fewshot.* f13_vtunk.* "$E/figs/" )
for d in figs tables data extra; do cp -p "$P/shared/$d"/* "$E/shared-$d/"; done
# compare.md of a second-host rebuild (REPRODUCE.md §2); then replace its local paths and add the host note.
[ -n "${COMPARE:-}" ] && $ST --src "$COMPARE" --dst "$E/compare_second_host.md"
python3 -I "$REL/make_sums.py" "$D/expected-figures"

# 3. Metadata.
$ST --src "$REL2/data/build/splits" --dst "$M/splits"
$ST --src "$REL2/data/build" --dst "$M/manifest" --exclude 'splits/*'
$ST --src "$REL2/data/full" --dst "$M/unit-sets" --exclude 'atoms_full/*' --exclude 'baselines/*'
$ST --src "$REL2/data/full/atoms_full" --dst "$M/texts"
$ST --src "$REL2/data/full/baselines" --dst "$M/features/baselines"
$ST --src "$REL2/spec" --dst "$M/spec"
$ST --src "$REL2/env" --dst "$M/env"
$ST --src "$REL2/MANIFEST.json" --dst "$M/release-manifests/release-v2-MANIFEST.json"
$ST --src "$ADDON/MANIFEST.json" --dst "$M/release-manifests/addon-e30-e32-MANIFEST.json"
$ST --src "$RAWMETA/SHA256SUMS" --dst "$M/inputs/SHA256SUMS"
$ST --src "$RAWMETA/pcaponly/SHA256SUMS.pcaps" --dst "$M/inputs/SHA256SUMS.pcaps"
T=$(mktemp -d)
$ST --src "$REL2/data/features" --dst "$T"
for d in static network; do
  tar --sort=name --owner=0 --group=0 --numeric-owner --mode='a-x,a+rX,u+w,go-w' --mtime='2026-12-09 00:00:00' \
    -C "$T" -cf - "$d" | zstd -q -9 -T8 -f -o "$M/features/$d.tar.zst"
done
rm -rf "$T"
python3 -I "$REL/labels_csv.py" "$M/manifest/manifest.csv" "$M/labels/labels.csv"
mkdir -p "$M/tokenizer" && cp "$WORK_SRC/hf/jina_tokenizer.json" "$M/tokenizer/"  # plus its README.md (license note)

# 4. Model repo.
python3 -I "$REL/stage_models.py" --patterns "$PATTERNS" --release-v2 "$REL2" --addon "$ADDON" --out "$OUT/hf-twinview-lora" $OV

# 5. File lists and modes (READMEs are written by hand before this step).
chmod -R a-x,a+rX "$D" "$OUT/hf-twinview-lora"
python3 -I "$REL/make_sums.py" "$OUT/hf-twinview-lora"
python3 -I "$REL/repo_manifest.py" "$D"

# 6. Leak gate over the three folders.
python3 -I "$REL/leak_gate.py" --patterns "$PATTERNS" --allow "$REL/leak_allow.txt" --out "$OUT/leak_gate_report.md" \
  --jobs 12 --exec-ok "$REL/.." "$REL/.." "$D" "$OUT/hf-twinview-lora"
