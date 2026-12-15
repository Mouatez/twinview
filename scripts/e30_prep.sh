#!/usr/bin/env bash
# E30 prep on the GPU server (CPU env): unit set per training cut (stage3_set.py, iotfw parts of S-rand v2), H0, views.
#   scripts/e30_prep.sh            all cuts of docs/full/e30_windows.json
# Output: data/full/set_e30-cut-<cut>.json, data/full/h0_sets_e30.json, runs/<ts>-xv-views-e30-cut-<cut>,
# logs/e30/views.out (one line per cut: "<time> <cut> <views dir>").
set -euo pipefail
W=${WORK:?set WORK to the work dir}
cd $W/code
export WORK=$W STUDY_ATOMS=$W/data/full/atoms_full CUDA_VISIBLE_DEVICES=""
mkdir -p $W/logs/e30
CUTS=$(python3 -c "import json;print(' '.join(c['cut'] for c in json.load(open('docs/full/e30_windows.json'))['cuts']))")
SETS=()
for c in $CUTS; do
  s=$W/data/full/set_e30-cut-$c.json
  [[ -e $s ]] || nix-shell nix/cpu.nix --run "python -I src/full/stage3_set.py --split e30-cut-$c --fw 14000 --mal 14000 \
    --fw-eval 3000 --mal-eval 3000 --mal-fill --fw-from $W/data/full/set_srand.json --out $s" > $W/logs/e30/set-$c.log 2>&1
  SETS+=("$s")
done
if [[ ! -e $W/data/full/h0_sets_e30.json ]]; then
  nix-shell nix/cpu.nix --run "python -I src/full/h0_sets.py ${SETS[*]} --jobs 48 --out $W/data/full/h0_sets_e30.json" \
    > $W/logs/e30/h0_sets.log 2>&1 || { echo "H0 FAIL"; tail -n3 $W/logs/e30/h0_sets.log; exit 1; }
fi
tail -n1 $W/logs/e30/h0_sets.log
for c in $CUTS; do
  grep -q " $c " $W/logs/e30/views.out 2>/dev/null && continue
  nix-shell nix/cpu.nix --run "python -I src/full/xv_views.py --spec docs/full/spec_v1.json --name e30-cut-$c --k 4 --jobs 32 \
    --train-only msrc --dsmall $W/data/full/set_e30-cut-$c.json" > $W/logs/e30/views-$c.log 2>&1
  echo "$(date +%T) $c $(tail -n1 $W/logs/e30/views-$c.log)" | tee -a $W/logs/e30/views.out
done
