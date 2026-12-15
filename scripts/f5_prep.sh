#!/usr/bin/env bash
# F5 inference, step 1 (CPU env): xembed prep dirs of the extra lists for the main models.
# One prep dir per spec serves all seeds (xembed.py embed <prep> --run <run>).
#   scripts/f5_prep.sh            (on the GPU server, from $W/code; log: $W/logs/f5/prep.log)
set -uo pipefail
cd "$(dirname "$0")/.."
W=${WORK:?set WORK to the work dir}
RS=$W/runs/2026-12-05-2157-xv-f-srand-jv3-s0
RC=$W/runs/2026-12-05-2159-xv-f-scamp-jv3-s0
mkdir -p "$W/logs/f5"
run() { echo "$(date +%F' '%T) prep $*"; nix-shell nix/cpu.nix --run "python -I src/full/xembed.py prep $* --jobs ${JOBS:-24}" 2>&1 | tail -n 3; }
run "$RS" --units $W/data/full/extra/msrc_evalparts_srand.json
run "$RC" --units $W/data/full/extra/msrc_evalparts_scamp.json
for l in mollvm iotmal_seen_2122 iotmal_unseen iotobf iotmalx_pairs iotfw_pool; do
  run "$RS" --units $W/data/full/extra/$l.json --views static
done
echo "$(date +%F' '%T) prep all done"
