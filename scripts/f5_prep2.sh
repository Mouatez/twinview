#!/usr/bin/env bash
# F5 CPU preps for the GPU jobs: frozen (X0) texts of the f-scamp units, E27 attribution texts (s0: 200 samples
# and the 5 case studies; s1, s2: 200 samples).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/f5_runs.sh
c() { echo "$(date +%F' '%T) $*"; nix-shell nix/cpu.nix --run "export WORK=$W CUDA_VISIBLE_DEVICES=''; $*" 2>&1 | tail -n 3; }
c python -I src/full/xembed.py prep $X0 --units $W/data/full/set_scamp.json --name frozen-set_scamp --jobs 24
c python -I src/full/explain/attrib.py prep $RS --n 200
c python -I src/full/explain/attrib.py prep $RS --cases xeval-2
c python -I src/full/explain/attrib.py prep $W/runs/${SRAND[1]} --n 200
c python -I src/full/explain/attrib.py prep $W/runs/${SRAND[2]} --n 200
echo "$(date +%F' '%T) prep2 done"
