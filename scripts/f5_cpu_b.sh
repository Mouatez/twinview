#!/usr/bin/env bash
# F5 CPU stage B: E14 again after the iotmal VT fix of xeval.py (--only --vt-bins) on the 10 main runs.
#   scripts/f5_cpu_b.sh   (on the GPU server, from $W/code; logs in $W/logs/f5/b/)
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/f5_runs.sh
P=${P:-5}
mkdir -p "$W/logs/f5/b"
one() {
  local r=$1
  nix-shell nix/cpu.nix --run "export WORK=$W CUDA_VISIBLE_DEVICES=''; python -I src/full/xeval.py $W/runs/$r --only --vt-bins" \
    > "$W/logs/f5/b/e14-$r.log" 2>&1
  echo "$(date +%F' '%T) done e14 $r rc=$? $(tail -n1 "$W/logs/f5/b/e14-$r.log")"
}
export -f one; export W
printf '%s\n' "${SRAND[@]}" "${SCAMP[@]}" | xargs -P "$P" -I{} bash -c 'one "$1"' _ {}
echo "$(date +%F' '%T) stage B done"
