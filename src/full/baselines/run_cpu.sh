#!/usr/bin/env bash
# F4 CPU baseline queue on the GPU server (E24, E25): trees (5 seeds x f-srand, f-scamp; tool columns dropped, then all
# columns), handcrafted CCA (5 seeds) + xeval on each CCA run. P parallel jobs, T threads each (P x T <= 48).
#   cd $W/code && nohup bash src/full/baselines/run_cpu.sh > $W/logs/f45/bl_cpu.log 2>&1 &
# Each job writes its own run dir (WORK/runs/<date>-bl-<name>/) and a log in $W/logs/f45/bl/.
set -uo pipefail
W=${W:-${WORK:?set WORK to the work dir}}
P=${P:-3}
T=${T:-16}
SEEDS=${SEEDS:-"0 1 2 3 4"}
cd "$W/code"
mkdir -p "$W/logs/f45/bl"
declare -A V=([f-srand]=$W/runs/2026-12-05-2116-xv-views-f-srand [f-scamp]=$W/runs/2026-12-05-2118-xv-views-f-scamp)
jobs_list() {
  for s in $SEEDS; do
    for sp in f-srand f-scamp; do
      echo "trees ${V[$sp]} $sp-trees-notool-s$s --seed $s --drop tool"
      echo "cca ${V[$sp]} $sp-cca-hc-s$s --seed $s --source hc --drop tool"
    done
  done
  for s in $SEEDS; do
    for sp in f-srand f-scamp; do
      echo "trees ${V[$sp]} $sp-trees-all-s$s --seed $s"
    done
  done
}
run_one() {
  local kind=$1 views=$2 name=$3; shift 3
  local log=$W/logs/f45/bl/$name.log
  if [[ $kind == trees ]]; then
    nix-shell nix/cpu.nix --run "WORK=$W OMP_NUM_THREADS=8 python -I src/full/baselines/trees.py --views $views --name $name --jobs $T $*" > "$log" 2>&1
  else
    nix-shell nix/cpu.nix --run "WORK=$W OMP_NUM_THREADS=8 python -I src/full/baselines/cca.py --views $views --name $name $*" > "$log" 2>&1
    local run; run=$(tail -1 "$log")
    [[ -d $run ]] && nix-shell nix/cpu.nix --run "WORK=$W python -I src/full/xeval.py $run --jobs $T" >> "$log" 2>&1
  fi
  echo "$(date +%T) done $name rc=$?"
}
export -f run_one
export W T
jobs_list | xargs -P "$P" -L 1 bash -c 'run_one "$@"' _
echo "$(date +%T) all done"
