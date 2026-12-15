#!/usr/bin/env bash
# E32 defences on the GPU server (static only; no sample is executed). Run from the synced code dir after defend.py prep:
#   nohup env WORK=$WORK bash scripts/e32_run.sh > $W/logs/e32/run.out 2>&1 &
# Stage 1 (GPU pool, queue e32): item embeddings (6 encoders: S-rand s0-2 + mitigation s0-2), D2 run dirs (s0-2).
# Stage 2 (CPU): D1 fit, clean eval of the base / mitigation / D2 runs, D1+D2; monotonicity test (GPU pool).
# Stage 3 (GPU pool): adaptive A1, A2, A3, Ar against D1, D2, D1+D2 (S-rand s0-2) and D1 (mitigation s0-2).
# Waits test output files (no pgrep of own names, no exit inside a loop condition). New dirs only.
set -uo pipefail
W=${WORK:?set WORK to the work dir}
cd "$W/code"
export WORK=$W STUDY_ATOMS=$W/data/full/atoms_full
Q=$W/queue/e32.txt
L=$W/logs/e32
SPEC=docs/full/spec_v1.json
GPUS=${E32_GPUS:-3 4 6 7}           # GPUs 0-2 join when the D1g jobs end (E32_LATE_GPUS)
LATE=${E32_LATE_GPUS:-0 1 2}
mkdir -p "$L"
say() { echo "$(date +%T) $*"; }
srun() { ls -d "$W"/runs/*-xv-f-srand-jv3-s$1 | head -1; }
mrun() { ls -d "$W"/runs/*-xv-f-srand-mit-jv3-s$1 | head -1; }
d2run() { ls -d "$W"/runs/*-xv-e32-d2-f-srand-jv3-s$1 2>/dev/null | tail -1; }
cpu() { nix-shell nix/cpu.nix --run "python -I $*"; }
have() { ls $1 >/dev/null 2>&1; }
waitall() { while :; do local ok=1 f; for f in "$@"; do have "$f" || ok=0; done; [[ $ok == 1 ]] && return 0; sleep 60; done; }
add() { scripts/e30_pool.sh add "$Q" "$@"; }

: > "$Q"; touch "$Q.open"
for g in $GPUS; do nohup scripts/e30_pool.sh worker "$g" "$Q" > /dev/null 2>&1 & done
# late GPUs: GPU g runs the D1g job of seed g (started by hand); its worker starts when def-d1g of seed g exists
( for g in $LATE; do
    waitall "$(srun $g)/def-d1g*/metrics.json"
    nohup scripts/e30_pool.sh worker "$g" "$Q" > /dev/null 2>&1 &
    say "late worker on gpu $g"
  done ) &

say "stage 1: item embeddings + D2 runs"
for s in 0 1 2; do
  add "cmd||e32-emb-s$s|src/full/adv/defend.py,embed,$(srun $s)|none" \
      "cmd||e32-emb-mit-s$s|src/full/adv/defend.py,embed,$(mrun $s)|none"
  [[ -n $(d2run $s) ]] || add "cmd||e32-d2-s$s|src/full/adv/defend.py,d2embed,$(srun $s)|none"
done
for s in 0 1 2; do
  waitall "$(srun $s)/def-items*/item_emb.npy" "$(mrun $s)/def-items*/item_emb.npy"
  while [[ -z $(d2run $s) ]] || ! have "$(d2run $s)/done.json"; do sleep 60; done
done
say "stage 2: D1 fit, clean eval, D1+D2"
for grp in srun mrun; do   # D1 fits in two groups of 3 (about 4 GB each)
  pids=()   # wait only for these jobs (the pool workers are background children too)
  for s in 0 1 2; do
    R=$($grp $s)
    cpu src/full/adv/defend.py d1 $R > "$L/d1-$(basename $R).log" 2>&1 & pids+=($!)
    cpu src/full/adv/defend.py eval $R > "$L/eval-$(basename $R).log" 2>&1 & pids+=($!)
    if [[ $grp == srun ]]; then cpu src/full/adv/defend.py eval $(d2run $s) > "$L/eval-d2-s$s.log" 2>&1 & pids+=($!); fi
  done
  wait "${pids[@]}"
done
for s in 0 1 2; do
  cpu src/full/adv/defend.py combo $(srun $s) --d2run $(d2run $s) > "$L/combo-s$s.log" 2>&1
done
add "cmd||e32-mono-s0|src/full/adv/defend.py,mono,$(srun 0),--prep,$(srun 0)/adv-prep,--n,200,--steps,32|none"
say "stage 3: adaptive attacks"
AF="--budget,256,--cand,16,--limit,120"
for atk in A1 A3 A2 Ar; do
  for s in 0 1 2; do
    SR=$(srun $s); MR=$(mrun $s)
    for def in d2 d1d2 d1; do
      add "cmd||e32-$def-$atk-s$s|src/full/adv/attack.py,run,$SR,--prep,$SR/adv-prep,--spec,$SPEC,--attack,$atk,$AF,--defence,$def,--out,$SR/adv-e32-$def-$atk|none"
    done
    add "cmd||e32-mitd1-$atk-s$s|src/full/adv/attack.py,run,$MR,--prep,$MR/adv-prep,--spec,$SPEC,--attack,$atk,$AF,--defence,d1,--out,$MR/adv-e32-d1-$atk|none"
  done
done
rm -f "$Q.open"   # workers exit when the queue is empty
want=()
for s in 0 1 2; do for atk in A1 A2 A3 Ar; do
  for def in d1 d2 d1d2; do want+=("$(srun $s)/adv-e32-$def-$atk/metrics.json"); done
  want+=("$(mrun $s)/adv-e32-d1-$atk/metrics.json")
done; done
# drain: every expected output, or no worker left (a FAIL leaves a file missing; the log has the reason)
while :; do
  ok=1; for f in "${want[@]}"; do have "$f" || ok=0; done
  [[ $ok == 1 ]] && break
  n=$(ps -eo args | grep -c "[e]30_pool.sh worker .*queue/e32.txt")
  [[ $n == 0 ]] && { say "no worker left; missing outputs:"; for f in "${want[@]}"; do have "$f" || echo "  $f"; done; break; }
  sleep 120
done
say "E32 attacks done"
