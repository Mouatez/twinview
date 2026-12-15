#!/usr/bin/env bash
# E31 orchestration on the GPU server. Waits for the E30 GPU work to drain, then runs the adaptive attacks, the network
# attack, the problem-space check and the mitigation, on the free GPUs. New queue e31; the F1-F3 pool and
# the E30 workers are not touched. Run from the synced code dir:  nohup bash scripts/e31_run.sh > logs/e31/run.out 2>&1 &
set -uo pipefail
W=${WORK:?set WORK to the work dir}
cd $W/code
export WORK=$W STUDY_ATOMS=$W/data/full/atoms_full
mkdir -p $W/logs/e31
Q=$W/queue/e31.txt
SPEC=docs/full/spec_v1.json
GPUS="${E31_GPUS:-0 1 2 3 4 6 7}"   # E31_GPUS: subset when E30 still holds GPUs
PY_RUN() { source scripts/env.sh >/dev/null 2>&1; export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}; }
srun() { ls -d $W/runs/*-xv-f-srand-jv3-s$1 2>/dev/null | head -1; }

if [[ -z "${E31_NOWAIT:-}" ]]; then   # E31_NOWAIT=1: start at once on E31_GPUS, leave the E30 workers alone
echo "$(date +%T) wait for E30 GPU work to drain"
Q0=$W/queue/e30.txt
while :; do
  n=$(ps -eo args | grep -E "train_xv.*e30-|reembed.py --.*e30-" | grep -v grep | wc -l)
  d=$(grep -cv '^\s*$' $Q0 2>/dev/null || echo 0)
  [[ $n -eq 0 && $d -eq 0 ]] && break
  sleep 120
done
echo "$(date +%T) E30 GPU work done; starting E31"
# retire the idle E30 workers (chain has exited; no more E30 jobs will be queued)
rm -f $Q0.open
pkill -f "e30_pool.sh worker .*queue/e30.txt" 2>/dev/null || true
sleep 5
else
  echo "$(date +%T) E31_NOWAIT: start now on GPUs $GPUS (E30 keeps its own workers)"
fi

# ---- CPU prep (mitigation views, A4 prep, problem-space prep) ----
S0=$(srun 0)
if [[ ! -d $(ls -d $W/runs/*-xv-views-f-srand-mit 2>/dev/null|head -1) ]]; then
  nix-shell nix/cpu.nix --run "python -I src/full/xv_views.py --spec $SPEC --name f-srand-mit --k 4 --jobs 32 \
    --train-only msrc --dsmall $W/data/full/set_srand.json --split $W/data/build/splits/s-rand-v2.json \
    --groups $W/data/build/splits/s-rand-v2.json --inject 0.5 --inject-pool $S0/adv-prep/cand_static.json" \
    > $W/logs/e31/mit-views.log 2>&1
fi
MITV=$(tail -n1 $W/logs/e31/mit-views.log)
for s in 0 1 2; do
  SR=$(srun $s)
  nix-shell nix/cpu.nix --run "python -I src/full/adv/netattack.py prep $SR --prep $SR/adv-prep --limit 500" \
    > $W/logs/e31/a4prep-s$s.log 2>&1 &
done
P0=$(srun 0)
nix-shell nix/cpu.nix --run "python -I src/full/adv/problem_space.py prep $P0 --prep $P0/adv-prep --n 200 --k 16" \
  > $W/logs/e31/problem-prep.log 2>&1 &
wait
echo "$(date +%T) CPU prep done; mit views $MITV"

# ---- GPU phase 1: attacks, A4, mitigation training ----
: > $Q; touch $Q.open
for g in $GPUS; do nohup scripts/e30_pool.sh worker $g $Q >/dev/null 2>&1 & done
for s in 0 1 2; do
  SR=$(srun $s)
  for atk in A0 A1 A2 A3 Ar; do
    scripts/e30_pool.sh add $Q "cmd||e31-a-$atk-s$s|src/full/adv/attack.py,run,$SR,--prep,$SR/adv-prep,--spec,$SPEC,--attack,$atk,--budget,64,--cand,48|none"
  done
  scripts/e30_pool.sh add $Q "cmd||e31-a4-s$s|src/full/adv/netattack.py,run,$SR,--a4,$SR/adv-A4,--spec,$SPEC|none"
done
scripts/e30_pool.sh add $Q "cmd||e31-problem|src/full/adv/problem_space.py,score,$P0,--pr,$P0/adv-problem,--spec,$SPEC|none"
MF="--steps,1500,--eval-every,100,--patience,5"
for s in 0 1 2; do scripts/e30_pool.sh add $Q "train|$MITV|f-srand-mit-jv3-s$s|--seed,$s,$MF|full"; done

echo "$(date +%T) phase 1 queued; wait mitigation training"
until for s in 0 1 2; do grep -q " done f-srand-mit-jv3-s$s: " $Q.log 2>/dev/null || exit 1; done; do sleep 120; done
# ---- GPU phase 2: mitigation attacks ----
for s in 0 1 2; do
  MR=$(grep -m1 " done f-srand-mit-jv3-s$s: " $Q.log | sed 's/.*: //')
  nix-shell nix/cpu.nix --run "python -I src/full/adv/attack.py prep $MR --spec $SPEC --n 500 --seed 0" \
    > $W/logs/e31/mit-advprep-s$s.log 2>&1
  for atk in A1 A2 A3; do
    scripts/e30_pool.sh add $Q "cmd||e31-mit-$atk-s$s|src/full/adv/attack.py,run,$MR,--prep,$MR/adv-prep,--spec,$SPEC,--attack,$atk,--budget,64,--cand,48|none"
  done
done
rm -f $Q.open
echo "$(date +%T) phase 2 queued; wait drain"
while :; do
  n=$(ps -eo args | grep -E "worker $W/queue/e31.txt" | grep -v grep | wc -l)
  d=$(grep -cv '^\s*$' $Q 2>/dev/null || echo 0)
  [[ $n -eq 0 && $d -eq 0 ]] && break
  sleep 120
done

# ---- transfer (black-box) and aggregation ----
PY_RUN
for s in 0 1 2; do
  SR=$(srun $s)
  others=$(for o in 0 1 2; do [[ $o != $s ]] && srun $o; done | paste -sd,)
  for atk in A1 A3; do
    CUDA_VISIBLE_DEVICES=0 $PY -I src/full/adv/transfer.py --source $SR/adv-$atk --runs $others --spec $SPEC \
      > $W/logs/e31/transfer-$atk-s$s.log 2>&1
  done
done
nix-shell nix/cpu.nix --run "python -I src/full/adv/agg.py --runs-dir $W/runs --prefix xv-f-srand-jv3 --seeds 0,1,2 \
  --mit-prefix xv-f-srand-mit-jv3 --problem $P0/adv-problem/metrics.json --out docs/full/full/e31.json"
echo "$(date +%T) E31 done"

# build the E31 paper items (F17 ASR, T11 attack) and the add-on release
nix-shell nix/paper.nix --run "python -I src/full/paper/make_all.py --only f17_asr,t11_attack" || true
bash scripts/e31_release.sh > $W/logs/e31/release.out 2>&1 || echo "release step failed (run manually)"
echo "$(date +%T) E31 finalize done"
