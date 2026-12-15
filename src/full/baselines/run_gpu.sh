#!/usr/bin/env bash
# F4 GPU baselines on the GPU server: MalConv (5 seeds x f-srand, f-scamp) on one free GPU.
# Start only when nvidia-smi shows the GPU free (no queue job on it).
#   GPU=7 nohup bash src/full/baselines/run_gpu.sh > $W/logs/f45/bl_gpu.log 2>&1 &
# MalConv needs about 1 GB of GPU memory (batch 64 x 128 KiB).
set -uo pipefail
W=${W:-${WORK:?set WORK to the work dir}}
GPU=${GPU:?set GPU=<free gpu index>}
SEEDS=${SEEDS:-"0 1 2 3 4"}
cd "$W/code"
export WORK=$W
source scripts/env.sh >/dev/null 2>&1
export WORK=$W
mkdir -p "$W/logs/f45/bl"
for s in $SEEDS; do
  for sp in srand:2026-12-05-2116-xv-views-f-srand scamp:2026-12-05-2118-xv-views-f-scamp; do
    n=f-${sp%%:*}-malconv-s$s
    CUDA_VISIBLE_DEVICES=$GPU $PY -I src/full/baselines/cnn.py --views "$W/runs/${sp#*:}" --name "$n" --model malconv \
      --seed "$s" --epochs 6 > "$W/logs/f45/bl/$n.log" 2>&1
    echo "$(date +%T) done $n rc=$?"
  done
done
