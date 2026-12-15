#!/usr/bin/env bash
# F5 E27 on the CPU (no free GPU): attrib.py run --cpu on an explain prep dir, THR threads; never touches a GPU.
# Marks the matching GPU job of scripts/f5_gpu.sh as done, so the GPU driver skips it.
#   scripts/f5_attrib_cpu.sh <run name> [explain dir name]
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/f5_runs.sh
r=$1 ex=${2:-explain} THR=${THR:-16}
L=$W/logs/f5/gpu; mkdir -p "$L"
n=attrib-$r; [[ $ex == explain-cases* ]] && n=attrib-cases-$r
touch "$L/$n.done"; echo "CPU run: logs/f5/attrib_cpu_$r-$ex.log" > "$L/$n.note"
export WORK=$W; source scripts/env.sh >/dev/null 2>&1
export WORK=$W HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR
$PY -I src/full/explain/attrib.py run "$W/runs/$r/$ex" --ig-steps 32 --cpu > "$W/logs/f5/attrib_cpu_$r-$ex.log" 2>&1
echo "$(date +%F' '%T) attrib $r $ex rc=$?"
