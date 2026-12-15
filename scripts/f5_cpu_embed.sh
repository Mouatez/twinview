#!/usr/bin/env bash
# F5: embed small prep dirs on the CPU (GPU env python, --cpu), PAR jobs at once with THR threads each.
#   scripts/f5_cpu_embed.sh <prep dir> <run name> ...   (pairs)
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/f5_runs.sh
export WORK=$W
source scripts/env.sh >/dev/null 2>&1
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
THR=${THR:-12}; PAR=${PAR:-5}
export OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR CUDA_VISIBLE_DEVICES=""  # never touch a GPU
while (( $# >= 2 )); do
  p=$1 r=$2; shift 2
  while (( $(jobs -rp | wc -l) >= PAR )); do sleep 10; done
  ( a=(); [[ $(embdir "$p" "$r") != "$p" ]] && a=(--run "$W/runs/$r")
    $PY -I src/full/xembed.py embed "$p" "${a[@]}" --cpu > "$p/cpu-embed-$r.log" 2>&1
    echo "$(date +%F' '%T) embed $p $r rc=$?" ) &
done
wait
