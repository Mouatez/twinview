#!/usr/bin/env bash
# Generic train_xv.py queue for one device (Stage 3): each item is <views dir>|<run name>|<flags, commas for spaces>.
# xeval (CPU env, $XEVAL_FLAGS) runs after each run.
#   scripts/xv_queue.sh <gpu or ""> "<views>|v3s-jina-s0|--seed,0,--steps,1500" ...
set -uo pipefail
GPU=$1; shift
cd "$(dirname "$0")/.."
export WORK=${WORK:?set WORK to the work dir}
source scripts/env.sh >/dev/null 2>&1
export HF_HOME=${XV_HF_HOME:-${HF_HOME:-$HOME/.cache/huggingface}}
for item in "$@"; do
  IFS='|' read -r V n fl <<< "$item"
  fl="${fl//,/ }"
  echo "$(date +%T) start $n on device '$GPU': $fl"
  CUDA_VISIBLE_DEVICES=$GPU $PY src/full/train_xv.py --views "$V" --name "$n" $fl > "$WORK/logs/xv-$n.log" 2>&1
  out=$(tail -n1 "$WORK/logs/xv-$n.log")
  echo "$(date +%T) done $n: $out"
  if [[ -d $out ]]; then
    nix-shell nix/cpu.nix --run "python -I src/full/xeval.py $out ${XEVAL_FLAGS:-}" > "$WORK/logs/xv-$n.xeval.log" 2>&1
    echo "$(date +%T) xeval $n: $(tail -n1 "$WORK/logs/xv-$n.xeval.log")"
  fi
done
