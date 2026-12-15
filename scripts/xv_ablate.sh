#!/usr/bin/env bash
# Stage 2 ablations X1-X6 (plan Stage 2), 1 seed, as GPU queues. Each run then gets xeval (CPU env).
#   WORK=$WORK scripts/xv_ablate.sh <views dir> <gpu> <id> [<id> ...]
# ids: x1 x2 x3 x4ss x4pp x5 x6. Start one queue per GPU, detached:
#   setsid nohup scripts/xv_ablate.sh $V 6 x1 x2 x3 x4ss > ../logs/xv-ablate-g6.log 2>&1 < /dev/null &
set -uo pipefail
V=$1; GPU=$2; shift 2
cd "$(dirname "$0")/.."
export WORK=${WORK:?set WORK to the work dir}
source scripts/env.sh >/dev/null 2>&1
export HF_HOME=${XV_HF_HOME:-${HF_HOME:-$HOME/.cache/huggingface}}
SEED=${SEED:-0}
for id in "$@"; do
  case $id in
    x1) fl="--alpha 0 --beta 0 --gamma 0 --lam 0" ;;
    x2) fl="--gamma 0" ;;
    x3) fl="--lam 0" ;;
    x4ss) fl="--alpha 0" ;;
    x4pp) fl="--beta 0" ;;
    x5) fl="--fn-mask none" ;;
    x6) fl="--neg proto" ;;
    *) echo "unknown id $id"; continue ;;
  esac
  echo "$(date +%T) start $id on GPU $GPU: $fl"
  out=$(CUDA_VISIBLE_DEVICES=$GPU $PY src/full/train_xv.py --views "$V" --name "$id-s$SEED" --seed "$SEED" $fl \
        > "$WORK/logs/xv-$id-s$SEED.log" 2>&1; tail -1 "$WORK/logs/xv-$id-s$SEED.log")
  echo "$(date +%T) done $id: $out"
  if [[ -d $out ]]; then
    nix-shell nix/cpu.nix --run "python -I src/full/xeval.py $out" > "$WORK/logs/xv-$id-s$SEED.xeval.log" 2>&1
    echo "$(date +%T) xeval $id: $(tail -1 "$WORK/logs/xv-$id-s$SEED.xeval.log")"
  fi
done
