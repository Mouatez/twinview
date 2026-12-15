#!/usr/bin/env bash
# Family-gap series (hashmlp encoder, spec v1 views): one queue per GPU and seed, xeval after each run.
#   scripts/xv_famgap.sh <views dir> <gpu> <seed> <id> [<id> ...]      (gpu "" = CPU)
# ids: f1 balanced sampling; f2 family labels from paired only (iotmal/msrc labels off); f3 prototype head;
#      f4 no false-negative mask; f5:<flags> any combination given as extra flags after "f5:" (commas for spaces).
set -uo pipefail
V=$1; GPU=$2; SEED=$3; shift 3
cd "$(dirname "$0")/.."
export WORK=${WORK:?set WORK to the work dir}
source scripts/env.sh >/dev/null 2>&1
BASE="--encoder hashmlp --steps 5000 --eval-every 250 --patience 8 --seed $SEED"
for id in "$@"; do
  case $id in
    f1) fl="--fam-balanced" ;;
    f2) fl="--fam-corpora paired" ;;
    f3) fl="--w-proto 0.5" ;;
    f4) fl="--fn-mask none" ;;
    f5:*) fl="${id#f5:}"; fl="${fl//,/ }"; id=f5 ;;
    *) echo "unknown id $id"; continue ;;
  esac
  n="v1-hm-$id-s$SEED"
  echo "$(date +%T) start $n on GPU '$GPU': $fl"
  CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 $PY src/full/train_xv.py --views "$V" --name "$n" $BASE $fl \
    > "$WORK/logs/xv-$n.log" 2>&1
  out=$(tail -n1 "$WORK/logs/xv-$n.log")
  echo "$(date +%T) done $n: $out"
  if [[ -d $out ]]; then
    nix-shell nix/cpu.nix --run "python -I src/full/xeval.py $out" > "$WORK/logs/xv-$n.xeval.log" 2>&1
    echo "$(date +%T) xeval $n: $(tail -n1 "$WORK/logs/xv-$n.xeval.log")"
  fi
done
