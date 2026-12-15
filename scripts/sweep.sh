#!/usr/bin/env bash
# Run a TSV of configs on the GPU server: one run per GPU, a shared queue, resumable.
# TSV columns (tab-separated; '#' lines are comments):
#   name  kind  args
#   kind = train (src/feas/train.py), frozen (src/feas/embed_frozen.py) or embed (embed_frozen.py
#   without evaluate.py: one-view runs of Stage 2); args go to the script.
#   If args has no --data, "--data $DATA" is added.
# Skip rule: a run dir <RUNS>/<date>-<name>[-k] with done.json and metrics.json is done.
#   With done.json but no metrics.json, only evaluate.py runs. A failed run (no done.json) is
#   kept as a trace; the next sweep makes a new dir.
# Usage:  DATA=/path/feats.jsonl bash scripts/sweep.sh scripts/sweeps/stage3a.tsv
#         GPUS=0,1 bash scripts/sweep.sh cfg.tsv      (default GPUs: $FEAS_GPUS, see scripts/env.sh)
#         EVAL_PARTS=val,test bash scripts/sweep.sh cfg.tsv   (default: val only)
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export CODE=${CODE:-$(dirname "$here")}
# shellcheck disable=SC1091
source "$here/env.sh"
CFG=$(realpath "${1:?config tsv}")
GPUS=${GPUS:-$FEAS_GPUS}
# Parts for evaluate.py. Default val only: the test split stays closed until Stage 4.
EVAL_PARTS=${EVAL_PARTS:-val}
LOGS=$WORK/logs/sweep
mkdir -p "$LOGS" "$RUNS"
tag=$(basename "$CFG" .tsv)-$(date +%Y%m%d-%H%M%S)
Q=$LOGS/$tag.queue
LOCK=$Q.lock
grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' "$CFG" > "$Q"
echo "sweep $tag: $(wc -l < "$Q") configs on GPUs $GPUS; logs $LOGS"

pop() {  # print and remove the first queue line (atomic over workers)
  ( flock 9; head -n1 "$Q"; sed -i 1d "$Q" ) 9>"$LOCK"
}

find_done() {  # newest run dir of this name with done.json
  local name=$1 d best=""
  for d in "$RUNS"/????-??-??-????-"$name" "$RUNS"/????-??-??-????-"$name"-[0-9] "$RUNS"/????-??-??-????-"$name"-[0-9][0-9]; do
    [[ -e $d/done.json ]] && best=$d
  done
  echo "$best"
}

run_one() {
  local gpu=$1 name=$2 kind=$3 args=$4 d log script
  log=$LOGS/$name.log
  d=$(find_done "$name")
  if [[ -n $d && ( -e $d/metrics.json || $kind == embed ) ]]; then echo "[skip] $name ($d)"; return 0; fi
  if [[ -z $d ]]; then
    case $kind in
      train) script=$CODE/src/feas/train.py ;;
      frozen|embed) script=$CODE/src/feas/embed_frozen.py ;;
      *) echo "[FAIL] $name: kind '$kind'"; return 1 ;;
    esac
    local -a extra=()
    [[ " $args " == *" --data "* ]] || extra=(--data "${DATA:?set DATA or put --data in the TSV}")
    # shellcheck disable=SC2086
    echo "[run ] $name on GPU $gpu $(date +%H:%M:%S)"
    if ! CUDA_VISIBLE_DEVICES=$gpu "$PY" "$script" --name "$name" --runs-dir "$RUNS" "${extra[@]}" $args \
        >> "$log" 2>&1; then
      echo "[FAIL] $name (train); see $log"; tail -n 5 "$log"; return 1
    fi
    d=$(find_done "$name")
    [[ -n $d ]] || { echo "[FAIL] $name: no done.json"; return 1; }
  fi
  if [[ $kind == embed ]]; then echo "[ ok ] $name $(date +%H:%M:%S) $d"; return 0; fi
  if ! "$PY" "$CODE/src/feas/evaluate.py" "$d" --parts "$EVAL_PARTS" >> "$log" 2>&1; then
    echo "[FAIL] $name (evaluate); see $log"; return 1
  fi
  echo "[ ok ] $name $(date +%H:%M:%S) $d"
}

worker() {
  local gpu=$1 line name kind args
  while line=$(pop) && [[ -n $line ]]; do
    IFS=$'\t' read -r name kind args <<< "$line"
    run_one "$gpu" "$name" "$kind" "${args:-}"
  done
}

IFS=, read -ra gl <<< "$GPUS"
for g in "${gl[@]}"; do
  worker "$g" &
done
wait
rm -f "$Q" "$LOCK"
echo "sweep $tag done $(date +%H:%M:%S)"
"$PY" "$CODE/src/feas/report.py" --runs-dir "$RUNS" --part val > "$LOGS/$tag.report.md" 2>/dev/null || true
