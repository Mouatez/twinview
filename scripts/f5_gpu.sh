#!/usr/bin/env bash
# F5 GPU driver (shares the GPUs with the training queue; never edits $W/queue/gpu.txt and never stops its jobs).
# Takes the next line of the job file (scripts/f5_gpu_jobs.sh layout) when a GPU is idle: memory.used < 500 MiB at
# two checks POLL s apart, and not used by a job of this driver. One job per
# GPU; the post command (CPU env) runs in the background after a GPU job with rc 0.
#   setsid nohup scripts/f5_gpu.sh $W/tmp/f5/gpu_jobs.txt > $W/logs/f5/gpu.log 2>&1 < /dev/null &
# State: $W/logs/f5/gpu/<job>.{gpu.log,post.log,done,fail}; a job with a .done file is skipped on a restart.
# MAXJ caps the number of GPU jobs at once (default 7); STOP file $W/tmp/f5/STOP ends the loop.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/f5_runs.sh
JOBS=${1:?job file}
POLL=${POLL:-60}; MAXJ=${MAXJ:-7}
L=$W/logs/f5/gpu; mkdir -p "$L"
declare -A BUSY=()   # gpu -> pid
declare -A SEEN=()   # gpu -> idle at the last check
say() { echo "$(date +%F' '%T) $*"; }
run_job() {  # <gpu> <name> <gpu cmd> <post cmd>
  local g=$1 n=$2 c=$3 p=$4
  ( export WORK=$W; source scripts/env.sh >/dev/null 2>&1; export WORK=$W HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
    export CUDA_VISIBLE_DEVICES=$g
    eval "$c" > "$L/$n.gpu.log" 2>&1 )
  local rc=$?
  if [[ $rc -ne 0 ]]; then say "FAIL $n gpu $g rc=$rc"; touch "$L/$n.fail"; return; fi
  say "gpu done $n (gpu $g)"
  if [[ -n $p ]]; then
    ( nix-shell nix/cpu.nix --run "export WORK=$W CUDA_VISIBLE_DEVICES=''; $p" > "$L/$n.post.log" 2>&1
      say "post $n rc=$? $(tail -n1 "$L/$n.post.log")"; touch "$L/$n.done" ) &
  else
    touch "$L/$n.done"
  fi
}
next_job() {
  local line n
  while IFS= read -r line; do
    [[ -z $line ]] && continue
    n=${line%%|*}
    [[ -e $L/$n.done || -e $L/$n.fail || -e $L/$n.started ]] && continue
    printf '%s' "$line"; return
  done < "$JOBS"
}
say "start, job file $JOBS ($(grep -c . "$JOBS") lines)"
while [[ ! -e $W/tmp/f5/STOP ]]; do
  for g in "${!BUSY[@]}"; do kill -0 "${BUSY[$g]}" 2>/dev/null || unset "BUSY[$g]"; done
  line=$(next_job)
  if [[ -z $line && ${#BUSY[@]} -eq 0 ]]; then say "all jobs taken and finished"; break; fi
  while IFS=', ' read -r g mem; do
    [[ -n ${BUSY[$g]:-} ]] && { SEEN[$g]=0; continue; }
    if (( mem < 500 )); then
      if [[ ${SEEN[$g]:-0} == 1 && -n $line && ${#BUSY[@]} -lt $MAXJ ]]; then
        IFS='|' read -r n c p <<< "$line"
        touch "$L/$n.started"; say "start $n on gpu $g"
        run_job "$g" "$n" "$c" "$p" & BUSY[$g]=$!
        SEEN[$g]=0
        line=$(next_job)
      else
        SEEN[$g]=1
      fi
    else
      SEEN[$g]=0
    fi
  done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
  sleep "$POLL"
done
wait
say "driver end"
