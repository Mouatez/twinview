#!/usr/bin/env bash
# GPU pool for E30/E31 (own queue files; the F1-F3 pool scripts/xv_pool.sh and its workers are not touched).
#   scripts/e30_pool.sh worker <gpu> <queue>        loop until the queue is empty and <queue>.open is absent
#   scripts/e30_pool.sh add <queue> <line> ...      append lines;  addfront: put lines first
#   scripts/e30_pool.sh chain <queue>               E30 T1/T2 chains: queue each job when its parent run is done
# Queue line: <kind>|<views dir>|<run name>|<flags, commas for spaces>|<xeval mode>
#   kind train    train_xv.py --views <views> --name <name> <flags>
#   kind reembed  src/full/drift/reembed.py --views <views> --name <name> <flags> (flags: --parent,<run>)
#   kind cmd      the <flags> field is one command line run with $PY (commas for spaces); <views> unused
# After a train/reembed run, "scripts/xv_pool.sh xeval <run> <xeval mode> <name> <queue>" (CPU slots, val + test).
# Status lines: <queue>.log ("done <name>: <run dir>"); logs: $WORK/logs/xv-<name>.log.
set -uo pipefail
cd "$(dirname "$0")/.."
export WORK=${WORK:?set WORK to the work dir}
say() { echo "$(date +%F' '%T) $*" >> "$LOG"; }

take() {
  exec 9>>"$1.lock"; flock 9
  local line
  line=$(grep -m1 -v '^\s*$' "$1" || true)
  if [[ -n $line ]]; then
    grep -v -x -F -- "$line" "$1" > "$1.tmp" || true
    mv "$1.tmp" "$1"
  fi
  flock -u 9
  printf '%s' "$line"
}

case "$1" in
  worker)
    GPU=$2; Q=$3; LOG=$Q.log
    source scripts/env.sh >/dev/null 2>&1
    export HF_HOME=${XV_HF_HOME:-${HF_HOME:-$HOME/.cache/huggingface}}
    while :; do
      item=$(take "$Q")
      if [[ -z $item ]]; then
        [[ -e $Q.open ]] || { say "gpu $GPU: queue empty, exit"; exit 0; }
        sleep 60; continue
      fi
      IFS='|' read -r kind V n fl xm <<< "$item"
      fl="${fl//,/ }"
      say "gpu $GPU start $kind $n: $fl"
      case $kind in
        train)   CUDA_VISIBLE_DEVICES=$GPU $PY src/full/train_xv.py --views "$V" --name "$n" $fl > "$WORK/logs/xv-$n.log" 2>&1 ;;
        reembed) CUDA_VISIBLE_DEVICES=$GPU $PY -I src/full/drift/reembed.py --runs-dir "$WORK/runs" --views "$V" --name "$n" $fl \
                   > "$WORK/logs/xv-$n.log" 2>&1 ;;
        cmd)     CUDA_VISIBLE_DEVICES=$GPU $PY -I $fl > "$WORK/logs/xv-$n.log" 2>&1 ;;
        *) say "gpu $GPU bad kind $kind"; continue ;;
      esac
      rc=$?
      out=$(tail -n1 "$WORK/logs/xv-$n.log")
      if [[ $kind == cmd ]]; then
        # cmd jobs write their output dir themselves; success = rc 0 (last log line is JSON, not a dir)
        if [[ $rc -eq 0 ]]; then say "done $n: $out"; else say "FAIL $n rc=$rc: $out"; fi
      elif [[ $rc -eq 0 && -d $out ]]; then
        say "done $n: $out"
        nohup scripts/xv_pool.sh xeval "$out" "${xm:-full}" "$n" "$Q" > /dev/null 2>&1 &
      else
        say "FAIL $n rc=$rc: $out"
      fi
    done
    ;;
  add|addfront)
    Q=$2; mode=$1; shift 2
    exec 9>>"$Q.lock"; flock 9
    if [[ $mode == add ]]; then
      for l in "$@"; do printf '%s\n' "$l" >> "$Q"; done
    else
      { for l in "$@"; do printf '%s\n' "$l"; done; cat "$Q" 2>/dev/null; } > "$Q.tmp"; mv "$Q.tmp" "$Q"
    fi
    ;;
  chain)
    # T2 at cut k starts from the adapter of T2 at cut k-1 (T3 = T0 run at the first cut); T1 at cut k re-embeds
    # the views of cut k with the first-cut run. Seeds 0..2. Needs logs/e30/views.out (cut -> views dir).
    Q=$2; LOG=$Q.log
    declare -A VW; while read -r _ c d; do VW[$c]=$d; done < "$WORK/logs/e30/views.out"
    CUTS=($(python3 -c "import json;print(' '.join(c['cut'] for c in json.load(open('docs/full/e30_windows.json'))['cuts']))"))
    T2F=${T2F:---steps,500,--lr,1e-4,--eval-every,100,--patience,5}
    declare -A queued
    while :; do
      left=0
      for s in 0 1 2; do
        root=$(grep -m1 " done e30-t3-${CUTS[0]}-s$s: " "$LOG" | sed 's/.*: //')
        prev=$root
        for ((k = 1; k < ${#CUTS[@]}; k++)); do
          c=${CUTS[$k]}
          if [[ -n $root && -z ${queued[t1-$c-$s]:-} ]]; then
            scripts/e30_pool.sh add "$Q" "reembed|${VW[$c]}|e30-t1-$c-s$s|--parent,$root|full"
            queued[t1-$c-$s]=1; say "chain: queued e30-t1-$c-s$s"
          fi
          [[ -z ${queued[t1-$c-$s]:-} ]] && left=1
          if [[ -n $prev && -z ${queued[t2-$c-$s]:-} ]]; then
            scripts/e30_pool.sh add "$Q" "train|${VW[$c]}|e30-t2-$c-s$s|--seed,$s,--init-adapter,$prev/adapter,$T2F|full"
            queued[t2-$c-$s]=1; say "chain: queued e30-t2-$c-s$s (parent $prev)"
          fi
          [[ -z ${queued[t2-$c-$s]:-} ]] && left=1
          prev=$(grep -m1 " done e30-t2-$c-s$s: " "$LOG" | sed 's/.*: //')
        done
      done
      [[ $left == 0 ]] && { say "chain: all queued"; exit 0; }
      sleep 120
    done
    ;;
  *) echo "usage: $0 worker|add|addfront|chain ..." >&2; exit 2 ;;
esac
