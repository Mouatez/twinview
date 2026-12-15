#!/usr/bin/env bash
# Shared GPU pool for train_xv.py (full phase F1-F3). Each GPU worker takes the next line of a queue file;
# after a run, a CPU job (at most $XSLOTS at once) runs xeval on val and then the one test pass.
#   scripts/xv_pool.sh worker <gpu> <queue file>     loop until the queue is empty and <queue>.open is absent
#   scripts/xv_pool.sh xeval <run dir> <mode> <name> mode: full (val + test), val (val only), none;
#                                                    "<mode>:<flags>" adds xeval flags (commas for spaces)
#   scripts/xv_pool.sh add <queue file> <line> ...   append lines (under the queue lock)
# Queue line: <views dir>|<run name>|<train_xv flags, commas for spaces>|<xeval mode>
# Status lines go to <queue>.log; logs to $WORK/logs/xv-<name>.log, .xeval-val.log, .xeval-test.log.
set -uo pipefail
cd "$(dirname "$0")/.."
export WORK=${WORK:?set WORK to the work dir}
XSLOTS=${XSLOTS:-6}
say() { echo "$(date +%F' '%T) $*" >> "$LOG"; }

take() {  # print and remove the first non-empty line of $1
  exec 9>>"$1.lock"
  flock 9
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
      IFS='|' read -r V n fl xm <<< "$item"
      fl="${fl//,/ }"
      say "gpu $GPU start $n: $fl"
      CUDA_VISIBLE_DEVICES=$GPU $PY src/full/train_xv.py --views "$V" --name "$n" $fl > "$WORK/logs/xv-$n.log" 2>&1
      rc=$?
      out=$(tail -n1 "$WORK/logs/xv-$n.log")
      if [[ $rc -eq 0 && -d $out ]]; then
        say "gpu $GPU done $n: $out"
        nohup scripts/xv_pool.sh xeval "$out" "${xm:-full}" "$n" "$Q" > /dev/null 2>&1 &
      else
        say "gpu $GPU FAIL $n rc=$rc: $out"
      fi
    done
    ;;
  xeval)
    R=$2; MODE=$3; n=$4; LOG=${5:-$WORK/logs/xv_pool}.log
    XF=""  # mode "<full|val>:<extra xeval flags, commas for spaces>" (e.g. full:--loao,arm)
    if [[ $MODE == *:* ]]; then XF="${MODE#*:}"; XF="${XF//,/ }"; MODE="${MODE%%:*}"; fi
    [[ $MODE == none ]] && exit 0
    mkdir -p "$WORK/tmp/xslots"
    while :; do  # take one of the CPU slots
      for i in $(seq 1 "$XSLOTS"); do
        exec 8>"$WORK/tmp/xslots/$i"
        if flock -n 8; then SLOT=$i; break 2; fi
        exec 8>&-
      done
      sleep 30
    done
    say "xeval $n val (slot $SLOT)"
    nix-shell nix/cpu.nix --run "python -I src/full/xeval.py $R --no-xfit --eval-on val $XF" > "$WORK/logs/xv-$n.xeval-val.log" 2>&1 \
      || say "xeval $n val FAIL"
    if [[ $MODE == full ]]; then
      say "xeval $n test (slot $SLOT)"
      nix-shell nix/cpu.nix --run "python -I src/full/xeval.py $R --no-xfit $XF" > "$WORK/logs/xv-$n.xeval-test.log" 2>&1 \
        || say "xeval $n test FAIL"
    fi
    say "xeval $n done: $(tail -n1 "$WORK/logs/xv-$n.xeval-$( [[ $MODE == full ]] && echo test || echo val).log")"
    ;;
  add)
    Q=$2; shift 2
    exec 9>>"$Q.lock"; flock 9
    for l in "$@"; do printf '%s\n' "$l" >> "$Q"; done
    ;;
  *) echo "usage: $0 worker|xeval|add ..." >&2; exit 2 ;;
esac
