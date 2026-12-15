#!/usr/bin/env bash
# Stage 4: test-split evaluation (src/feas/stage4_eval.py) of named runs into new s4ev-<name> dirs.
# A name is skipped when a s4ev-<name> dir with metrics.json exists (FORCE=1: evaluate again into a new dir). The newest source dir with done.json is used.
# Usage (GPU server):  bash scripts/stage4_eval.sh s3r2-c2-lean-s0 s3r1-frozen-mean ...
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export CODE=${CODE:-$(dirname "$here")}
# shellcheck disable=SC1091
source "$here/env.sh"
newest() {  # newest dir of this exact name with $2 inside
  local best="" d
  for d in "$RUNS"/????-??-??-????-"$1" "$RUNS"/????-??-??-????-"$1"-[0-9]; do
    [[ -e $d/$2 ]] && best=$d
  done
  echo "$best"
}
for n in "$@"; do
  if [[ -z ${FORCE:-} && -n $(newest "s4ev-$n" metrics.json) ]]; then echo "[skip] $n"; continue; fi
  src=$(newest "$n" done.json)
  [[ -n $src ]] || { echo "[FAIL] $n: no source dir with done.json"; continue; }
  if "$PY" "$CODE/src/feas/stage4_eval.py" "$src" --name "s4ev-$n" --runs-dir "$RUNS" > "$WORK/logs/s4ev-$n.log" 2>&1; then
    echo "[ ok ] $n $(head -n1 "$WORK/logs/s4ev-$n.log")"
  else
    echo "[FAIL] $n; see $WORK/logs/s4ev-$n.log"; tail -n 3 "$WORK/logs/s4ev-$n.log"
  fi
done
