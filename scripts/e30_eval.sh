#!/usr/bin/env bash
# E30 per-window eval (CPU) of every finished e30 run, then aggregate to docs/full/full/e30.json.
#   scripts/e30_eval.sh            run evalwin on each e30 run that has embeddings but no e30win dir, then agg
#   E30_FORCE=1 scripts/e30_eval.sh  run evalwin again on every run (new e30win-N dir), then agg
set -uo pipefail
W=${WORK:?set WORK to the work dir}
cd $W/code
export WORK=$W CUDA_VISIBLE_DEVICES=""
WIN=docs/full/e30_windows.json
JOBS=${E30_JOBS:-10}   # parallel evalwin jobs (8 BLAS threads each)
one() {
  d=$1; name=$(basename $d)
  cut=$(echo $name | grep -oE '[0-9]{4}-[0-9]{2}-[0-9]{2}' | tail -n1)
  strat=$(echo $name | grep -oE 'e30-t[0-3]' | sed 's/e30-//;s/t/T/')
  echo "evalwin $name (cut $cut)"
  nix-shell nix/cpu.nix --run "python -I src/full/drift/evalwin.py $d --windows $WIN --strategy $strat --cut $cut" \
    > $W/logs/e30/evalwin-$name.log 2>&1 || echo "FAIL $name"
}
export -f one; export W WIN
for d in $W/runs/*-xv-e30-t*; do
  [[ -e $d/emb_static.npy && -e $d/done.json ]] || continue
  [[ -z ${E30_FORCE:-} ]] && ls $d/e30win*/metrics.json >/dev/null 2>&1 && continue   # E30_FORCE=1: new e30win-N
  echo $d
done | xargs -r -P $JOBS -I{} bash -c 'one {}'
nix-shell nix/cpu.nix --run "python -I src/full/drift/agg.py --windows $WIN --runs-dir $W/runs --out docs/full/full/e30.json"
# build the E30 paper items (F16 drift, T10 AUT) from e30.json
nix-shell nix/paper.nix --run "python -I src/full/paper/make_all.py --only f16_drift,t10_aut" || true
