#!/usr/bin/env bash
# F5 final aggregation (after all GPU passes): f5_agg.py, robust/agg.py, baselines/agg.py, E28 cost copy.
#   cd $W/code && nix-shell nix/cpu.nix --run 'bash scripts/f5_agg_c.sh'
# Output: a new dir $W/runs/<ts>-f5-agg-c (never overwrites an older agg dir).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/f5_runs.sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
O=$W/runs/$(date +%Y-%m-%d-%H%M)-f5-agg-c
mkdir -p "$O/links"
cp code/GIT_COMMIT "$O/GIT_COMMIT" 2>/dev/null || cp GIT_COMMIT "$O/GIT_COMMIT" 2>/dev/null || true
PY=python3

# 1. f5_agg (E11, E12, E13, E14, E16, E5/E6, E29, E27)
python -I src/full/f5_agg.py --name f-srand-jv3 "${SRAND[@]/#/$W/runs/}" --out "$O/f5_f-srand-jv3.json" > "$O/f5_f-srand-jv3.log"
python -I src/full/f5_agg.py --name f-scamp-jv3 "${SCAMP[@]/#/$W/runs/}" --out "$O/f5_f-scamp-jv3.json" > "$O/f5_f-scamp-jv3.log"

# 2. robust/agg (E8, E23): one symlink per seed so that one glob covers the prep dir (s0) and emb-<run> dirs
link() {  # link <name> <prep dir> <kind> <runs...>
  local name=$1 prep=$2 kind=$3; shift 3
  for r in "$@"; do
    local e; e=$(embdir "$prep" "$r")
    local s; s=$(ls -d "$e"/score-"$kind"* 2>/dev/null | awk '{print length, $0}' | sort -n | tail -1 | cut -d" " -f2-)
    [[ -n "$s" ]] || { echo "no score-$kind in $e" >&2; continue; }
    mkdir -p "$O/links/$name/$r"; ln -sfn "$s" "$O/links/$name/$r/score-$kind"
  done
}
D=$W/runs/2026-12-05-2119-xv-f-srand-dry
link net-srand    $D/xembed-robust-net-f-srand    net    "${SRAND[@]}"
link net-scamp    $D/xembed-robust-net-f-scamp    net    "${SCAMP[@]}"
link static-srand $D/xembed-robust-static-f-srand static "${SRAND[@]}"
link static-scamp $D/xembed-robust-static-f-scamp static "${SCAMP[@]}"
link pairs-srand  $RS/xembed-iotmalx_pairs        pairs  "${SRAND[@]}"
link mollvm-srand $RS/xembed-mollvm               obf    "${SRAND[@]}"
link iotobf-srand $RS/xembed-iotobf               obf    "${SRAND[@]}"
for g in net-srand net-scamp static-srand static-scamp pairs-srand mollvm-srand iotobf-srand; do
  k=${g%%-*}; case $k in mollvm|iotobf) k=obf;; esac
  python -I src/full/robust/agg.py "$k" "$O/links/$g/*/score-$k" --out "$O/robust_$g.json" > "$O/robust_$g.md"
done

# 3. baselines/agg (E24, E25)
for sp in srand scamp; do
  python -I src/full/baselines/agg.py "$W/runs/*-bl-f-$sp-trees-notool-s*" "$W/runs/*-bl-f-$sp-trees-all-s*" \
    "$W/runs/*-bl-f-$sp-malconv-s*" "$W/runs/*-bl-f-$sp-pktcnn-s*" "$W/runs/*-bl-f-$sp-cca-hc-s*" \
    "$W/runs/*-bl-f-$sp-cca-frozen-s*" --out "$O/bl_f-$sp.json" > "$O/bl_f-$sp.md"
done

# 4. E28 cost (s0)
cp "$RS/cost/summary.json" "$O/e28_cost_summary.json" 2>/dev/null || true
echo "done -> $O"
