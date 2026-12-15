#!/usr/bin/env bash
# F5: print the GPU job list (one line per job: <name>|<GPU command>|<CPU post command>), in priority order.
# The GPU command runs in the GPU env with CUDA_VISIBLE_DEVICES set; the post command runs in the CPU env.
#   scripts/f5_gpu_jobs.sh > $W/tmp/f5/gpu_jobs.txt
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/f5_runs.sh
DRY=$W/runs/2026-12-05-2119-xv-f-srand-dry
LISTS=$W/runs/2026-12-05-2211-robust-lists
E="\$PY -I src/full/xembed.py embed"
emb() {  # <prep dir> <run name> -> "embed command|emb dir"
  local p=$1 r=$2 d; d=$(embdir "$p" "$r")
  if [[ $d == "$p" ]]; then echo "$E $p|$d"; else echo "$E $p --run $W/runs/$r|$d"; fi
}
srand_jobs() {  # <run name>
  local r=$1 R=$W/runs/$1 c d
  IFS='|' read -r c d <<< "$(emb "$RS/xembed-iotfw_pool" "$r")"
  echo "pool-$r|$c|python -I src/full/xeval.py $R --only --pool $d"
  IFS='|' read -r c d <<< "$(emb "$DRY/xembed-robust-net-f-srand" "$r")"
  echo "rnet-$r|$c|python -I src/full/robust/score.py net $R $d"
  IFS='|' read -r c d <<< "$(emb "$DRY/xembed-robust-static-f-srand" "$r")"
  echo "rstatic-$r|$c|python -I src/full/robust/score.py static $R $d"
  IFS='|' read -r c d <<< "$(emb "$RS/xembed-iotmal_seen_2122" "$r")"
  echo "seen2122-$r|$c|python -I src/full/xcross.py $R $d --name xcross-2122"
  IFS='|' read -r c d <<< "$(emb "$RS/xembed-mollvm" "$r")"
  echo "mollvm-$r|$c|python -I src/full/robust/score.py obf $R $d --groups $LISTS/obf_groups.json"
  IFS='|' read -r c d <<< "$(emb "$RS/xembed-iotobf" "$r")"
  echo "iotobf-$r|$c|python -I src/full/robust/score.py obf $R $d --groups $LISTS/obf_groups.json"
  IFS='|' read -r c d <<< "$(emb "$RS/xembed-iotmalx_pairs" "$r")"
  echo "iotmalx-$r|$c|python -I src/full/robust/score.py pairs $R $d --pairs $LISTS/iotmalx_pairs.json"
  IFS='|' read -r c d <<< "$(emb "$RS/xembed-iotmal_unseen" "$r")"
  local m; m=$(embdir "$RS/xembed-msrc_evalparts_srand" "$r")
  if [[ $r == "${SRAND[0]}" ]]; then
    echo "unseen-$r|$c|python -I src/full/cluster.py $R --src frozen=$X0 --src handcrafted=$W/data/full/baselines/static_hc.npz --msrc $m --unseen $d"
  else
    echo "unseen-$r|$c|python -I src/full/cluster.py $R --msrc $m --unseen $d"
  fi
}
scamp_jobs() {
  local r=$1 R=$W/runs/$1 c d
  IFS='|' read -r c d <<< "$(emb "$RS/xembed-iotfw_pool" "$r")"
  echo "pool-$r|$c|python -I src/full/xeval.py $R --only --pool $d"
  IFS='|' read -r c d <<< "$(emb "$DRY/xembed-robust-net-f-scamp" "$r")"
  echo "rnet-$r|$c|python -I src/full/robust/score.py net $R $d"
  IFS='|' read -r c d <<< "$(emb "$DRY/xembed-robust-static-f-scamp" "$r")"
  echo "rstatic-$r|$c|python -I src/full/robust/score.py static $R $d"
}
VC=$W/runs/2026-12-05-2118-xv-views-f-scamp
# 1. s0 first (all lists), the attribution passes and the frozen f-scamp embeddings
srand_jobs "${SRAND[0]}"
echo "attrib-cases-${SRAND[0]}|\$PY -I src/full/explain/attrib.py run $RS/explain-cases-2 --ig-steps 32|"
echo "attrib-${SRAND[0]}|\$PY -I src/full/explain/attrib.py run $RS/explain --ig-steps 32|"
cca=""; for s in 0 1 2 3 4; do
  cca+="WORK=$W python -I src/full/baselines/cca.py --views $VC --name f-scamp-cca-frozen-s$s --source emb:$X0/xembed-frozen-set_scamp --seed $s && WORK=$W python -I src/full/xeval.py \$(ls -d $W/runs/*-bl-f-scamp-cca-frozen-s$s | tail -1); "
done
echo "frozen-scamp|$E $X0/xembed-frozen-set_scamp|$cca"
# 2. MalConv (5 seeds x 2 splits), then the other seeds
for s in 0 1 2 3 4; do
  echo "malconv-s$s|W=$W GPU=\$CUDA_VISIBLE_DEVICES SEEDS=$s bash src/full/baselines/run_gpu.sh|"
done
for r in "${SRAND[@]:1}"; do srand_jobs "$r"; done
for r in "${SCAMP[@]}"; do scamp_jobs "$r"; done
for k in 1 2; do
  echo "attrib-${SRAND[$k]}|\$PY -I src/full/explain/attrib.py run $W/runs/${SRAND[$k]}/explain --ig-steps 32|"
done
# 3. E28 cost last (the host is less loaded then; cost.py records the load per mode)
echo "cost-${SRAND[0]}|\$PY -I src/full/cost.py $RS|"
