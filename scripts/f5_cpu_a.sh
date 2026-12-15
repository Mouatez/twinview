#!/usr/bin/env bash
# F5 CPU stage A (no GPU needed): after the msrc val+test embeddings (scripts/f5_cpu_embed.sh) exist.
#   E12-E14 xeval pass (--only --open-set --open-extra <msrc> --fewshot --vt-bins) on the 10 main runs,
#   E16 msrc part (xcross.py), frozen jina + CCA on f-srand (5 seeds) + xeval, E5/E6 cluster.py (f-srand).
#   scripts/f5_cpu_a.sh   (on the GPU server, from $W/code; P parallel jobs; logs in $W/logs/f5/a/)
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/f5_runs.sh
P=${P:-5}
VS=$W/runs/2026-12-05-2116-xv-views-f-srand
mkdir -p "$W/logs/f5/a"
msrc() { [[ $1 == *scamp* ]] && embdir "$RC/xembed-msrc_evalparts_scamp" "$1" || embdir "$RS/xembed-msrc_evalparts_srand" "$1"; }
list() {
  for r in "${SRAND[@]}" "${SCAMP[@]}"; do
    m=$(msrc "$r")
    echo "xeval-a-$r|python -I src/full/xeval.py $W/runs/$r --only --open-set --open-extra $m --fewshot --vt-bins"
    echo "xcross-msrc-$r|python -I src/full/xcross.py $W/runs/$r $m --name xcross-msrc"
  done
  for s in 0 1 2 3 4; do
    echo "cca-frozen-s$s|WORK=$W python -I src/full/baselines/cca.py --views $VS --name f-srand-cca-frozen-s$s --source emb:$X0 --seed $s && WORK=$W python -I src/full/xeval.py \$(ls -d $W/runs/*-bl-f-srand-cca-frozen-s$s | tail -1)"
  done
  echo "cluster-${SRAND[0]}|python -I src/full/cluster.py $RS --src frozen=$X0 --src handcrafted=$W/data/full/baselines/static_hc.npz --msrc $(msrc ${SRAND[0]})"
  for r in "${SRAND[@]:1}"; do
    echo "cluster-$r|python -I src/full/cluster.py $W/runs/$r --msrc $(msrc $r)"
  done
}
one() {
  local name=${1%%|*} cmd=${1#*|}
  echo "$(date +%F' '%T) start $name"
  nix-shell nix/cpu.nix --run "export WORK=$W CUDA_VISIBLE_DEVICES=''; $cmd" > "$W/logs/f5/a/$name.log" 2>&1
  echo "$(date +%F' '%T) done $name rc=$? $(tail -n1 "$W/logs/f5/a/$name.log")"
}
export -f one; export W
for r in "${SRAND[@]}" "${SCAMP[@]}"; do  # wait for the msrc embeddings
  until [[ -e $(msrc "$r")/done.json ]]; do sleep 30; done
done
list | tr '\n' '\0' | xargs -0 -P "$P" -I{} bash -c 'one "$1"' _ {}
echo "$(date +%F' '%T) stage A done"
