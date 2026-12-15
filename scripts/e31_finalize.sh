#!/usr/bin/env bash
# E31 finalize on the GPU server (run AFTER the static attacks and the 3 mitigation trainings are done, with the e31v2 pool
# workers still running: scripts/e30_pool.sh worker <gpu> $WORK/queue/e31v2.txt). Phase 2 mitigation attacks -> transfer -> aggregate -> paper F17/T11 -> add-on release.
#   nohup env WORK=$WORK bash scripts/e31_finalize.sh > $W/logs/e31/finalize.out 2>&1 &
set -uo pipefail
W=${WORK:?set WORK to the work dir}
cd "$W/code" || exit 1
export WORK=$W STUDY_ATOMS=$W/data/full/atoms_full
SPEC=docs/full/spec_v1.json
Q=$W/queue/e31v2.txt
mkdir -p "$W/logs/e31"
srun() { ls -d "$W"/runs/*-xv-f-srand-jv3-s$1 2>/dev/null | head -1; }
mitrun() { ls -d "$W"/runs/*-xv-f-srand-mit-jv3-s$1 2>/dev/null | head -1; }

echo "$(date +%T) phase 2: mitigation attacks (E31_SKIP_P2=1: already queued)"
[[ -n ${E31_SKIP_P2:-} ]] || for s in 0 1 2; do
  MR=$(mitrun $s)
  nix-shell nix/cpu.nix --run "python -I src/full/adv/attack.py prep $MR --spec $SPEC --n 250 --seed 0" \
    > "$W/logs/e31/mit-advprep-s$s.log" 2>&1
  for atk in A1 A2 A3; do
    scripts/e30_pool.sh add "$Q" "cmd||e31v2-mit-$atk-s$s|src/full/adv/attack.py,run,$MR,--prep,$MR/adv-prep,--spec,$SPEC,--attack,$atk,--budget,256,--cand,24,--limit,250,--out,$MR/adv-v2-$atk|none"
  done
done
touch $Q.open
echo "$(date +%T) phase 2 queued; wait drain"
while :; do
  n=$(pgrep -fc "adv/attack.py run.*adv-v2" || true); n=${n:-0}
  d=$(grep -c . "$Q" 2>/dev/null); d=${d:-0}
  [[ $n -eq 0 && $d -eq 0 ]] && break
  sleep 60
done
echo "$(date +%T) phase 2 drained"

# ---- transfer (black box) ----
source scripts/env.sh >/dev/null 2>&1
export WORK=$W HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
for s in 0 1 2; do
  SR=$(srun $s)
  others=$(for o in 0 1 2; do [[ $o != "$s" ]] && srun $o; done | paste -sd,)
  for atk in A1 A3; do
    CUDA_VISIBLE_DEVICES=0 $PY -I src/full/adv/transfer.py --source $SR/adv-v2-$atk --runs $others --spec $SPEC \
      --out $SR/adv-v2-$atk/transfer.json > "$W/logs/e31/transfer-$atk-s$s.log" 2>&1 || echo "transfer $atk s$s failed"
  done
done
echo "$(date +%T) transfer done"

# ---- aggregate -> e31.json ----
P0=$(srun 0)
nix-shell nix/cpu.nix --run "python -I src/full/adv/agg.py --runs-dir $W/runs --prefix xv-f-srand-jv3 --seeds 0,1,2 \
  --mit-prefix xv-f-srand-mit-jv3 --problem $P0/adv-problem-v3/metrics.json --transfer $P0/adv-v2-A1/transfer.json \
  --out docs/full/full/e31.json"
echo "$(date +%T) e31.json written"

# ---- paper F17/T11 and the add-on release ----
nix-shell nix/paper.nix --run "python -I src/full/paper/make_all.py --only f17_asr,t11_attack" || echo "paper step failed"
bash scripts/e31_release.sh > "$W/logs/e31/release.out" 2>&1 || echo "release step failed (run manually)"
echo "$(date +%T) E31 finalize done"
