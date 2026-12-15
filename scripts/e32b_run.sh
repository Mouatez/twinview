#!/usr/bin/env bash
# E32 extra row D-ss v D1 (dssd1), next to scripts/e32_run.sh (same queue e32). For each S-rand seed: wait for the
# D1 fit (def-d1*/head_np.npz) of the main driver, fit def-dssd1 (CPU), queue A1, A3, A2, Ar against dssd1.
# If no e32 worker is left when jobs wait, it starts workers on the free GPUs.
#   nohup env WORK=$WORK bash scripts/e32b_run.sh > $W/logs/e32/runb.out 2>&1 &
set -uo pipefail
W=${WORK:?set WORK to the work dir}
cd "$W/code"
export WORK=$W STUDY_ATOMS=$W/data/full/atoms_full
Q=$W/queue/e32.txt
L=$W/logs/e32
SPEC=docs/full/spec_v1.json
say() { echo "$(date +%T) $*"; }
srun() { ls -d "$W"/runs/*-xv-f-srand-jv3-s$1 | head -1; }
have() { ls $1 >/dev/null 2>&1; }
workers() { ps -eo args | grep -c "[e]30_pool.sh worker .*queue/e32.txt"; }
AF="--budget,256,--cand,16,--limit,120"
want=()
for s in 0 1 2; do
  SR=$(srun $s)
  # the main driver writes def-d1 in stage 2 after all item embeddings; wait for its log line, then the file
  while ! grep -q '"agg_w"' "$L/d1-$(basename $SR).log" 2>/dev/null; do sleep 60; done
  nix-shell nix/cpu.nix --run "python -I src/full/adv/defend.py combo $SR" > "$L/combo-dssd1-s$s.log" 2>&1
  say "def-dssd1 s$s: $(tail -n1 "$L/combo-dssd1-s$s.log" | cut -c1-200)"
  for atk in A1 A3 A2 Ar; do
    scripts/e30_pool.sh add "$Q" "cmd||e32-dssd1-$atk-s$s|src/full/adv/attack.py,run,$SR,--prep,$SR/adv-prep,--spec,$SPEC,--attack,$atk,$AF,--defence,dssd1,--out,$SR/adv-e32-dssd1-$atk|none"
    want+=("$SR/adv-e32-dssd1-$atk/metrics.json")
  done
done
while :; do
  ok=1; for f in "${want[@]}"; do have "$f" || ok=0; done
  [[ $ok == 1 ]] && break
  if [[ $(workers) == 0 && -n $(grep -m1 . "$Q") ]]; then   # pool ended but jobs wait: start workers
    for g in 0 1 2 3 4 6 7; do nohup scripts/e30_pool.sh worker "$g" "$Q" > /dev/null 2>&1 & done
    say "started workers for the waiting dssd1 jobs"
  fi
  if [[ $(workers) == 0 && -z $(grep -m1 . "$Q") ]]; then
    say "no worker and no job left; missing:"; for f in "${want[@]}"; do have "$f" || echo "  $f"; done; break
  fi
  sleep 120
done
say "dssd1 done"
