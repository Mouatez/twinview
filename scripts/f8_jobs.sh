#!/usr/bin/env bash
# F8 closing jobs on the GPU server (no encoder training). One sub command per job group; logs in $W/logs/f8/.
#   cd $W/code && nohup bash scripts/f8_jobs.sh <yara|lofo|vendor|bl-cpu|bl-gpu> > $W/logs/f8/<cmd>.log 2>&1 &
#   yara    E19 U2(c): elastic YARA rules (pinned commit) on the S-unk test binaries (in-memory static scan)
#   lofo    E12: open-set val + test passes of f-lofo-tsunami-jv3-s0 (same args as s1/s2)
#   vendor  E10: xeval --vendor-holdout --only on the 5 f-srand-jv3 runs (pool = their iotfw pool embeddings)
#   bl-cpu  F4 tree baselines again (same seeds and args) with scores.npz and models/ (exact recompute)
#   bl-gpu  F4 MalConv again (same seeds and args, GPU 0-4, 6, 7) with scores.npz and models/
#   bl-pkt  F4 packet CNN again (same seeds and args as F4: CPU, 10 epochs, 8 threads) with scores.npz and models/
set -uo pipefail
W=${W:-${WORK:?set WORK to the work dir}}
cd "$W/code"
mkdir -p "$W/logs/f8"
YC=7e5ed1dd70919e609e8a48f579406b1ba9f8fe40
CPU="nix-shell nix/cpu.nix --run"
declare -A V=([f-srand]=$W/runs/2026-12-05-2116-xv-views-f-srand [f-scamp]=$W/runs/2026-12-05-2118-xv-views-f-scamp)
SRAND=(2026-12-05-2157-xv-f-srand-jv3-s0 2026-12-05-2157-xv-f-srand-jv3-s1 2026-12-05-2158-xv-f-srand-jv3-s2
       2026-12-05-2158-xv-f-srand-jv3-s3 2026-12-05-2158-xv-f-srand-jv3-s4)
POOL=$W/runs/2026-12-05-2157-xv-f-srand-jv3-s0/xembed-iotfw_pool

case "${1:-}" in
  yara)
    nix-shell nix/yara.nix --run "WORK=$W python -I src/full/study/yara_e19.py --rules $W/data/yara/elastic-$YC \
      --commit $YC --e19-cache $W/paper-out/2026-12-08-final/data"
    ;;
  lofo)
    R=$W/runs/2026-12-07-1142-xv-f-lofo-tsunami-jv3-s0
    $CPU "WORK=$W python -I src/full/xeval.py $R --eval-on val --no-xfit --open-set --left-out tsunami" &
    sleep 60
    $CPU "WORK=$W python -I src/full/xeval.py $R --eval-on test --no-xfit --open-set --left-out tsunami" &
    wait
    ;;
  vendor)
    for r in "${SRAND[@]}"; do
      p=$POOL; [[ $r == *-s0 ]] || p=$POOL/emb-$r
      $CPU "WORK=$W python -I src/full/xeval.py $W/runs/$r --vendor-holdout --pool $p --only" > "$W/logs/f8/vendor-$r.log" 2>&1 &
      sleep 30
    done
    wait
    ;;
  bl-cpu)
    P=${P:-3}; T=${T:-16}
    jobs_list() {
      for s in 0 1 2 3 4; do
        for sp in f-srand f-scamp; do
          echo "${V[$sp]} $sp-trees-notool-s$s --seed $s --drop tool"
          echo "${V[$sp]} $sp-trees-all-s$s --seed $s"
        done
      done
    }
    run_one() {
      local views=$1 name=$2; shift 2
      nix-shell nix/cpu.nix --run "WORK=$W OMP_NUM_THREADS=8 python -I src/full/baselines/trees.py --views $views \
        --name $name --jobs $T $*" > "$W/logs/f8/bl-$name.log" 2>&1
      echo "$(date +%T) done $name rc=$?"
    }
    export -f run_one; export W T
    jobs_list | xargs -P "$P" -L 1 bash -c 'run_one "$@"' _
    ;;
  bl-gpu)
    export WORK=$W
    source scripts/env.sh >/dev/null 2>&1
    export WORK=$W
    jobs_list() {
      for s in 0 1 2 3 4; do
        for sp in srand scamp; do
          echo "malconv $sp $s"
        done
      done
    }
    GPUS=(0 1 2 3 4 6 7)
    i=0
    while read -r m sp s; do
      g=${GPUS[$((i % ${#GPUS[@]}))]}
      n=f-$sp-$m-s$s
      (CUDA_VISIBLE_DEVICES=$g $PY -I src/full/baselines/cnn.py --views "${V[f-$sp]}" --name "$n" --model "$m" \
        --seed "$s" --epochs 6 > "$W/logs/f8/bl-$n.log" 2>&1; echo "$(date +%T) done $n gpu $g rc=$?") &
      i=$((i + 1))
      (( i % ${#GPUS[@]} == 0 )) && wait
    done < <(jobs_list)
    wait
    ;;
  bl-pkt)
    export WORK=$W
    source scripts/env.sh >/dev/null 2>&1
    export WORK=$W OMP_NUM_THREADS=8
    for s in 0 1 2 3 4; do
      for sp in srand scamp; do
        n=f-$sp-pktcnn-s$s
        CUDA_VISIBLE_DEVICES="" $PY -I src/full/baselines/cnn.py --views "${V[f-$sp]}" --name "$n" --model pktcnn \
          --seed "$s" --epochs 10 --cpu > "$W/logs/f8/bl-$n.log" 2>&1
        echo "$(date +%T) done $n rc=$?"
      done
    done
    ;;
  *) echo "usage: $0 yara|lofo|vendor|bl-cpu|bl-gpu|bl-pkt" >&2; exit 2 ;;
esac
echo "$(date +%T) $1 all done"
