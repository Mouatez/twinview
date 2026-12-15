#!/usr/bin/env bash
# E32 CPU checks (GPU python env, no GPU): problem-space check of s0 through each defence; A3 removal analysis.
W=${WORK:?set WORK to the work dir}; cd $W/code
export WORK=$W STUDY_ATOMS=$W/data/full/atoms_full
source scripts/env.sh >/dev/null 2>&1; export WORK=$W HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} CUDA_VISIBLE_DEVICES=""
L=$W/logs/e32; SPEC=docs/full/spec_v1.json
P0=$(ls -d $W/runs/*-xv-f-srand-jv3-s0)
for d in d1 dssd1 d1g d2 d1d2; do
  $PY -I src/full/adv/problem_space.py score $P0 --pr $P0/adv-problem-v3 --spec $SPEC --defence $d > $L/problem-$d.log 2>&1
  echo "$(date +%T) problem $d: $(grep -E 'decision_agree"|real_detected' $L/problem-$d.log | tr -d '\n ' )"
done
for s in 0 1 2; do SR=$(ls -d $W/runs/*-xv-f-srand-jv3-s$s)
  for d in d1 dssd1 d1g d1d2; do
    $PY -I src/full/adv/defend.py a3remove $SR --prep $SR/adv-prep --defence $d --n 120 > $L/a3remove-$d-s$s.log 2>&1
    echo "$(date +%T) a3remove $d s$s: $(tail -n1 $L/a3remove-$d-s$s.log | cut -c1-220)"
  done
done
echo "$(date +%T) e32cpu done"
