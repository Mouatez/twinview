#!/usr/bin/env bash
# E17: test pass + LOAO pass (test malware of the left-out ISA only) of the 7 LOAO runs, 7 jobs at once.
#   cd $W/code && nix-shell nix/cpu.nix --run 'bash scripts/f3_loao_eval.sh'
set -euo pipefail
cd "$(dirname "$0")/.."
W=${WORK:?set WORK to the work dir}
export WORK=$W OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
mkdir -p "$W/logs/f3"
for isa in arm mips mipsel ppc x86 x86_64 m68k-sh4; do
  r=$(ls -d "$W"/runs/*-xv-f-loao-$isa-jv3-s0 | tail -1)
  python -I src/full/xeval.py "$r" --no-xfit --loao "${isa/-/,}" > "$W/logs/f3/loao_eval_$isa.log" 2>&1 &
done
wait
echo done
