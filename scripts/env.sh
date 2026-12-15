# GPU environment. Use from the root of a clone:  export WORK=<work dir>; source scripts/env.sh
# Sets HF_HOME, offline mode, TMPDIR, host driver libs, and $PY (a fixed nix python with torch cu128, from flake.nix).
# Rebuild the python after a flake.nix change:  FEAS_REBUILD=1 source scripts/env.sh
# Base model, once (needs network; about 1 GB into $WORK/hf):
#   HF_HUB_OFFLINE=0 $PY -I src/feas/model.py download
# It fetches jinaai/jina-code-embeddings-0.5b at the pinned revision (src/feas/model.py, REVISION).
# The tokenizer file $WORK/hf/jina_tokenizer.json comes from the dataset (release/hf_to_work.sh).
export WORK=${WORK:?set WORK to the work dir}
export CODE=${CODE:-$PWD}
[[ -f $CODE/flake.nix ]] || echo "env.sh: no flake.nix in $CODE (source it from the repository root or set CODE)" >&2
export RUNS=${RUNS:-$WORK/runs}
export HF_HOME=$WORK/hf
# Offline after the model download (src/feas/model.py download sets HF_HUB_OFFLINE=0 for itself).
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=$HF_HUB_OFFLINE
export TMPDIR=$WORK/tmp
export XDG_CACHE_HOME=$WORK/tmp/cache
export TOKENIZERS_PARALLELISM=false
export NIXPKGS_ALLOW_UNFREE=1
# GPUs for the queue scripts (scripts/sweep.sh, study/probes.py): set FEAS_GPUS=<list>, for example 0,1.
export FEAS_GPUS=${FEAS_GPUS:-0}
mkdir -p "$WORK"/{hf,runs,logs,tmp/cache,driver}

# Host driver libs only (no host glibc): torch-bin dlopens libcuda.so.1 and libnvidia-ml.so.1.
for f in libcuda.so.1 libnvidia-ml.so.1 libnvidia-ptxjitcompiler.so.1; do
  [[ -e /lib/x86_64-linux-gnu/$f && ! -e $WORK/driver/$f ]] && ln -s "/lib/x86_64-linux-gnu/$f" "$WORK/driver/$f"
done
export LD_LIBRARY_PATH=$WORK/driver

if [[ ! -x $WORK/gpy/bin/python3 || -n ${FEAS_REBUILD:-} ]]; then
  echo "env.sh: building the GPU python from $CODE/flake.nix" >&2
  nix --extra-experimental-features 'nix-command flakes' build "path:$CODE#gpu-python" -o "$WORK/gpy" || echo "env.sh: nix build FAILED" >&2
fi
export PY=$WORK/gpy/bin/python3
export PYTHONPATH=$CODE/src
