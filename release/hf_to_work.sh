#!/usr/bin/env bash
# Make a work dir (WORK) from a download of the dataset repository Mouatez/twinview-iot-malware.
# The code reads the layout of the original work dir: runs/, logs/, data/{build,full,features,e32}.
#   bash release/hf_to_work.sh <dataset download dir> <new work dir> [<group> ...]
# Without groups, it unpacks every experiment-outputs/*.tar.zst. With groups (for example
# main-models-random-split aggregates), it unpacks only these, plus training-views (the views dirs that every
# run config names); the script adds training-views when it is not given. Needs zstd and tar (nix-shell -p zstd).
# Model files (LoRA adapters, baseline models, hashed-MLP weights) are in the model repository Mouatez/twinview-lora,
# not in the dataset tars. Set MODELS=<download dir of the model repository> to link them into the run dirs:
#   runs/<run>/adapter -> MODELS/adapters/<group>/<run>/   runs/<run>/models/<f> -> MODELS/baselines/<group>/<run>/models/<f>
#   runs/<run>/model.pt -> MODELS/baselines/<group>/<run>/model.pt
# The figures and tables do not need them; xembed, explain, adv and the baselines' scoring do.
# Download: nix-shell nix/hf.nix --run "hf download Mouatez/twinview-lora --local-dir <dir>"
# Then: export WORK=<new work dir>
set -euo pipefail
HF=$(cd "${1:?dataset download dir}" && pwd)
W=${2:?new work dir}
shift 2
mkdir -p "$W"/data/build "$W"/data/full "$W"/data/features
W=$(cd "$W" && pwd)

# 1. Run dirs, logs and data/e32 from the experiment tars (split tars: the parts are joined first).
groups=("$@")
if [ ${#groups[@]} -eq 0 ]; then
  for f in "$HF"/experiment-outputs/*.tar.zst "$HF"/experiment-outputs/*.tar.zst.part-00; do
    [ -e "$f" ] || continue
    b=$(basename "$f"); groups+=("${b%%.tar.zst*}")
  done
else
  case " ${groups[*]} " in
    *" training-views "*) ;;
    *) echo "adding the group training-views (every run needs its views dir)"; groups=(training-views "${groups[@]}") ;;
  esac
fi
for g in "${groups[@]}"; do
  if [ -e "$HF/experiment-outputs/$g.tar.zst" ]; then
    zstd -dc "$HF/experiment-outputs/$g.tar.zst" | tar -x -C "$W"
  else
    cat "$HF/experiment-outputs/$g.tar.zst.part-"* | zstd -dc | tar -x -C "$W"
  fi
  echo "unpacked $g"
done

# 2. Metadata as links (read-only use) in the layout of the work dir.
ln -sfn "$HF/metadata/splits" "$W/data/build/splits"
for f in "$HF"/metadata/manifest/*; do ln -sfn "$f" "$W/data/build/$(basename "$f")"; done
for f in "$HF"/metadata/unit-sets/*; do ln -sfn "$f" "$W/data/full/$(basename "$f")"; done
ln -sfn "$HF/metadata/texts" "$W/data/full/atoms_full"
ln -sfn "$HF/metadata/features/baselines" "$W/data/full/baselines"
ln -sfn "$HF/metadata/inputs/SHA256SUMS" "$W/data/dataset_sha256.txt"
ln -sfn "$HF/metadata/spec" "$W/spec"
ln -sfn "$HF/metadata/env" "$W/env"
ln -sfn "$HF/metadata/release-manifests/release-v2-MANIFEST.json" "$W/MANIFEST.json"
mkdir -p "$W/hf" && ln -sfn "$HF/metadata/tokenizer/jina_tokenizer.json" "$W/hf/jina_tokenizer.json"
for t in static network; do
  [ -d "$W/data/features/$t" ] || zstd -dc "$HF/metadata/features/$t.tar.zst" | tar -x -C "$W/data/features"
done
# 3. Model files from the model repository (optional; MODELS=<dir>). Links only for run dirs that exist in W.
if [ -n "${MODELS:-}" ]; then
  M=$(cd "$MODELS" && pwd); n=0
  for d in "$M"/adapters/*/*/; do
    r=$(basename "$d"); [ -d "$W/runs/$r" ] || continue
    ln -sfn "${d%/}" "$W/runs/$r/adapter"; n=$((n + 1))
  done
  for d in "$M"/baselines/*/*/; do
    d=${d%/}; r=$(basename "$d"); [ -d "$W/runs/$r" ] || continue
    if [ -d "$d/models" ]; then
      mkdir -p "$W/runs/$r/models"
      for f in "$d"/models/*; do ln -sfn "$f" "$W/runs/$r/models/$(basename "$f")"; done
    fi
    for f in "$d"/*.pt; do [ -e "$f" ] && ln -sfn "$f" "$W/runs/$r/$(basename "$f")"; done
    n=$((n + 1))
  done
  echo "linked the model files of $n runs from $M"
fi
echo "work dir ready: export WORK=$W"
