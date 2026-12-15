#!/usr/bin/env bash
# E30/E31 add-on release on the GPU server. Public part: release-v2-addon-e30e31/ (E30 runs, E31 attack outputs, new docs,
# e30.json/e31.json), with MANIFEST.json, SHA256SUMS and a tar part. Restricted part: the edited binary copies of
# the problem-space check (ELF bytes), never public. Reuses src/full/release.py scan/sums/tar.
#   scripts/e31_release.sh
set -euo pipefail
W=${WORK:?set WORK to the work dir}
cd $W/code
export WORK=$W
ADD=$W/release-v2-addon-e30e31
RES=$W/release-v2-addon-restricted
TADD=$W/release_tar_addon
TRES=$W/release_tar_addon_restricted
rm -rf $ADD $RES
mkdir -p $ADD/runs/e30 $ADD/runs/e31 $ADD/docs $ADD/code $RES

# code at the release commit: $W/code is a synced copy (no .git); GIT_COMMIT names the commit and
# $W/code_addon.tar (git archive of that commit, made on the local repo) holds the code
cp $W/code/GIT_COMMIT $ADD/code/GIT_COMMIT
[[ -f $W/code_addon.tar ]] && tar -x -C $ADD/code -f $W/code_addon.tar

# E30 runs: views + T0/T1/T2/T3 + per-window eval (hard links; traces: config, split, emb, preds, e30win)
for d in $W/runs/*-xv-e30-* $W/runs/*-xv-views-e30-* $W/runs/*-xv-f-srand-mit-*; do
  [[ -d $d ]] || continue
  cp -al "$d" "$ADD/runs/e30/$(basename "$d")"
done

# E31 attack outputs: only the adv-* sub dirs of the srand and mitigation runs (not the whole run, which is in v2).
# The problem-space restricted binary copies go to the restricted part, not here.
for r in $W/runs/*-xv-f-srand-jv3-s[0-2] $W/runs/*-xv-f-srand-mit-jv3-s[0-2]; do
  [[ -d $r ]] || continue
  base=$(basename "$r")
  for sub in "$r"/adv-*; do
    [[ -d $sub ]] || continue
    name=$(basename "$sub")
    dst="$ADD/runs/e31/$base/$name"
    mkdir -p "$dst"
    if [[ $name == adv-problem* ]]; then
      # copy only the non-binary outputs; the restricted/ copies go to the restricted part
      for f in config.json metrics.json injected.json units.json; do [[ -e $sub/$f ]] && cp "$sub/$f" "$dst/"; done
      [[ -d $sub/cache ]] && cp -al "$sub/cache" "$dst/cache"
      if [[ -d $sub/restricted ]]; then
        mkdir -p "$RES/$base/$name"
        cp -al "$sub/restricted" "$RES/$base/$name/restricted"
      fi
    else
      cp -al "$sub"/* "$dst/" 2>/dev/null || true
    fi
  done
done

# docs and aggregates
for f in e30_windows.json e30_drift.md e31_adaptive.md threat_model.md; do
  [[ -e docs/full/$f ]] && cp docs/full/$f $ADD/docs/
done
mkdir -p $ADD/docs/full
for f in e30.json e31.json; do [[ -e docs/full/full/$f ]] && cp docs/full/full/$f $ADD/docs/full/; done

cat > $ADD/README.md <<'MD'
# Add-on to release-v2: E30 time drift and E31 adaptive attacker

- `docs/`: method and results (`e30_drift.md`, `e31_adaptive.md`, `threat_model.md`, `e30_windows.json`) and the
  aggregates `docs/full/full/e30.json`, `docs/full/full/e31.json`.
- `runs/e30/`: the E30 views and T0-T3 runs (config with commit and seed, split hash lists, embeddings, per-window
  metrics `e30win/`), and the E31 mitigation runs (`*-xv-f-srand-mit-*`).
- `runs/e31/<run>/`: the attack outputs of the S-rand v2 seed runs and the mitigation runs. The reported results
  are in `adv-v2-<attack>/` (token budget, exact re-score greedy, deduplicated items) and `adv-problem-v3/`.
  `adv-A4/` is the network attack. The older `adv-A0..Ar/` and `adv-problem(-v2)/` dirs are earlier versions with
  known faults (item budget, duplicated items); they are kept as traces only.
- `code/`: the code at the commit in `code/GIT_COMMIT`.
The edited binary copies of the problem-space check are not here (restricted part, GPU server only).
MD

# MANIFEST of the add-on runs
python3 - "$ADD" <<'PY'
import json, sys, glob, os, time
add = sys.argv[1]
runs = {}
for d in sorted(glob.glob(f"{add}/runs/e30/*")):
    cfg = os.path.join(d, "config.json")
    if os.path.exists(cfg):
        c = json.load(open(cfg))
        runs[os.path.basename(d)] = {"git": c.get("git"), "seed": c.get("seed"), "kind": c.get("kind"),
                                     "parent_run": c.get("parent_run"), "init_adapter": c.get("init_adapter")}
M = {"kind": "e30e31-addon", "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
     "git": open(f"{add}/code/GIT_COMMIT").read().strip(), "n_e30_runs": len(runs), "runs": runs,
     "note": "Add-on to release-v2: E30 time drift and E31 adaptive attacker. The edited binary copies of the "
             "problem-space check are in the restricted add-on part only (malware bytes)."}
json.dump(M, open(f"{add}/MANIFEST.json", "w"), indent=1, sort_keys=True)
print("MANIFEST runs:", len(runs))
PY

# scan (public part must have no ELF/pcap/zip/secret), sums, tar
nix-shell nix/cpu.nix --run "python -I src/full/release.py scan --out $ADD"
nix-shell nix/cpu.nix --run "python -I src/full/release.py sums --out $ADD"
nix-shell nix/cpu.nix --run "python -I src/full/release.py tar --out $ADD --tar $TADD --part-gb 45"

# restricted part: README + sums + tar (no scan: it holds ELF on purpose)
if [[ -n "$(ls -A $RES 2>/dev/null)" ]]; then
  cat > $RES/README.md <<'MD'
# Restricted add-on (E31 problem-space check)

Pristine COPIES of the malware binaries used in the E31 problem-space check (`adv-problem/restricted/<md5>.elf`).
They hold malware bytes. They stay on the GPU server and are never in the public release. Do not execute them.
MD
  nix-shell nix/cpu.nix --run "python -I src/full/release.py sums --out $RES"
  nix-shell nix/cpu.nix --run "python -I src/full/release.py tar --out $RES --tar $TRES --part-gb 45"
fi
echo "add-on: $ADD ; restricted: $RES"
du -sh $ADD $RES 2>/dev/null
