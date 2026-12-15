#!/usr/bin/env bash
# E30 + E31 + E32 add-on release on the GPU server (replaces the stopped e30e31 build; that partial build and release-v2 are
# not touched). Public part: release-v2-addon-e30e32/ with MANIFEST.json, SHA256SUMS and tar parts. Restricted part:
# the pristine binary copies of the problem-space checks (ELF bytes), GPU server only. Reuses src/full/release.py.
#   bash scripts/e32_release.sh      (needs $W/code_addon.tar = git archive of the commit in $W/code/GIT_COMMIT)
set -euo pipefail
W=${WORK:?set WORK to the work dir}
cd $W/code
export WORK=$W
ADD=$W/release-v2-addon-e30e32
RES=$W/release-v2-addon-e30e32-restricted
TADD=$W/release_tar_addon_e30e32
TRES=$W/release_tar_addon_e30e32_restricted
for d in $ADD $RES $TADD $TRES; do [[ -e $d ]] && { echo "$d exists; not overwritten" >&2; exit 1; }; done
mkdir -p $ADD/runs/e30 $ADD/runs/e31 $ADD/runs/e32 $ADD/runs/checks $ADD/docs/full $ADD/code $ADD/data $ADD/logs $RES

# code at the release commit
cp $W/code/GIT_COMMIT $ADD/code/GIT_COMMIT
tar -x -C $ADD/code -f $W/code_addon.tar

# E30 runs (views, T1-T3, e30win*), the E31 mitigation runs and views, the E32 D2 run dirs: hard links
for d in $W/runs/*-xv-e30-* $W/runs/*-xv-views-e30-* $W/runs/*-xv-f-srand-mit-* $W/runs/*-xv-views-f-srand-mit; do
  [[ -d $d ]] && cp -al "$d" "$ADD/runs/e30/$(basename "$d")"
done
for d in $W/runs/*-xv-e32-d2-*; do [[ -d $d ]] && cp -al "$d" "$ADD/runs/e32/$(basename "$d")"; done
# checks: E30 evalwin recompute, E31 mitigation recompute, E32 attack recompute
for d in $W/runs/*-e30-recompute $W/runs/*-e31-mit-recompute $W/runs/*-e32-recompute-adv; do
  [[ -d $d ]] && cp -al "$d" "$ADD/runs/checks/$(basename "$d")"
done

# E31/E32 attack outputs (adv-*) and E32 defence outputs (def-*) of the S-rand and mitigation seed runs.
# The problem-space pristine copies (restricted/ ELF) go to the restricted part only.
for r in $W/runs/*-xv-f-srand-jv3-s[0-2] $W/runs/*-xv-f-srand-mit-jv3-s[0-2]; do
  [[ -d $r ]] || continue
  base=$(basename "$r")
  for sub in "$r"/adv-* "$r"/def-*; do
    [[ -d $sub ]] || continue
    name=$(basename "$sub")
    dst="$ADD/runs/e31/$base/$name"
    [[ $name == def-* ]] && dst="$ADD/runs/e32/$base/$name"
    mkdir -p "$dst"
    if [[ $name == adv-problem* ]]; then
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

# E32 item table (unique static items: group, key, value, one-item text; text only), logs, docs
cp -al $W/data/full/e32 $ADD/data/e32
for l in e30 e31 e32; do [[ -d $W/logs/$l ]] && cp -a $W/logs/$l $ADD/logs/$l; done
for f in e30_windows.json e30_drift.md e31_adaptive.md threat_model.md report_full.md; do
  [[ -e docs/full/$f ]] && cp docs/full/$f $ADD/docs/
done
for f in e30.json e31.json; do cp docs/full/full/$f $ADD/docs/full/; done

cat > $ADD/README.md <<'MD'
# Add-on to release-v2: E30 time drift, E31 adaptive attacker, E32 defences

- `docs/`: method and results (`e30_drift.md`, `e31_adaptive.md` with the E32 defences in §6, `threat_model.md`,
  `report_full.md`, `e30_windows.json`) and the aggregates `docs/full/full/e30.json`, `docs/full/full/e31.json`.
- `runs/e30/`: E30 views and T1-T3 runs (config with commit and seed, split hash lists, embeddings, per-window
  metrics and raw per-unit outputs `e30win*/`), and the E31 mitigation runs and views.
- `runs/e31/<run>/adv-*`: attack outputs. Reported: `adv-v2-<attack>/` (E31, undefended), `adv-e32-<defence>-<attack>/`
  (E32), `adv-A4/` (network), `adv-problem-v3/` and `adv-e32-problem-<defence>/` (problem space). Kept as traces
  only: `adv-A0..Ar/`, `adv-problem/`, `adv-problem-v2/` (first versions with known faults).
- `runs/e32/`: the D2 run dirs (`*-xv-e32-d2-*`) and the defence outputs `def-*` per seed run (item embeddings,
  D1/D1g heads and scores, clean metrics, OR combinations, monotonicity test, A3 removal, D1g bound).
- `runs/checks/`: recompute results (E30 evalwin, E31 mitigation xeval, E32 attack metrics): all identical.
- `data/e32/`: the unique static item table of E32 (text only).
- `logs/`: logs of E30, E31, E32. `code/`: the code at the commit in `code/GIT_COMMIT`.
The pristine binary copies of the problem-space checks are not here (restricted part, GPU server only).
No sample was executed in any experiment.
MD

python3 - "$ADD" <<'PY'
import json, sys, glob, os, time
add = sys.argv[1]
runs = {}
for d in sorted(glob.glob(f"{add}/runs/e30/*") + glob.glob(f"{add}/runs/e32/*-xv-e32-d2-*")):
    cfg = os.path.join(d, "config.json")
    if os.path.exists(cfg):
        c = json.load(open(cfg))
        runs[os.path.basename(d)] = {"git": c.get("git"), "seed": c.get("seed"), "kind": c.get("kind"),
                                     "parent_run": c.get("parent_run"), "init_adapter": (c.get("args") or {}).get("init_adapter")}
M = {"kind": "e30e31e32-addon", "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
     "git": open(f"{add}/code/GIT_COMMIT").read().strip(), "n_runs": len(runs), "runs": runs,
     "note": "Add-on to release-v2: E30 time drift, E31 adaptive attacker, E32 defences. The pristine binary copies "
             "of the problem-space checks are in the restricted add-on part only (malware bytes)."}
json.dump(M, open(f"{add}/MANIFEST.json", "w"), indent=1, sort_keys=True)
print("MANIFEST runs:", len(runs))
PY

nix-shell nix/cpu.nix --run "python -I src/full/release.py scan --out $ADD"
nix-shell nix/cpu.nix --run "python -I src/full/release.py sums --out $ADD"
nix-shell nix/cpu.nix --run "python -I src/full/release.py tar --out $ADD --tar $TADD --part-gb 45"

if [[ -n "$(ls -A $RES 2>/dev/null)" ]]; then
  cat > $RES/README.md <<'MD'
# Restricted add-on (E31/E32 problem-space checks)

Pristine COPIES of the malware binaries used in the problem-space checks (`adv-problem*/restricted/<md5>.elf`).
They hold malware bytes. They stay on the GPU server and are never in the public release. Do not execute them.
MD
  nix-shell nix/cpu.nix --run "python -I src/full/release.py sums --out $RES"
  nix-shell nix/cpu.nix --run "python -I src/full/release.py tar --out $RES --tar $TRES --part-gb 45"
fi
echo "add-on: $ADD ; restricted: $RES"
du -sh $ADD $RES $TADD $TRES 2>/dev/null
