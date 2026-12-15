# F3 generalization runs: unit sets v2, views, encoders

Date: 2026-12-05 (start), closed 2026-12-09 (F8). Work dir: `$WORK` (`W`).
Code: `src/full/stage3_set.py` (`--fw-from`), `src/full/h0_sets.py` (checks for `--fw-from` sets), `src/full/xv_views.py` (`--train-frac`), `src/full/train_xv.py`, `src/full/xeval.py`, `src/full/xagg.py`, `src/full/xhead.py`, queue `scripts/xv_pool.sh`.
Scripts on the GPU server: `tmp/f3/{build_sets,views,queue}.sh`. Logs: `logs/f3/`, `logs/xv-<run>.log`, `queue/gpu.txt.log`.

## 1. Unit sets v2 (`data/full/set_<name>_v2.json`)

F0 found 22–26 split-v2 iotfw TLSH groups in two parts in the P0-based sets (S-time, S-unk, LOFO, LOAO, S-runsplit). These sets kept the P0 iotfw parts.
The v2 sets replace the iotfw side with the S-rand v2 iotfw parts of `data/full/set_srand.json`. The paired, iotmal and msrc sides do not change (checked: identical id lists).

Command (GPU server, `nix-shell nix/cpu.nix`, per split):

    WORK=$W python -I src/full/stage3_set.py --split <split> --fw 14000 --mal 14000 --fw-eval 3000 --mal-eval 3000 \
      --mal-fill --fw-from $W/data/full/set_srand.json --out $W/data/full/set_<name>_v2.json

Rule of `--fw-from`: in train and val, an iotfw id stays only if its ISA is in the split's own iotfw ISAs of that part. LOAO removes the left-out ISA there. Test keeps all 3 000 iotfw units.

| set | iotfw train / val / test | iotfw removed (left-out ISA, train / val) |
|---|---|---|
| `stime_v2`, `sunk_v2`, `lofo-mirai_v2`, `lofo-tsunami_v2`, `loao-m68k-sh4_v2`, `srunsplit_v2` | 14 000 / 3 000 / 3 000 | – |
| `loao-arm_v2` | 9 871 / 2 056 / 3 000 | arm 4 129 / 944 |
| `loao-mips_v2` | 9 871 / 2 057 / 3 000 | mips 4 129 / 943 |
| `loao-mipsel_v2` | 9 871 / 2 057 / 3 000 | mipsel 4 129 / 943 |
| `loao-ppc_v2` | 13 392 / 2 900 / 3 000 | ppc 608 / 100 |
| `loao-x86_v2` | 13 216 / 2 931 / 3 000 | x86 784 / 69 |
| `loao-x86_64_v2` | 13 779 / 2 999 / 3 000 | x86_64 221 / 1 |

The P0 LOAO sets sampled 14 000 iotfw units from the other ISAs. The v2 sets do not fill the removed units again, because a fill would need iotfw units outside the S-rand v2 parts. The benign train side of LOAO arm, mips and mipsel is therefore 30 % smaller.

H0 (`h0_sets.py` on the 12 v2 sets, `data/full/h0_sets_v2.json`, log `logs/f3/h0_sets_v2.log`): **pass** on all 12 sets (0 errors). Split-v2 iotfw TLSH groups in two parts: 0 in every set (F0: 22–26). Atom coverage: 0 missing static units, 0 missing runs. With `--fw-from`, `h0_sets.py` checks the iotfw parts against the S-rand v2 set and counts a split-v2 iotfw group in two parts as an error.

## 2. Views

Script: `$W/tmp/f3/views.sh` (CPU env, `STUDY_ATOMS=$W/data/full/atoms_full`). Spec v1, `--k 4 --train-only msrc`.
1. One views dir per v2 set: `runs/2026-12-05-22{20..55}-xv-views-f-{stime,sunk,lofo-mirai,lofo-tsunami,loao-*}`.
2. Training size: `xv-views-f-srand-frac{0.125,0.25,0.5}` (S-rand v2 set, `--train-frac`: only the paired train part shrinks).
3. Run split: `runs/2026-12-05-2210-xv-views-f-srunsplit` (`src/full/xv_views_runsplit.py`: the pcap runs of one binary can fall in two parts).

Units per views dir (static / network):

| views | train | val | test |
|---|---:|---:|---:|
| f-stime | 29 438 / 938 | 5 149 / 548 | 10 952 / 6 829 |
| f-sunk | 31 901 / 4 332 | 6 372 / 1 015 | 9 141 / 4 880 |
| f-lofo-mirai | 19 645 / 6 479 | 4 629 / 1 827 | 9 999 / 6 630 |
| f-lofo-tsunami | 35 997 / 9 665 | 7 390 / 2 252 | 7 703 / 2 961 |
| f-srunsplit | 37 273 / 10 480 | 7 894 / 2 246 | 7 989 / 2 246 |
| f-srand-frac0.125 | 4 517 / 1 208 | 7 427 / 2 289 | 7 564 / 2 835 |

## 3. Training and evaluation passes

Training: GPU queue (`$W/tmp/f3/queue.sh`, `scripts/xv_pool.sh`), recipe jv3: `train_xv.py --steps 1500 --eval-every 100 --patience 5 --seed <k>`.
Seeds: S-time, S-unk, LOFO mirai, LOFO tsunami: 3 (s0..s2). LOAO (7), training size (3) and run split: 1 (s0).

| group | run dirs (`$W/runs/`) | passes |
|---|---|---|
| S-time | `2026-12-07-0840`, `-1944`, `-2328-xv-f-stime-jv3-s{0,1,2}` | `xeval` val, `xeval-2` test (`--no-xfit`) |
| S-unk | `2026-12-07-1059`, `-2005`, `-2348-xv-f-sunk-jv3-s{0,1,2}` | `xeval` val, `xeval-2` test |
| LOFO mirai | `2026-12-07-1136-…-s0`, `2026-12-07-2031-…-s1`, `2026-12-08-0006-…-s2` | s0: `xeval-3` val, `xeval-4` test; s1, s2: `xeval` test, `xeval-2` val (`--open-set --left-out mirai --label-sets fam5,fam3`, `$W/tmp/f3/xeval_fix.sh`) |
| LOFO tsunami | `2026-12-07-1142-…-s0`, `2026-12-07-2322-…-s1`, `2026-12-08-0049-…-s2` | s0: `xeval` val, `xeval-2` test (no open set), F8: `xeval-3` val and `xeval-4` test with `--open-set --left-out tsunami`; s1, s2: `xeval` val, `xeval-2` test (open set) |
| LOAO | `2026-12-07-{1157,1258,1321,1326,1403,1722,1731}-xv-f-loao-{arm,mips,mipsel,ppc,x86,x86_64,m68k-sh4}-jv3-s0` | `xeval` val; `xeval-2`, `xeval-3` test with `--loao <isa>` (`$W/tmp/f3/xeval_fix.sh` and `scripts/f3_loao_eval.sh`; m68k-sh4: `xeval-2` with `--loao m68k,sh4` (used), `xeval-3` sh4 only, `xeval-4` m68k only) |
| training size | `2026-12-07-{1822,1823,1923}-xv-f-srand-frac{0.125,0.25,0.5}-jv3-s0` | `xeval` val, `xeval-2` test |
| run split | `2026-12-08-0144-xv-f-srunsplit-jv3-s0` | `xeval` val, `xeval-2` test |
| aggregates | `2026-12-08-19{05,12,14,16}-xv-agg-f3-{frac*,srunsplit,lofo-tsunami,sunk,stime}` | `xagg.py` (cluster bootstrap) |

Notes:
1. LOFO mirai s0: the first `xeval` and `xeval-2` dirs have no `metrics.json` (the pool could not run them: fam2 has no mirai in fit). `xeval-3` / `xeval-4` replace them. The empty dirs stay as they are.
2. LOFO tsunami s0: the open-set pass was missing in F3. F8 added it (`scripts/f8_jobs.sh lofo`, same args as s1 and s2). E12 static k10 AUROC of s0: 0.984 (proto 0.918); network k10 0.852 (proto 0.851). T5 now has 3 seeds for tsunami.
3. F7/F8 recompute covers the test pass of the lowest seed per group (`recompute.py --select sample`), including LOFO mirai s0 `xeval-4` and LOFO tsunami s0 `xeval-4` (F8, `docs/full/f8_close.md`).

## 4. Test values (fixed downstream models)

Script: `scripts/f3_summary.py` on the newest full test pass (LOAO: the `loao` key of the LOAO pass: test malware of the left-out ISA only).
Models are fixed here (D-ss lr, D-ps proto-q100, F-ss/F-pp/F-sp lgbm, F-ps cproto; fam3 macro-F1; R same-ISA MRR). The paper tables (T5) use the val-chosen models, so some cells differ.
In the LOFO rows, the left-out family is in the fam3 test labels but not in fit: the family values are not comparable with the other rows.

| group | runs (test pass) | D-ss F1 | D-ss AUROC | D-ps F1 | F-ss | F-pp | F-sp | F-ps | R s2p | R p2s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f-srand-jv3 (5) | 2026-12-05-2157/xeval-2, 2026-12-05-2157/xeval-2, 2026-12-05-2158/xeval-2, 2026-12-05-2158/xeval-2, 2026-12-05-2158/xeval-2 | 0.999 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.000 | 0.941 ± 0.009 | 0.907 ± 0.033 | 0.924 ± 0.015 | 0.877 ± 0.015 | 0.250 ± 0.005 | 0.278 ± 0.006 |
| f-stime-jv3 (3) | 2026-12-07-0840/xeval-2, 2026-12-07-1944/xeval-2, 2026-12-07-2328/xeval-2 | 0.978 ± 0.004 | 0.997 ± 0.001 | 0.989 ± 0.003 | 0.467 ± 0.112 | 0.271 ± 0.031 | 0.285 ± 0.062 | 0.481 ± 0.048 | 0.019 ± 0.003 | 0.020 ± 0.001 |
| f-sunk-jv3 (3) | 2026-12-07-1059/xeval-2, 2026-12-07-2005/xeval-2, 2026-12-07-2348/xeval-2 | 0.998 ± 0.001 | 1.000 ± 0.000 | 0.993 ± 0.001 | 0.936 ± 0.009 | 0.899 ± 0.003 | 0.906 ± 0.004 | 0.867 ± 0.013 | 0.118 ± 0.006 | 0.114 ± 0.006 |
| f-lofo-mirai-jv3 (3) | 2026-12-07-1136/xeval-4, 2026-12-07-2031/xeval, 2026-12-08-0006/xeval | 0.981 ± 0.009 | 1.000 ± 0.000 | 0.993 ± 0.005 | 0.145 ± 0.014 | 0.531 ± 0.007 | 0.528 ± 0.012 | 0.132 ± 0.001 | 0.153 ± 0.006 | 0.164 ± 0.001 |
| f-lofo-tsunami-jv3 (3) | 2026-12-07-1142/xeval-4, 2026-12-07-2322/xeval-2, 2026-12-08-0049/xeval-2 | 0.999 ± 0.001 | 1.000 ± 0.000 | 0.997 ± 0.001 | 0.623 ± 0.001 | 0.561 ± 0.017 | 0.554 ± 0.023 | 0.583 ± 0.015 | 0.235 ± 0.006 | 0.253 ± 0.014 |
| f-srunsplit-jv3 (1) | 2026-12-08-0144/xeval-2 | 0.999 | 1.000 | 0.996 | 0.970 | 0.973 | 0.986 | 0.938 | 0.400 | 0.448 |
| f-srand-frac0.125-jv3 (1) | 2026-12-07-1822/xeval-2 | 0.997 | 1.000 | 0.998 | 0.891 | 0.760 | 0.861 | 0.788 | 0.137 | 0.138 |
| f-srand-frac0.25-jv3 (1) | 2026-12-07-1823/xeval-2 | 0.998 | 1.000 | 0.998 | 0.912 | 0.727 | 0.832 | 0.838 | 0.189 | 0.218 |
| f-srand-frac0.5-jv3 (1) | 2026-12-07-1923/xeval-2 | 0.999 | 1.000 | 0.998 | 0.936 | 0.844 | 0.907 | 0.853 | 0.201 | 0.221 |
| f-loao-arm-jv3 (1) | 2026-12-07-1157/xeval-3 | 0.963 | 1.000 | 0.979 | 0.954 | 0.944 | 0.928 | 0.889 | 0.104 | 0.120 |
| f-loao-mips-jv3 (1) | 2026-12-07-1258/xeval-3 | 0.999 | 1.000 | 0.997 | 0.955 | 0.978 | 0.977 | 0.879 | 0.154 | 0.153 |
| f-loao-mipsel-jv3 (1) | 2026-12-07-1321/xeval-3 | 0.999 | 1.000 | 0.995 | 0.946 | 0.933 | 0.930 | 0.899 | 0.145 | 0.160 |
| f-loao-ppc-jv3 (1) | 2026-12-07-1326/xeval-3 | 0.981 | 1.000 | 0.997 | 0.991 | 0.962 | 0.937 | 0.953 | 0.193 | 0.226 |
| f-loao-x86-jv3 (1) | 2026-12-07-1403/xeval-3 | 0.999 | 0.999 | 0.999 | 0.956 | 0.929 | 0.907 | 0.950 | 0.130 | 0.150 |
| f-loao-x86_64-jv3 (1) | 2026-12-07-1722/xeval-3 | 0.997 | 1.000 | 0.993 | 0.874 | 0.851 | 0.869 | 0.911 | 0.219 | 0.247 |
| f-loao-m68k-sh4-jv3 (1) | 2026-12-07-1731/xeval-2 | 0.999 | 1.000 | 0.997 | 0.805 | – | – | 0.690 | – | – |

## 5. Results in short

1. Time (S-time): detection stays high (D-ss F1 0.978, D-ps 0.989). Family and retrieval fall strongly (F-ss 0.47, R 0.02). See T5 and F11.
2. VT-unknown (S-unk): detection and family stay at the S-rand level. R falls to 0.12 (the gallery holds mostly VT-unknown runs). E19 block: T8 (YARA U2(c) in F8).
3. LOFO: detection stays (D-ss AUROC 1.000). The open-set score separates the left-out family (static k10 AUROC 0.978 mirai, 0.984 tsunami; T5).
4. LOAO: detection stays (AUROC ≥ 0.999). Family and R drop for some ISAs (arm, x86_64, m68k+sh4); T5.
5. Training size: D-ss is flat; F-pp, F-ps and R grow with the paired train size (F12).
6. Run split: a split by run inflates R (+0.15) and F-ps (+0.06) against the split by binary (T7).
