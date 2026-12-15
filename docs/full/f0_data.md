# F0 data: full-phase unit sets, extra lists, atom cache, H0

Date: 2026-12-05. Seed 0. Work dir: `$WORK` (`W`). CPU only, except one GPU dry run.
Code: `src/full/stage3_set.py` (new flags), `src/full/f0_extra.py`, `src/full/study/bridge.py` (new flags), `src/full/study/atoms.py`, `src/full/h0_sets.py`.
Code commit on the GPU server: `b124e9f` (`code/GIT_COMMIT`). Logs: `logs/f0/`.
The old files `data/study/stage3_set.json` and `data/study/atoms_v3` are not changed.

Decision: **go** for F1. H0 passes on all 14 unit sets. The atom cache covers all units (0 failures). The F1 pipeline (views + `train_xv.py`) runs on the new sets.

## 1. Commands

Run on the GPU server from `$W/code`, in `nix-shell nix/cpu.nix`, with `WORK=$W`:

1. Unit sets (one per split; the script refuses to overwrite a file other than the default):
   `python -I src/full/stage3_set.py --split <split> --fw 14000 --mal 14000 --fw-eval 3000 --mal-eval 3000 --mal-fill --out $W/data/full/set_<name>.json`
2. Extra lists: `python -I src/full/f0_extra.py extra`
3. Union list: `python -I src/full/f0_extra.py union $W/data/full/set_*.json $W/data/full/extra/*.json` → `data/full/units_all.json`
4. Bridge: `python -I src/full/study/bridge.py build --dsmall $W/data/full/units_all.json --pair-unpacked --jobs 80 --report $W/logs/f0/bridge_build_full.json`
5. Atoms: `STUDY_ATOMS=$W/data/full/atoms_full python -I src/full/study/atoms.py build --dsmall $W/data/full/units_all.json --jobs 80 --atoms <22 atoms of atoms_v3>`
6. H0: `STUDY_ATOMS=$W/data/full/atoms_full python -I src/full/h0_sets.py $W/data/full/set_*.json --extra $W/data/full/extra/*.json --jobs 60 --out $W/data/full/h0_sets.json`
7. Views: the "Final config" command of `contrastive.md`, with `STUDY_ATOMS=$W/data/full/atoms_full`, `--dsmall $W/data/full/set_srand.json --name f-srand` (split and groups `s-rand-v2.json`), and `set_scamp.json --name f-scamp` (split and groups `s-camp.json`).

Scripts: `tmp/f0/{build_sets,atoms_full,views,dry}.sh`. Logs: `logs/f0/{sets,atoms_full,h0_sets,views,dry_srand}.log`.

New flags (the defaults keep the old behaviour; a run with the defaults gives the same parts as `data/study/stage3_set.json`):

| script | flag | effect |
|---|---|---|
| `stage3_set.py` | `--out` | output path; counts go to `<stem>_counts.json` |
| | `--fw-eval`, `--mal-eval` | val and test quotas (default: `--fw`/`--mal` × 15/70) |
| | `--mal-fill` | fill a short iotmal part from the other seen scan years of the same part (non-mirai first, then mirai, round robin over nd_group) |
| `bridge.py` | `--pair-unpacked` | an `iotmalx_unpacked` unit reads the member of its packed pair; the static `upx -d` unpacks it; the JSON key is the unpacked sha256 |
| | `--report` | path of the build summary (default `data/study/bridge/_build.json`) |

The set also copies non-corpus split keys (`paired_run` of S-runsplit) and records the split sha256.

## 2. Unit sets (`data/full/set_<name>.json`)

Rules as in `stage3_data.md` §2: paired and msrc = all of the part; iotfw = ISA, then fw_source, then image-group balanced sample; iotmal = seen pool, scan year 2019–2020, all non-mirai + mirai round robin over nd_group. Quotas: iotfw and iotmal 14 000 / 3 000 / 3 000.

| set | split | paired | iotmal | msrc | iotfw |
|---|---|---|---|---|---|
| `srand` | s-rand-v2 | 7 270 / 1 681 / 1 717 | 14 000 / 2 746 / 2 847 | 868 / 196 / 224 | 14 000 / 3 000 / 3 000 |
| `scamp` | s-camp | 8 047 / 1 309 / 1 312 | 14 000 / 2 835 / 3 000 | 868 / 196 / 224 | 14 000 / 3 000 / 3 000 |
| `stime` | s-time | 570 / 430 / 4 952 | 14 000 / 1 719 / 3 000 | 868 / 196 / 224 | 14 000 / 3 000 / 3 000 |
| `sunk` | s-unk | 3 033 / 658 / 3 294 | 14 000 / 2 714 / 2 847 | 868 / 196 / 224 | 14 000 / 3 000 / 3 000 |
| `lofo-mirai` | lofo-mirai | 5 237 / 1 402 / 3 999 | 240 / 227 / 3 000 | 168 / 28 / 1 092 | 14 000 / 3 000 / 3 000 |
| `lofo-tsunami` | lofo-tsunami | 7 129 / 1 655 / 1 818 | 14 000 / 2 735 / 2 885 | 868 / 196 / 224 | 14 000 / 3 000 / 3 000 |
| `loao-arm` | loao-arm | 4 864 / 1 367 / 4 437 | 14 000 / 2 072 / 3 000 | 744 / 168 / 224 | 12 490 / 2 858 / 3 000 |
| `loao-mips` | loao-mips | 6 135 / 1 349 / 3 184 | 14 000 / 2 679 / 3 000 | 744 / 168 / 224 | 12 379 / 2 682 / 3 000 |
| `loao-mipsel` | loao-mipsel | 5 946 / 1 436 / 3 286 | 14 000 / 2 582 / 3 000 | 744 / 168 / 224 | 14 000 / 2 899 / 3 000 |
| `loao-ppc` | loao-ppc | 6 635 / 1 359 / 2 674 | 14 000 / 2 590 / 3 000 | 744 / 168 / 224 | 14 000 / 3 000 / 3 000 |
| `loao-x86` | loao-x86 | 6 076 / 1 401 / 3 191 | 14 000 / 2 475 / 3 000 | 744 / 168 / 224 | 14 000 / 3 000 / 3 000 |
| `loao-x86_64` | loao-x86_64 | 6 694 / 1 493 / 2 481 | 14 000 / 2 746 / 2 847 | 868 / 196 / 224 | 14 000 / 3 000 / 3 000 |
| `loao-m68k-sh4` | loao-m68k-sh4 | 7 270 / 1 681 / 1 717 | 14 000 / 1 332 / 3 000 | 620 / 140 / 224 | 14 000 / 3 000 / 3 000 |
| `srunsplit` | s-runsplit | 8 405 / 2 148 / 2 142 (runs 10 480 / 2 246 / 2 246) | 14 000 / 2 746 / 2 847 | 868 / 196 / 224 | 14 000 / 3 000 / 3 000 |

Values are train / val / test. The counts per corpus × part × ISA / fw_source / family and the quota log are in `data/full/set_<name>_counts.json` (`quota`: pool, 2019–2020 rows, shortfall, fill per scan year).

Shortfalls:
1. iotmal val and test are below 3 000 when the whole seen pool of the part is smaller. Example: S-rand v2 val has 2 746 seen rows in all; the 2019–2020 rows give 1 547 and the fill gives 1 199 (all of the part). The fill takes 2021–2022 rows.
2. S-time keeps its rule: val has only 2019–2020 rows (1 719, no fill rows exist), and test is all fill from 2021–2022 (3 000).
3. LOFO mirai: iotmal train and val keep only non-mirai rows (240 / 227); the split moves all mirai groups to test.
4. LOAO arm and mips: the split drops the iotfw of the left-out ISA from train and val, so iotfw train has 12 490 and 12 379.
5. LOAO test iotmal is a sample of 3 000 from the whole test part (left-out ISA and S-rand test rows). Select the left-out ISA in the evaluation.
6. S-runsplit is leaky by design: a paired binary can be in two parts. `xv_views.py` keeps one part per binary (`load_dsmall`), so S-runsplit needs a run-level view builder before E21.

ISA counts (S-rand v2 set; S-camp is similar, see its counts file):

| corpus | part | arm | mips | mipsel | ppc | x86 | x86_64 | m68k | sh4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| paired | train | 2 406 | 1 135 | 1 324 | 635 | 1 194 | 576 | – | – |
| paired | val | 314 | 332 | 245 | 322 | 280 | 188 | – | – |
| paired | test | 318 | 933 | 157 | 66 | 162 | 81 | – | – |
| iotmal | train | 3 139 | 1 725 | 1 816 | 1 603 | 1 699 | – | 1 987 | 2 031 |
| iotmal | val | 674 | 67 | 164 | 156 | 271 | – | 688 | 726 |
| iotmal | test | 625 | 196 | 177 | 128 | 274 | – | 713 | 734 |
| iotfw | train | 4 129 | 4 129 | 4 129 | 608 | 784 | 221 | – | – |
| iotfw | val | 944 | 943 | 943 | 100 | 69 | 1 | – | – |
| iotfw | test | 1 104 | 1 104 | 501 | 88 | 203 | 0 | – | – |
| msrc | each part | 124 / 28 / 32 per ISA (7 ISAs, no x86_64) | | | | | | | |

iotfw sources, S-rand v2 set: train vendor 4 287, firmae 3 803, openwrt 3 503, archiveorg 2 407; test firmae 921, vendor 883, archiveorg 792, openwrt 404.

Families (S-rand v2 set; test = counts only):

| corpus | train | val | test |
|---|---|---|---|
| paired | gafgyt 3 268, mirai 1 407, tsunami 137, other 15, none 2 443 | gafgyt 936, mirai 227, tsunami 17, hajime 11, none 490 | gafgyt 780, mirai 289, tsunami 12, hajime 18, other 5, none 613 |
| iotmal | mirai 13 744, gafgyt 142, tsunami 30, none 84 | mirai 2 511, gafgyt 222, tsunami 11, none 2 | mirai 2 510, gafgyt 303, tsunami 6, none 28 |

The iotmal fill rows bring more gafgyt into val and test than in train. iotmal stays mostly mirai.

## 3. Extra inference lists (`data/full/extra/`)

Part "test", the layout that `atoms.load_dsmall()` reads. Counts: `extra/counts.json`.

| file | rule | units | ISA |
|---|---|---:|---|
| `iotfw_pool.json` | all iotfw exec-pool ELF, paired ISAs | 117 206 | arm 48 706, mips 39 055, mipsel 21 360, x86 4 126, ppc 3 278, x86_64 681 |
| `iotmal_unseen.json` | iotmal pool unseen | 24 451 | sh4 7 449, arm 5 178, x86 4 293, m68k 3 797, ppc 1 831, mipsel 952, mips 951 |
| `iotmal_seen_2122.json` | iotmal seen, scan year 2021–2022 | 23 690 | arm 6 866, mips 4 646, mipsel 4 211, m68k 2 595, sh4 2 577, ppc 1 652, x86 1 143 |
| `mollvm.json` | all mollvm | 1 744 | 5 ISAs, about 349 each |
| `iotobf.json` | all iotobf | 18 617 | aarch64 3 438, armv7 3 416, x86_64 3 390, arm 1 682, mips 1 678, mipsel 1 678, x86 1 669, ppc 1 666 |
| `iotmalx_pairs.json` | packed + unpacked, both halves present (`pairs`: packed → unpacked id) | 49 522 + 49 522 | arm 23 316, mipsel 7 639, mips 7 042, ppc 5 834, x86 5 691 (per half) |

iotmal unseen has 24 451 rows (24 447 without scan year + 4 of 2018). The union `data/full/units_all.json` has 321 336 static units: iotfw 117 206, iotmal 72 769, iotmalx 2 × 49 522, iotobf 18 617, paired 10 668, mollvm 1 744, msrc 1 288.

## 4. Bridge and atom cache (`data/full/atoms_full`)

| step | units | result | time |
|---|---:|---|---:|
| bridge build | 321 336 | ok 275 912, already present 41 985, ISA not supported 3 438, error 1 | 353 s |
| atoms static | 321 336 | 321 336 written (0 failures) | 1 572 s |
| atoms network | 14 972 runs | 14 972 written (0 failures) | 55 s |

Atoms: the 22 atoms of `atoms_v3` (S1 endian, class, type, osabi, flags, entry; S3 url, shell, credential, user_agent, path, xor; S4 functions, objects, needed; SB1.bag, SB1.seq, SB2.net, SB3.shape; N2.raw, N2.masked, N3.mix). The bridge JSON stay in `data/study/bridge/` (keyed by sha256; existing files are reused). The atom build is I/O bound on the 321 336 feature JSON files.

Bridge coverage (`logs/f0/bridge_check_full.tsv`) for the units of the union:

| group | units | SB output | note |
|---|---:|---|---|
| iotobf aarch64 | 3 438 | none (`isa_unsupported`) | no aarch64 syscall table; aarch64 is not a paired ISA |
| iotfw static x86_64 | 12 | none (error) | 11 from earlier builds (Stage 3 had 7), 1 new; `OverflowError` in the scan |
| iotobf armv7, x86_64 | 3 416, 3 390 | SB1 from imports only, no SB2 | dynamic builds |
| all others | 314 470 | as in `stage3_data.md` §3 | |

1. The atom failure rate is 0 % (static and network). The bridge gives no SB atoms for 3 450 units (1.07 % of the union). 3 438 of them are aarch64 iotobf, an ISA outside the paired set; on the paired ISAs the bridge loss is 12 units (0.004 %).
2. With `--pair-unpacked`, the packed and the unpacked copy of an iotmalx pair get the same SB atoms (the bridge unpacks the packed copy). The packing test therefore compares S1/S3/S4 only.

## 5. H0 (`data/full/h0_sets.json`)

Result: **pass** on all 14 sets (0 errors). Every extra list has full atom coverage (0 missing static units, 0 missing runs).

Checks per set:
1. Every unit is in the same part of its split.
2. `h0.check_split` rules: no id in two parts, every id in the manifest, no sha256 in two parts, no left-out family / ISA / VT-unknown / test-period / eval-only / unseen-pool row in train or val.
3. Groups: S-rand v2 and S-camp use the split "groups" map (v2 groups, iotfw TLSH groups, msrc build target): 0 in two parts. The P0 nd_group crosses only for `msrc:client` (S-rand v2) and `msrc:server` (S-camp), as expected (`stage3_data.md` §1). The P0-based splits use nd_group: 0 in two parts. iotfw image groups: 0 in two parts, in all sets.
4. Report only: the P0-based sets (S-time, S-unk, LOFO, LOAO, S-runsplit) keep the P0 iotfw parts (image groups). 22–26 split-v2 iotfw TLSH groups are in two parts there. Their iotfw benign side therefore has the P0 residual TLSH leakage (`stage3_data.md` §1).
5. S-runsplit: the paired corpus is not checked for parts (leaky by design); the other corpora pass.

Shortcut floors (one metadata feature, AUROC train → test, malware vs iotfw):

| set | paired: linkage / libc / upx / stripped | iotmal: linkage / libc / upx / stripped |
|---|---|---|
| srand | .979 / .876 / .524 / .707 | .948 / .926 / .500 / .655 |
| scamp | .945 / .917 / .556 / .607 | .941 / .938 / .500 / .638 |
| stime | .980 / .846 / .518 / .541 | .943 / .901 / .500 / .648 |
| other sets | .964–.977 / .821–.918 / .516–.525 / .689–.795 | .921–.962 / .858–.948 / .500 / .622–.702 |

The link type and the libc stay strong single-feature shortcuts (as in P0: 0.977). Spec v1 masks them in the text (`tool` mask). Report every detection number next to these floors.

Tokens (n_need = tokens before the 1 024 budget; base text, spec v1 masks; median / p95 / share over budget):

| set | part | static paired | static iotmal | static iotfw | network paired |
|---|---|---|---|---|---|
| srand | train | 1 523 / 9 305 / 58 % | 1 234 / 4 994 / 72 % | 575 / 5 302 / 33 % | 6 / 67 / 0 % |
| srand | test | 1 067 / 8 987 / 52 % | 1 152 / 6 019 / 60 % | 636 / 5 126 / 33 % | 6 / 64 / 0 % |
| scamp | train | 1 942 / 9 659 / 65 % | 1 232 / 5 240 / 71 % | 588 / 5 349 / 33 % | 6 / 67 / 0 % |
| scamp | test | 499 / 6 981 / 37 % | 1 255 / 3 872 / 67 % | 610 / 5 007 / 32 % | 6 / 93 / 0 % |

The fair-share budget cuts long static texts per group (as in Stage 3). Most runs have only noise packets, so their network text is short. The values for all sets and parts are in `h0_sets.json`.

## 6. Pipeline check (views and dry run)

| run dir (`runs/`) | content | result |
|---|---|---|
| `2026-12-05-2116-xv-views-f-srand` | views of `set_srand.json`, s-rand-v2 split and groups, msrc train only, k 4 | static 51 129 units (train 36 138, val-cal 7 427, test 7 564), runs 14 972 (9 848 / 2 289 / 2 835); 250 045 texts (base + 4 augmented views); 126 s |
| `2026-12-05-2118-xv-views-f-scamp` | views of `set_scamp.json`, s-camp split and groups | static 51 371 (36 915 / 7 144 / 7 312), runs 14 972 (11 300 / 1 834 / 1 838); 259 203 texts; 141 s |
| `2026-12-05-2119-xv-f-srand-dry` | `train_xv.py --dry-run` on f-srand, GPU 0, Final-config defaults | 6 steps, loss 13.27 → 10.10, 12.5–13.7 s per step, 4.66 GB; cal eval at steps 3 and 6 (det .996); final embeddings 51 129 static + 14 972 runs in 1 647 s; exit 0 |

1. The cal evaluation takes about 3.5 min per call (7 427 static units + 2 289 runs). With `--eval-every 100` and 1 500 steps, the evaluation adds about 50 min to a 5.2 h run.
2. The final embedding of all units takes about 27 min per run.
3. The views of the other sets are not built yet. F1 builds them with the same command.

## 7. Go / no-go

**Go** for F1.

| exit check | result |
|---|---|
| H0 on every new unit set | pass (14 / 14) |
| atom failures < 1 % | 0 % (bridge: no SB atoms for 1.07 %, of which 99.7 % are aarch64 iotobf) |
| xv_views on the new sets with `atoms_full` | f-srand and f-scamp built |
| train_xv dry run | pass |

Open points:
1. iotmal val and test of S-rand v2 have fewer than 3 000 rows (2 746 / 2 847), and half of them are 2021–2022 rows.
2. S-runsplit needs a run-level view builder (E21).
3. The P0-based splits keep the P0 iotfw parts (residual TLSH leakage on the benign side).
4. aarch64 iotobf has no SB atoms; its S1/S3/S4 atoms are present.
