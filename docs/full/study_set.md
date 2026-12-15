# Study set D-small

Date: 2026-12-02. Seed 0. Code: `src/full/study/sample.py` (commit db1a662).
Outputs on the GPU server: `data/study/dsmall.json` (sha256 `baf91ee5a4b6405f96f8c8db0f5ea4682aa1b59b71644fe2bd37ed5441f78c86`) and `data/study/dsmall_extra.json` (sha256 `361f56db5b173d180cad198915cbf2211db0795fe20c03acce9b75449a2a43d2`).

Command (GPU server, from `code/`): `nix-shell nix/cpu.nix --run 'export WORK=$WORK; python -I src/full/study/sample.py --extra'`

Checks:
1. Two runs give byte-identical `dsmall.json` and `dsmall_extra.json`.
2. No id, sha256 or near-duplicate group (nd_group) of `dsmall.json` is in S-rand test.
3. study-train and study-val are the S-rand train and val parts. So no near-duplicate group or image group is in both.

Deviations from the plan table:
1. **iotmal unseen.** The unseen pool is not in S-rand (not train, val or test). The 500 unseen samples come from outside S-rand. The script takes an unseen sample only when its nd_group has no S-rand test member. Its part is the S-rand part of its nd_group, or a seeded 80/20 hash of the nd_group.
2. **mollvm and iotmalx.** These corpora are only in S-rand test. Thus `dsmall.json` does not contain them. `dsmall_extra.json` has the plan selection (mollvm 300, iotmalx 300 packed + unpacked pairs), marked `srand-test`. Use it only after a decision, for example only for the leakage checks (corpus-ID, packer). It opens the S-rand test of these two corpora.
3. **iotmal non-mirai.** "Non-mirai" includes the 90 seen samples with no family. All 677 seen non-mirai samples are in the set. Seen mirai fill the rest (823).
4. **paired parts.** The S-rand val part has more active binaries (P0 §6 point 2). So study-val is 30 % of paired, not 15 %.

Selection rules: see the docstring of `sample.py`. Each corpus uses a round robin over its cells (water-filling): small cells are taken in full. Inside a cell, the order is interleaved over the near-duplicate group (iotfw: image group). The Ghidra subset is the first N of each corpus in selection order.

## D-small (dsmall.json)

### All samples

| corpus | part | arm | m68k | mips | mipsel | ppc | sh4 | x86 | x86_64 | total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paired | study-train | 268 | 0 | 192 | 222 | 251 | 0 | 255 | 212 | 1400 |
| paired | study-val | 157 | 0 | 148 | 152 | 55 | 0 | 59 | 29 | 600 |
| iotmal | study-train | 322 | 159 | 222 | 268 | 176 | 178 | 181 | 0 | 1506 |
| iotmal | study-val | 98 | 74 | 65 | 64 | 58 | 88 | 47 | 0 | 494 |
| msrc | study-train | 124 | 124 | 124 | 124 | 124 | 124 | 124 | 0 | 868 |
| msrc | study-val | 28 | 28 | 28 | 28 | 28 | 28 | 28 | 0 | 196 |
| iotfw | study-train | 705 | 0 | 789 | 579 | 169 | 0 | 223 | 49 | 2514 |
| iotfw | study-val | 119 | 0 | 158 | 131 | 19 | 0 | 58 | 1 | 486 |
| all | all | 1821 | 385 | 1726 | 1568 | 880 | 418 | 975 | 291 | 8064 |

### Ghidra subset

| corpus | part | arm | m68k | mips | mipsel | ppc | sh4 | x86 | x86_64 | total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paired | study-train | 104 | 0 | 73 | 94 | 135 | 0 | 118 | 121 | 645 |
| paired | study-val | 97 | 0 | 97 | 86 | 31 | 0 | 28 | 16 | 355 |
| iotmal | study-train | 70 | 62 | 82 | 79 | 63 | 74 | 75 | 0 | 505 |
| iotmal | study-val | 41 | 28 | 35 | 24 | 24 | 23 | 20 | 0 | 195 |
| msrc | study-train | 35 | 35 | 35 | 36 | 35 | 34 | 35 | 0 | 245 |
| msrc | study-val | 8 | 8 | 8 | 7 | 8 | 9 | 7 | 0 | 55 |
| iotfw | study-train | 195 | 0 | 254 | 171 | 64 | 0 | 101 | 49 | 834 |
| iotfw | study-val | 37 | 0 | 41 | 51 | 19 | 0 | 17 | 1 | 166 |
| all | all | 587 | 133 | 625 | 548 | 379 | 140 | 401 | 187 | 3000 |

Paired: active 1400, noise-only 600, VT-unknown 556.
Paired family5: none 698, gafgyt 685, mirai 437, tsunami 154, other 15, hajime 11.
iotmal pool: seen 1500, unseen 500.
iotmal family5: mirai 824, none 589, gafgyt 517, tsunami 58, other 12.
iotfw source: openwrt 1022, vendor 756, firmae 709, archiveorg 513; linkage: dynamic 2757, static 243; image groups: 279, max per group 20.
Overlap with S-rand test (id, sha256 or nd_group): 0.

## Extra (dsmall_extra.json, S-rand test members)

### Extra samples

| corpus | part | arm | mips | mipsel | ppc | x86 | total |
|---|---|---:|---:|---:|---:|---:|---:|
| mollvm | srand-test | 60 | 60 | 60 | 60 | 60 | 300 |
| iotmalx_packed | srand-test | 67 | 69 | 61 | 56 | 47 | 300 |
| iotmalx_unpacked | srand-test | 67 | 69 | 61 | 56 | 47 | 300 |
| all | all | 194 | 198 | 182 | 172 | 154 | 900 |

