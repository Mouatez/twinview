# Stage 3 data: split v2, unit set, Spec v1 atoms, label noise

Date: 2026-12-03. Seed 0. Work dir: `$WORK`. CPU only.
Code: `src/full/split_v2.py`, `src/full/stage3_set.py`, `src/full/study/atoms.py build --atoms`, `src/full/study/bridge.py`, `src/full/study/labelnoise.py`.
The P0 splits are not changed. The S-rand test labels are used only as counts.

| output | path (GPU server, `data/`) | run dir (`runs/`) |
|---|---|---|
| S-rand v2 | `build/splits/s-rand-v2.json` | `2026-12-03-1453-study-split-v2-2` |
| S-camp (campaign-disjoint) | `build/splits/s-camp.json` | same |
| split report | `build/split_v2_report.json` | same |
| Stage 3 unit set | `study/stage3_set.json`, `study/stage3_set_counts.json` | – |
| Spec v1 atoms | `study/atoms_v3/{static,network}.jsonl.gz`, `meta.json` | log `logs/atoms_v3.log` |
| bridge JSON | `study/bridge/<sha256>.json` (+ coverage `logs/bridge_check_stage3.tsv`) | – |
| label noise | – | `2026-12-03-1456-study-labelnoise` |

The runs `2026-12-03-1451-study-split-v2` (cap 3000), and the two runs with caps 10 000 and 20 000 (see below), wrote the same file names before the final run. The final files are from the cap 3000 run `…-1453-…-2`.

## 1. Split v2

### Groups

| corpus | group rule | groups |
|---|---|---|
| paired, iotmal seen | P0 nd_group (no change; L1 found no cross-part TLSH neighbour) | – |
| iotfw | image group + TLSH ≤ 30 edges inside iotfw, size-capped single linkage (Kruskal in distance order; a merge happens only when the result has ≤ 3 000 rows) | 330 image groups → 69 groups |
| msrc | build target of `msrc.meta.db` (source tree + binary) | 46 targets, 28 rows each |
| S-camp, paired + iotmal seen | nd_group ∪ C2 campaign (`build/campaigns.csv`) | see below |

iotfw group sizes (rows, all 117 206 iotfw):

| rule | groups | largest | top 5 |
|---|---:|---:|---|
| image group (P0) | 330 | 8 102 | 8 102, 7 171, 6 515, 6 478, 5 913 |
| TLSH single linkage, no cap | 28 | 107 181 | 107 181, 6 515, 1 053, 986, 414 |
| TLSH linkage inside one fw_source, no cap | 41 | 37 793 | 37 793, 28 765, 27 782, 6 515, 5 724 |
| **TLSH linkage, cap 3 000 (used)** | 69 | 8 102 | 8 102, 7 171, 6 515, 6 478, 5 913 |

1. Without a cap, one group holds 91 % of iotfw. The same-source rule also gives groups of 28 000–38 000 rows. A 70/15/15 split cannot use these groups.
2. With the cap, 142 236 of 434 357 TLSH edges stay between groups (residual edges). The groups that are already above the cap (P0 image groups up to 8 102) do not merge more.

Residual leakage (selected units with a TLSH ≤ 30 neighbour in another part):

| corpus | split | train | val | test |
|---|---|---:|---:|---:|
| iotfw | S-rand (P0, L1) | 16 % | 32 % | 25 % |
| iotfw | S-rand v2, cap 3 000 | 3.7 % (707 / 19 241) | 8.4 % (349 / 4 179) | 7.8 % (317 / 4 062) |
| iotfw | cap 10 000 (not used) | 2.3 % | 10.8 % | 4.5 % |
| msrc | S-rand (P0, L1) | 53 % | 67 % | 55 % |
| msrc | S-rand v2 (build target) | 47 % | 70 % | 73 % |

3. Cap 10 000 has fewer test neighbours, but more val neighbours. Cap 20 000 makes groups so big that the test part has no ppc and no x86_64 iotfw. Cap 3 000 keeps all ISAs in train and test.
4. msrc stays leaky: all msrc builds share Mirai code, and TLSH links nearly all of them. Only one group for all msrc would remove the leak, and then msrc cannot be split. Report msrc results with this note, or use msrc only in train.

### Checks

| check | S-rand v2 | S-camp |
|---|---:|---:|
| v2 group in two parts | 0 | 0 |
| sha256 in two parts | 0 | 0 |
| iotfw image group in two parts | 0 | 0 |
| P0 nd_group in two parts | 1 (`msrc:client`) | 1 (`msrc:server`) |
| C2 campaign in two parts | – | 0 |
| dropped by "test wins" | 0 | 0 |

The P0 msrc group `client` (and `server`) is the source variant name. It holds the client binaries of two different source trees, and the build-target rule puts them into different groups. This is expected.

### Counts

| split | part | paired | iotmal | msrc | iotfw | pcaponly |
|---|---|---:|---:|---:|---:|---:|
| S-rand v2 | train | 7 270 | 42 733 | 868 | 19 241 | 277 |
| | val | 1 681 | 2 746 | 196 | 4 179 | – |
| | test | 1 717 | 2 847 | 224 | 4 062 | – |
| S-camp | train | 8 047 | 41 763 | 868 | 19 241 | 277 |
| | val | 1 309 | 2 835 | 196 | 4 179 | – |
| | test | 1 312 | 3 728 | 224 | 4 062 | – |

S-rand v2 and S-camp test also contain mollvm (1 744), iotobf (18 617), iotmalx packed and unpacked (49 522 each), as in S-rand.
paired and iotmal keep their S-rand parts in S-rand v2. iotfw test has no x86_64 (val has 1); the x86_64 iotfw image groups are in train.

ISA counts (S-rand v2):

| corpus | part | arm | mips | mipsel | ppc | x86 | x86_64 | m68k | sh4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| paired | train | 2 406 | 1 135 | 1 324 | 635 | 1 194 | 576 | – | – |
| paired | val | 314 | 332 | 245 | 322 | 280 | 188 | – | – |
| paired | test | 318 | 933 | 157 | 66 | 162 | 81 | – | – |
| iotfw | train | 6 819 | 6 000 | 4 809 | 608 | 784 | 221 | – | – |
| iotfw | val | 1 587 | 1 161 | 1 261 | 100 | 69 | 1 | – | – |
| iotfw | test | 1 121 | 2 149 | 501 | 88 | 203 | 0 | – | – |
| msrc | each part | 124 / 28 / 32 per ISA (7 ISAs, no x86_64) | | | | | | | |

Family counts (family5; test = counts only):

| split | corpus | train | val | test |
|---|---|---|---|---|
| S-rand v2 | paired | gafgyt 3 268, mirai 1 407, tsunami 137, other 15, none 2 443 | gafgyt 936, mirai 227, tsunami 17, hajime 11, none 490 | gafgyt 780, mirai 289, tsunami 12, hajime 18, other 5, none 613 |
| S-camp | paired | gafgyt 3 996, mirai 1 261, tsunami 130, other 11, none 2 649 | gafgyt 504, mirai 320, tsunami 18, hajime 12, other 6, none 449 | gafgyt 484, mirai 342, tsunami 18, hajime 17, other 3, none 448 |
| both | msrc | mirai 728, gafgyt 84, other 56 | mirai 168, gafgyt 28 | mirai 140, other 84 (novel: pnscan, redmenshen) |

hajime has no train member in either split (as in S-rand).

### S-camp groups

The campaign union of paired + iotmal seen gives 1 669 groups over the paired binaries. One group holds 7 278 paired binaries (37 482 rows with iotmal): the TLSH chains of Mirai builds join the C2 campaigns. It has ≥ 1 000 iotmal members, so it is a giant group and goes to train. The next sizes are 106, 93, 83 and 60 paired binaries. The val and test parts of S-camp therefore have no binary of that giant group, and their family mix differs from S-rand v2 (more mirai, less gafgyt).

## 2. Stage 3 unit set (`data/study/stage3_set.json`)

| corpus | rule | train | val | test |
|---|---|---:|---:|---:|
| paired | all of the part | 7 270 | 1 681 | 1 717 |
| iotfw | sample, balanced by ISA, then fw_source, then round robin over image groups; 10 000 / 2 143 / 2 143 | 10 000 | 2 143 | 2 143 |
| iotmal | seen, scan year 2019–2020; all non-mirai + mirai round robin over nd_group, up to 10 000 / 2 143 | 10 000 | 1 547 | 1 491 |
| msrc | all of the part | 868 | 196 | 224 |

1. iotfw train by ISA: arm 2 796, mips 2 796, mipsel 2 795, x86 784, ppc 608, x86_64 221 (ppc, x86 and x86_64 are all that train has). By source: vendor 3 109, openwrt 2 641, firmae 2 498, archiveorg 1 752.
2. iotmal 2019–2020 has few non-mirai: train gafgyt 142, tsunami 30, none 84, mirai 9 744. val and test have fewer than 2 143 rows: the parts do not have more 2019–2020 samples.
3. The file has the layout that `atoms.load_dsmall()` reads (now with a test part).

## 3. Spec v1 atoms (`data/study/atoms_v3`)

`atoms.py build --dsmall data/study/stage3_set.json --jobs 80 --atoms <list>`, after `bridge.py build` on the same set (33 914 new bridge JSON, 5 359 from D-small, 7 errors).
Atoms: the Spec v1 static atoms (S1 endian, class, type, osabi, flags, entry; S3 url, shell, credential, user_agent, path, xor; S4 functions, objects, needed; SB1.bag, SB2.net, SB3.shape) + SB1.seq, and the network atoms N2.raw, N2.masked, N3.mix. The masks are applied at text time (`atoms.mask`), so the cache has the raw items.

| view | units | time |
|---|---:|---:|
| static | 39 280 (all units of the set) | 84 s |
| network | 14 972 (all runs of the 10 668 paired binaries) | 123 s |

SB1 coverage (`logs/bridge_check_stage3.tsv`): the syscall resolve share is 0.81–0.97 for static paired and iotmal (sh4 0.22), 0.52–0.70 for msrc. Dynamic iotfw have almost no resolved sites; their SB1 comes from the imports (SB1 present for 89–94 % of them; the 7 static x86_64 iotfw have no bridge output). SB2 is empty for sh4 (calls through literal pools) and for dynamic ppc and x86_64.

## 4. Label-noise ceiling (paired, S-rand v2 train + val, 6 018 labelled binaries)

Reference: AVClass2 family5 (gafgyt 4 204, mirai 1 634, tsunami 154, other 15, hajime 11).

| source | coverage | agreement with AVClass | main disagreements |
|---|---:|---:|---|
| alias tokens in the binary | 1 052 (17.5 %) | 66.8 % | gafgyt → mirai 214, gafgyt → other 112 |
| VirusTotal threat label | 2 869 (47.7 %) | 99.8 % | 6 cases |
| TLSH group (leave-one-out majority) | 5 206 (86.5 %) | 97.8 % | tsunami → gafgyt 53, mirai → gafgyt 22, gafgyt → mirai 18 |

| per binary | n | share |
|---|---:|---:|
| ≥ 1 source disagrees | 466 | 7.7 % |
| ≥ 2 sources agree on another family | 0 | 0 % |
| every available source disagrees (≥ 1 source) | 94 | 1.6 % |

Per class, binaries with ≥ 1 disagreeing source: gafgyt 353 / 4 204 (8.4 %), mirai 33 / 1 634 (2.0 %), tsunami 67 / 154 (44 %), other 13 / 15, hajime 0 / 11.

1. The VT label is not independent of AVClass: both use the same engine labels. Its 99.8 % agreement is therefore no proof of correct labels.
2. The alias tokens disagree mostly for gafgyt builds with a Mirai-like attack or kill list (L4). They are weak evidence.
3. The TLSH group is the only independent source. It contradicts 34 % of the tsunami labels (53 of 154 → gafgyt). Tsunami and gafgyt builds share code, so a part of the tsunami labels is probably wrong, or the family boundary is not clear.
4. Ceiling: no binary is contradicted by two sources, and 1.6 % are contradicted by all their available sources. The reachable accuracy is about 98 % overall. For tsunami, the per-class F1 ceiling is clearly lower (up to 44 % of its labels are in doubt). A macro-F1 over gafgyt, mirai, tsunami and hajime therefore has a ceiling below 0.99. The 99 % target is realistic for detection and for gafgyt/mirai only.
