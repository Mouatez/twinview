# F1 main models: jina v3 on S-rand v2 and S-camp (full data)

Date: 2026-12-06. Work dir: `$WORK` (`W`). GPUs: 8 × Quadro RTX 4000, one run per GPU.
Code: `src/full/train_xv.py`, `src/full/xeval.py`, `src/full/xagg.py`, `src/full/xerr.py`, `src/full/xhead.py` (tables), queue `scripts/xv_pool.sh`.
Code commit on the GPU server: `fb1cdf3` for the first 8 runs (start 2026-12-05 21:57), `7036478` for `f-scamp-jv3-s3` and `-s4`. The first 8 `config.json` files have `"git": "HEAD-dirty"` (the GPU-server copy has no `.git`); the commit comes from `code/GIT_COMMIT` (log `logs/sync_commits.log`). `model.git_hash()` now falls back to `GIT_COMMIT` (commit `7036478`).
Aggregates copied from the GPU server: `docs/full/full/agg_f-srand-jv3.json`, `docs/full/full/agg_f-scamp-jv3.json`.

Decision: **F1 exit check passes with a written reason** (section 4). The jina v3 recipe gives the same detection values on the full data. The family values move by at most 0.031; the test sets are different from the sample phase.

## 1. Commands

Views (F0, `f0_data.md` §6): `runs/2026-12-05-2116-xv-views-f-srand` (S-rand v2, `set_srand.json`) and `runs/2026-12-05-2118-xv-views-f-scamp` (S-camp, `set_scamp.json`).

1. Queue (GPU server, from `$W/code`): one worker per GPU, `scripts/xv_pool.sh worker <gpu> $W/queue/gpu.txt`. Queue line: `<views>|<name>|--seed,<k>,--steps,1500,--eval-every,100,--patience,5|full`. All other flags are the "Final config" defaults of `contrastive.md` (jina v3).
2. After each run, the pool runs (CPU, at most 6 at once, pinned 8 BLAS threads): `xeval.py <run> --no-xfit --eval-on val`, then the one test pass `xeval.py <run> --no-xfit`.
3. Aggregates (`tmp/agg/agg.sh`): `xagg.py --name f-srand-jv3 --clean runs/2026-12-03-1730-study-labelnoise <5 runs>` and `xerr.py --labelnoise <same> --models lr,k5 <5 runs>`; S-camp with `runs/2026-12-03-1731-study-labelnoise`.
4. Tables: `xhead.py <label>=<agg.json> --ref docs/full/contrastive/agg_v3{s,c}_jina_final.json --sd2`.

## 2. Runs

| run dir (`runs/`) | steps | best step | best cal score | train h | s / step | peak GB |
|---|---:|---:|---:|---:|---:|---:|
| `2026-12-05-2157-xv-f-srand-jv3-s0` | 1 500 | 1 500 | 0.710 | 6.38 | 12.96 | 4.67 |
| `2026-12-05-2157-xv-f-srand-jv3-s1` | 1 500 | 1 200 | 0.719 | 6.20 | 12.63 | 4.67 |
| `2026-12-05-2158-xv-f-srand-jv3-s2` | 1 500 | 1 400 | 0.713 | 6.22 | 12.68 | 4.67 |
| `2026-12-05-2158-xv-f-srand-jv3-s3` | 1 500 | 1 500 | 0.712 | 6.36 | 12.95 | 4.67 |
| `2026-12-05-2158-xv-f-srand-jv3-s4` | 1 500 | 1 200 | 0.717 | 6.25 | 12.73 | 4.67 |
| `2026-12-05-2159-xv-f-scamp-jv3-s0` | 1 100 | 600 | 0.712 | 4.62 | 12.98 | 4.67 |
| `2026-12-05-2159-xv-f-scamp-jv3-s1` | 1 500 | 1 200 | 0.717 | 6.21 | 12.85 | 4.67 |
| `2026-12-05-2159-xv-f-scamp-jv3-s2` | 1 100 | 600 | 0.670 | 4.57 | 12.84 | 4.67 |
| `2026-12-06-0301-xv-f-scamp-jv3-s3` | 1 200 | 700 | 0.706 | 4.83 | 12.62 | 4.67 |
| `2026-12-06-0304-xv-f-scamp-jv3-s4` | 1 000 | 500 | 0.703 | 4.14 | 12.92 | 4.67 |

Each run has `xeval-1` (val, model choice) and `xeval-2` (test). The final embedding of all units takes about 27 min; one xeval pass takes 25–30 min (6 passes at the same time).
Aggregate dirs: `runs/2026-12-06-0800-xv-agg-f-srand-jv3`, `runs/2026-12-06-1000-xv-agg-f-scamp-jv3`. xerr: `xeval-2/xerr-mirai.json` in every run.
S-rand v2 runs 2 of 5 seeds to the step limit (best step 1 500). S-camp stops earlier (best step 500–1 200).

## 3. Test results

Cell: mean ± SD over 5 seeds [95 % group-bootstrap CI], best model of the mode (the choice is on test, so it is optimistic). "Δ ref" = mean minus the sample-phase jina v3 value (`agg_v3s_jina_final` 5 seeds, `agg_v3c_jina_final` 3 seeds). "*" = |Δ| > 2 SD of the reference and > 0.0015.
D-sp recall is 1.000 in all runs (no benign pcaps; recall only).

### S-rand v2

| task | mode | S-rand v2 (5) | Δ ref |
|---|---|---|---|
| D-ss F1 | clf | 0.999±0.000 [0.998, 1.000] lgbm | -0.000 |
| D-ss F1 | knn | 0.999±0.000 [0.999, 1.000] k1 | +0.000 |
| D-ss F1, shared ISAs | clf | 0.999±0.000 [0.997, 1.000] lgbm | -0.000 |
| D-ss F1, shared ISAs | knn | 0.999±0.000 [0.998, 1.000] k1 | +0.000 |
| D-ps F1 proto-q100 | – | 0.998±0.000 [0.996, 0.999] proto-q100 | +0.001 |
| D-ps AUROC proto-q100 | – | 1.000±0.000 [0.998, 1.000] proto-q100 | +0.000 |
| D-ps+ F1 | clf | 0.999±0.000 [0.998, 0.999] lgbm | +0.000 |
| D-ps+ F1 | knn | 0.995±0.002 [0.992, 0.997] k10 | -0.000 |
| F-ss fam2 | clf | 0.961±0.004 [0.926, 0.972] mlp | -0.011 |
| F-ss fam2 | knn | 0.954±0.008 [0.909, 0.969] k10 | -0.003 |
| F-ss fam3 | clf | 0.941±0.009 [0.792, 0.973] lgbm | -0.004 |
| F-ss fam3 | knn | 0.918±0.013 [0.727, 0.966] k10 | -0.014 |
| F-sp fam2 | clf | 0.914±0.010 [0.845, 0.957] mlp | +0.004 |
| F-sp fam2 | knn | 0.921±0.010 [0.852, 0.961] kb10 | +0.011 |
| F-sp fam3 | clf | 0.924±0.015 [0.794, 0.958] lgbm | +0.009 |
| F-sp fam3 | knn | 0.919±0.017 [0.796, 0.952] k1 | +0.007 |
| F-ps fam2 | clf | 0.915±0.012 [0.841, 0.942] mlp | -0.031* |
| F-ps fam2 | knn | 0.901±0.008 [0.814, 0.935] kb10 | -0.012 |
| F-ps fam3 | clf | 0.877±0.015 [0.667, 0.932] cproto | +0.005 |
| F-ps fam3 | knn | 0.869±0.028 [0.664, 0.926] k10 | -0.018 |
| F-pp fam2 | clf | 0.923±0.008 [0.858, 0.962] mlp | +0.000 |
| F-pp fam2 | knn | 0.919±0.008 [0.852, 0.960] kb10 | +0.009 |
| F-pp fam3 | clf | 0.922±0.022 [0.779, 0.958] lr | +0.010 |
| F-pp fam3 | knn | 0.919±0.011 [0.788, 0.953] k1 | +0.009 |
| R MRR s→p | – | 0.250±0.005 [0.216, 0.359] | +0.006 |
| R MRR p→s | – | 0.278±0.006 [0.244, 0.387] | +0.005 |

Clean labels (`--clean`, best clf, fam3): F-ss 0.975, F-sp 0.914, F-ps 0.939, F-pp 0.925. L3 string match (same queries): MRR s→p 0.724, p→s 0.640.

### S-camp (campaign-disjoint)

| task | mode | S-camp (5) | Δ ref |
|---|---|---|---|
| D-ss F1 | clf | 0.998±0.000 [0.996, 0.999] lr | +0.000 |
| D-ss F1 | knn | 0.998±0.001 [0.996, 0.999] k1 | +0.000 |
| D-ss F1, shared ISAs | clf | 0.997±0.001 [0.994, 0.998] lr | +0.000 |
| D-ss F1, shared ISAs | knn | 0.997±0.001 [0.994, 0.998] k1 | -0.000 |
| D-ps F1 proto-q100 | – | 0.988±0.003 [0.981, 0.992] proto-q100 | -0.004 |
| D-ps AUROC proto-q100 | – | 0.999±0.000 [0.998, 1.000] proto-q100 | +0.000 |
| D-ps+ F1 | clf | 0.992±0.003 [0.987, 0.995] mlp | -0.005* |
| D-ps+ F1 | knn | 0.980±0.010 [0.969, 0.987] k10 | -0.010* |
| F-ss fam2 | clf | 0.948±0.009 [0.934, 0.959] mlp | -0.005 |
| F-ss fam2 | knn | 0.934±0.010 [0.913, 0.951] kb10 | -0.011* |
| F-ss fam3 | clf | 0.868±0.014 [0.796, 0.922] mlp | -0.011 |
| F-ss fam3 | knn | 0.869±0.007 [0.788, 0.926] k10 | -0.010* |
| F-sp fam2 | clf | 0.952±0.004 [0.892, 0.981] lgbm | +0.003 |
| F-sp fam2 | knn | 0.948±0.008 [0.888, 0.977] k1 | -0.007* |
| F-sp fam3 | clf | 0.950±0.014 [0.704, 0.985] lgbm | +0.029 |
| F-sp fam3 | knn | 0.955±0.017 [0.835, 0.982] k1 | +0.055 |
| F-ps fam2 | clf | 0.909±0.017 [0.878, 0.933] mlp | -0.007 |
| F-ps fam2 | knn | 0.907±0.005 [0.856, 0.939] kb5 | -0.008* |
| F-ps fam3 | clf | 0.827±0.017 [0.752, 0.882] cproto | -0.018 |
| F-ps fam3 | knn | 0.840±0.012 [0.763, 0.898] k10 | -0.018* |
| F-pp fam2 | clf | 0.954±0.006 [0.899, 0.980] mlp | +0.001 |
| F-pp fam2 | knn | 0.956±0.007 [0.908, 0.982] k5 | +0.002 |
| F-pp fam3 | clf | 0.937±0.015 [0.631, 0.975] lr | +0.030 |
| F-pp fam3 | knn | 0.953±0.014 [0.771, 0.983] k10 | +0.031 |
| R MRR s→p | – | 0.259±0.008 [0.203, 0.327] | -0.007 |
| R MRR p→s | – | 0.274±0.010 [0.212, 0.351] | -0.010 |

Clean labels (best clf, fam3): F-ss 0.870, F-sp 0.948, F-ps 0.807, F-pp 0.935. L3: MRR s→p 0.490, p→s 0.442.

### Mirai errors (xerr, seed 0, paired test binaries)

| split | task, model | mirai test | misses | misses with a contradicted label | predicted as |
|---|---|---:|---:|---:|---|
| S-rand v2 | F-ss-paired fam3, k5 | 289 | 28 | 8 | gafgyt 28 |
| S-rand v2 | F-ps fam3, lr | 289 | 100 | 10 | gafgyt 92, tsunami 8 |
| S-camp | F-ps fam3, lr | 342 | 128 | 14 | gafgyt 118, tsunami 10 |

Most F-ps mirai misses have clean labels. The pcap → static family transfer confuses mirai runs with gafgyt (as in the sample phase).

## 4. F1 exit check

Rule: D-ss, D-ps proto-q100 and the family values within 2 SD of the sample phase, or a written reason.

| check | S-rand v2 | S-camp |
|---|---|---|
| D-ss F1 | 0.999 / 0.999 (Δ 0.000) | 0.998 / 0.998 (Δ 0.000) |
| D-ps F1 proto-q100 | 0.998 (Δ +0.001) | 0.988 (Δ −0.004, inside 2 SD) |
| family (16 cells per split) | 15 inside; F-ps fam2 clf 0.915 (Δ −0.031) outside | 11 inside or higher; 5 knn cells lower by 0.007–0.018 |
| D-ps+ F1 (not in the rule) | 0.999 / 0.995 (Δ 0.000) | 0.992 / 0.980 (Δ −0.005 / −0.010) |
| R MRR | 0.250 / 0.278 (Δ +0.006 / +0.005) | 0.259 / 0.274 (Δ −0.007 / −0.010) |

Reason for the cells outside 2 SD:
1. The test sets are not the same. The full sets have 3 000 iotfw and up to 3 000 iotmal test units, and half of the iotmal val and test units come from 2021–2022 (fill, `f0_data.md` §2). The sample-phase SD measures only the seed noise on one fixed test set, so the 2 SD band is narrow (S-rand F-ps fam2 SD 0.005; S-camp had 3 seeds).
2. The train set is larger and more mirai-heavy (iotmal 14 000, 98 % mirai). F-ps fam2 (pcap query, static gallery) falls by 0.031 on S-rand v2 but stays inside the bootstrap CI of the sample phase [0.900, 0.961]. The other F-ps cells change by −0.018 to +0.005.
3. All family and R cells are inside the 95 % CI of the reference. Only S-camp D-ps+ (0.992 / 0.980) is just below its reference CI (0.994 / 0.982). No D-ss or D-ps value falls below 0.988. S-camp F-sp and F-pp fam3 rise by 0.03–0.06.

Decision: go. The full-data main models are jina v3 `f-srand-jv3-s0..4` and `f-scamp-jv3-s0..4`.
The iotfw pool and extra-set embeddings (E11, `xembed.py`) are part of F4/F5 (`f4f5_code.md`).
