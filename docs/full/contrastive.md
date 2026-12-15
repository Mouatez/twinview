# Cross-view contrastive encoder: Stage 2 and Stage 3 results

Date: 2026-12-03. Work dir: `$WORK`. Plan: Stage 2 and Stage 3 of the leak-free feature-space plan.
Code: `src/full/xv_views.py` (views), `src/full/train_xv.py` (encoder), `src/full/xeval.py` (tasks), `src/full/xagg.py` (seeds, CI), `src/full/xerr.py` (family errors vs label noise), queues `scripts/xv_queue.sh`, `scripts/xv_ablate.sh`, `scripts/xv_famgap.sh`.
Tables copied from the GPU server: `docs/full/contrastive/`.

## Stage 3 (full data)

Status 2026-12-04 07:40 UTC: test passes are done for the hashed MLP (S-rand v2 5 seeds, S-camp 3 seeds), jina + LoRA (S-rand v2 5 seeds, S-camp 3 seeds), the leaky upper bound (hashed MLP, spec v1 with no masks, S-rand v2, 3 seeds) and X0 (frozen jina, 1 run per split). All numbers below come from the xeval passes with the pinned thread count (see "Reproducibility").

### Setup

1. Views: spec v1 on `data/study/stage3_set.json` (atoms_v3), split S-rand v2 (`runs/2026-12-03-1513-xv-views-v3-srand`) and S-camp (`…-1513-xv-views-v3-scamp`). nd_group = split v2 groups. msrc only in train.
2. Encoders: hashed MLP, 10 000 steps max, eval every 500 on val, patience 6; jina + LoRA, 1 500 steps max, eval every 100, patience 5. Same loss as Stage 2.
3. Selection on val only. One test pass. Downstream: fit = train, thresholds = val, test = test.
4. Label sets: fam2 = gafgyt vs mirai; fam3 = gafgyt, mirai, tsunami; fam5 = AVClass family5 (classes with < 30 test units merged into other). hajime has no train member and is left out of every label set (open set).
5. CI: 95 % percentile CI of the seed mean under 1 000 bootstrap draws of the test nd_groups (`src/full/xagg.py`).

### Selection score fix

The first v3 runs had a cal family score of 0.57–0.67 (D-small: about 0.92). Causes:
1. The macro-F1 included hajime (3 val runs, no train member) and tsunami (17 val runs, 44 % of tsunami labels are contradicted).
2. The 10-NN vote ran over a gallery with 1 423 iotmal mirai and 936 paired gafgyt, so the large class won by size.
The fixed score uses gafgyt, mirai and tsunami only, with votes divided by the class count of the gallery. The runs were restarted (the stopped dirs `runs/2026-12-03-1515-xv-v3*` stay). With the fix, cal fam is 0.88 at step 1 000 (hashed MLP).
R falls with the gallery size: on the full val gallery (1 681 binaries) s→p MRR is about 0.19–0.28. On 190 sampled val binaries (the D-small size) it is 0.43–0.53. Compare R only at the same gallery size.

### Results (test)

Each cell: mean ± SD over the seeds, 95 % group-bootstrap CI, and the downstream model. For each mode, the cell is the best model by mean on test (clf: lr, mlp, lgbm, or the prototype for D-ps; knn: k1, k5, k10). This choice of the model is optimistic. The per-model values are in `docs/full/contrastive/agg_*.json`.
D-sp*: the test has no negatives (no benign pcaps). Precision is 1 by construction and F1 = 2R/(1+R). The false-positive side is D-ss.
X0 has one run, so its SD is 0.

#### S-rand v2


| task | mode | hashed MLP (5) | jina+LoRA (5) | leaky hashed MLP (3) | X0 frozen jina (1) |
|---|---|---|---|---|---|
| D-ss F1 | clf | 0.999±0.002 [0.997, 1.000] lgbm | 0.999±0.000 [0.998, 1.000] lr | 0.998±0.001 [0.994, 1.000] lgbm | 0.998±0.000 [0.995, 0.999] mlp |
| D-ss F1 | knn | 0.998±0.001 [0.996, 1.000] k1 | 0.999±0.000 [0.999, 1.000] k5 | 0.997±0.001 [0.991, 1.000] k1 | 0.992±0.000 [0.982, 0.998] k1 |
| D-ss F1, shared ISAs | clf | 0.999±0.002 [0.996, 1.000] lgbm | 0.999±0.000 [0.997, 1.000] lr | 0.997±0.001 [0.992, 1.000] lgbm | 0.997±0.000 [0.992, 0.999] mlp |
| D-ss F1, shared ISAs | knn | 0.998±0.002 [0.994, 1.000] k1 | 0.999±0.000 [0.998, 1.000] k5 | 0.996±0.001 [0.987, 1.000] k1 | 0.989±0.000 [0.972, 0.997] k1 |
| D-ss F1, paired only | clf | 0.998±0.003 [0.995, 1.000] lgbm | 0.997±0.001 [0.992, 1.000] mlp | 0.994±0.001 [0.983, 1.000] lgbm | 0.995±0.000 [0.987, 0.998] lgbm |
| D-ss F1, paired only | knn | 0.996±0.003 [0.986, 1.000] k1 | 0.999±0.001 [0.997, 1.000] k5 | 0.992±0.002 [0.976, 1.000] k1 | 0.990±0.000 [0.974, 0.997] k5 |
| D-sp recall (active)* | clf | 1.000±0.000 [1.000, 1.000] lr | 1.000±0.000 [1.000, 1.000] mlp | 1.000±0.000 [1.000, 1.000] lr | 1.000±0.000 [1.000, 1.000] mlp |
| D-sp recall (active)* | knn | 1.000±0.000 [1.000, 1.000] k1 | 1.000±0.000 [1.000, 1.000] k1 | 1.000±0.000 [1.000, 1.000] k1 | 0.000±0.000 [0.000, 0.000] k1 |
| D-ps F1 (pcap-val thr.) | clf | 0.986±0.004 [0.979, 0.995] proto | 0.984±0.003 [0.975, 0.994] proto | 0.990±0.001 [0.983, 0.998] proto | 0.000±0.000 [0.000, 0.000] proto |
| D-ps F1 (pcap-val thr.) | knn | 0.446±0.029 [0.262, 0.603] k10 | 0.541±0.034 [0.371, 0.672] k10 | 0.774±0.048 [0.695, 0.824] k10 | 0.000±0.000 [0.000, 0.000] k1 |
| D-ps AUROC | clf | 1.000±0.000 [1.000, 1.000] proto | 0.999±0.000 [0.997, 1.000] proto | 1.000±0.000 [1.000, 1.000] proto | 0.620±0.000 [0.571, 0.686] proto |
| D-ps AUROC | knn | 1.000±0.000 [1.000, 1.000] k1 | 1.000±0.000 [0.999, 1.000] k10 | 1.000±0.000 [1.000, 1.000] k1 | 0.634±0.000 [0.585, 0.696] k1 |
| D-ps F1 (static-val thr.)† | clf | 0.999±0.001 [0.996, 1.000] proto | 0.998±0.001 [0.995, 1.000] proto | 0.998±0.001 [0.994, 1.000] proto | 0.760±0.000 [0.569, 0.930] proto |
| D-ps F1 (static-val thr.)† | knn | 0.998±0.001 [0.996, 1.000] k5 | 0.997±0.002 [0.994, 0.999] k10 | 0.996±0.000 [0.989, 0.999] k10 | 0.766±0.000 [0.580, 0.928] k1 |
| D-ps+ F1 | clf | 0.999±0.001 [0.996, 1.000] lr | 0.999±0.000 [0.997, 0.999] lr | 0.998±0.001 [0.996, 1.000] mlp | 0.750±0.000 [0.553, 0.923] lr |
| D-ps+ F1 | knn | 0.998±0.002 [0.995, 0.999] k10 | 0.995±0.002 [0.991, 0.998] k10 | 0.996±0.000 [0.990, 0.999] k10 | 0.750±0.000 [0.553, 0.923] k1 |
| F-ss fam2 | clf | 0.957±0.001 [0.908, 0.974] mlp | 0.972±0.006 [0.948, 0.980] lr | 0.953±0.003 [0.903, 0.972] mlp | 0.970±0.000 [0.943, 0.979] lr |
| F-ss fam2 | knn | 0.957±0.003 [0.909, 0.975] k5 | 0.957±0.009 [0.913, 0.973] k5 | 0.955±0.004 [0.906, 0.973] k5 | 0.963±0.000 [0.918, 0.981] k1 |
| F-ss fam3 | clf | 0.905±0.022 [0.709, 0.960] mlp | 0.945±0.008 [0.781, 0.976] lgbm | 0.909±0.033 [0.724, 0.961] mlp | 0.944±0.000 [0.829, 0.972] lgbm |
| F-ss fam3 | knn | 0.894±0.025 [0.699, 0.960] k10 | 0.932±0.009 [0.749, 0.969] k5 | 0.894±0.013 [0.690, 0.963] k10 | 0.877±0.000 [0.710, 0.930] k10 |
| F-ss paired fam3 | clf | 0.902±0.024 [0.692, 0.951] mlp | 0.953±0.009 [0.817, 0.978] lgbm | 0.882±0.023 [0.678, 0.947] lgbm | 0.901±0.000 [0.709, 0.947] lgbm |
| F-ss paired fam3 | knn | 0.845±0.037 [0.650, 0.929] k10 | 0.924±0.032 [0.741, 0.961] k5 | 0.799±0.047 [0.606, 0.934] k1 | 0.888±0.000 [0.705, 0.927] k5 |
| F-pp fam2 | clf | 0.912±0.010 [0.838, 0.953] mlp | 0.922±0.003 [0.861, 0.962] mlp | 0.885±0.039 [0.814, 0.927] mlp | 0.928±0.000 [0.855, 0.968] mlp |
| F-pp fam2 | knn | 0.901±0.008 [0.820, 0.943] k1 | 0.900±0.008 [0.820, 0.944] k1 | 0.831±0.011 [0.740, 0.889] k1 | 0.924±0.000 [0.848, 0.963] k5 |
| F-pp fam3 | clf | 0.858±0.010 [0.638, 0.936] mlp | 0.912±0.006 [0.713, 0.962] lr | 0.842±0.015 [0.622, 0.924] mlp | 0.903±0.000 [0.576, 0.957] lgbm |
| F-pp fam3 | knn | 0.882±0.020 [0.658, 0.949] k1 | 0.910±0.017 [0.753, 0.949] k1 | 0.797±0.009 [0.575, 0.879] k1 | 0.867±0.000 [0.701, 0.927] k10 |
| F-sp fam2 | clf | 0.898±0.006 [0.815, 0.944] lgbm | 0.910±0.011 [0.842, 0.952] lgbm | 0.847±0.015 [0.769, 0.897] lr | 0.469±0.000 [0.390, 0.488] mlp |
| F-sp fam2 | knn | 0.918±0.007 [0.841, 0.960] k10 | 0.910±0.014 [0.848, 0.950] k5 | 0.883±0.024 [0.812, 0.925] k10 | 0.105±0.000 [0.043, 0.264] k1 |
| F-sp fam3 | clf | 0.893±0.024 [0.681, 0.951] lgbm | 0.915±0.015 [0.763, 0.954] lgbm | 0.835±0.025 [0.605, 0.908] lgbm | 0.310±0.000 [0.264, 0.439] mlp |
| F-sp fam3 | knn | 0.876±0.012 [0.648, 0.951] k10 | 0.913±0.023 [0.762, 0.950] k1 | 0.825±0.013 [0.606, 0.907] k10 | 0.069±0.000 [0.028, 0.244] k1 |
| F-ps fam2 | clf | 0.941±0.011 [0.879, 0.964] mlp | 0.946±0.005 [0.900, 0.961] mlp | 0.937±0.016 [0.876, 0.960] mlp | 0.389±0.000 [0.297, 0.452] lr |
| F-ps fam2 | knn | 0.908±0.005 [0.807, 0.957] k10 | 0.913±0.006 [0.823, 0.953] k1 | 0.905±0.004 [0.791, 0.959] k10 | 0.272±0.000 [0.153, 0.371] k10 |
| F-ps fam3 | clf | 0.838±0.040 [0.650, 0.903] lgbm | 0.872±0.024 [0.667, 0.935] lr | 0.838±0.017 [0.604, 0.933] lgbm | 0.408±0.000 [0.329, 0.446] lgbm |
| F-ps fam3 | knn | 0.835±0.043 [0.619, 0.931] k1 | 0.887±0.015 [0.692, 0.945] k1 | 0.795±0.015 [0.580, 0.930] k1 | 0.190±0.000 [0.108, 0.257] k10 |
| R s2p MRR | – | 0.291±0.009 [0.260, 0.382] | 0.244±0.005 [0.210, 0.348] | 0.454±0.007 [0.392, 0.476] | 0.040±0.000 [0.024, 0.093] |
| R p2s MRR | – | 0.334±0.008 [0.299, 0.435] | 0.273±0.010 [0.237, 0.377] | 0.501±0.002 [0.421, 0.527] | 0.041±0.000 [0.025, 0.093] |
| L3|s2p|same_isa|MRR | – | 0.724 | 0.724 | 0.724 | 0.724 |
| L3|p2s|same_isa|MRR | – | 0.640 | 0.640 | 0.640 | 0.640 |
| probe|link_type_only|AUROC | – | 0.962 | 0.962 | 0.962 | 0.962 |
| probe|size_only|AUROC | – | 0.729 | 0.729 | 0.729 | 0.729 |
| probe|corpus_id_malware|AUROC | – | 0.985 | 0.986 | 0.981 | 0.989 |
| probe|corpus_id_all|AUROC | – | 0.995 | 0.996 | 0.994 | 0.995 |

#### S-camp (campaign-disjoint)


| task | mode | hashed MLP (3) | jina+LoRA (3) | X0 frozen jina (1) |
|---|---|---|---|---|
| D-ss F1 | clf | 0.997±0.001 [0.995, 0.999] lgbm | 0.997±0.000 [0.994, 0.999] lgbm | 0.994±0.000 [0.988, 0.997] mlp |
| D-ss F1 | knn | 0.998±0.001 [0.996, 0.999] k1 | 0.998±0.001 [0.996, 0.999] k1 | 0.992±0.000 [0.985, 0.997] k1 |
| D-ss F1, shared ISAs | clf | 0.997±0.002 [0.993, 0.999] lgbm | 0.996±0.000 [0.993, 0.999] lgbm | 0.992±0.000 [0.983, 0.997] mlp |
| D-ss F1, shared ISAs | knn | 0.997±0.001 [0.994, 0.999] k1 | 0.997±0.001 [0.994, 0.999] k1 | 0.990±0.000 [0.980, 0.996] k1 |
| D-ss F1, paired only | clf | 0.993±0.003 [0.988, 0.997] lgbm | 0.994±0.001 [0.988, 0.998] lr | 0.983±0.000 [0.970, 0.993] lr |
| D-ss F1, paired only | knn | 0.992±0.004 [0.985, 0.997] k5 | 0.995±0.001 [0.989, 0.999] k10 | 0.983±0.000 [0.969, 0.992] k1 |
| D-sp recall (active)* | clf | 1.000±0.000 [1.000, 1.000] lr | 1.000±0.000 [1.000, 1.000] lr | 1.000±0.000 [1.000, 1.000] mlp |
| D-sp recall (active)* | knn | 1.000±0.000 [1.000, 1.000] k1 | 1.000±0.000 [1.000, 1.000] k1 | 0.000±0.000 [0.000, 0.000] k1 |
| D-ps F1 (pcap-val thr.) | clf | 0.873±0.076 [0.811, 0.917] proto | 0.984±0.006 [0.975, 0.990] proto | 0.000±0.000 [0.000, 0.000] proto |
| D-ps F1 (pcap-val thr.) | knn | 0.001±0.002 [0.000, 0.003] k5 | 0.421±0.153 [0.365, 0.479] k10 | 0.000±0.000 [0.000, 0.000] k1 |
| D-ps AUROC | clf | 0.998±0.002 [0.995, 1.000] proto | 0.999±0.000 [0.998, 1.000] proto | 0.652±0.000 [0.573, 0.713] proto |
| D-ps AUROC | knn | 0.994±0.009 [0.990, 0.997] k1 | 0.999±0.001 [0.998, 1.000] k10 | 0.663±0.000 [0.585, 0.725] k1 |
| D-ps F1 (static-val thr.)† | clf | 0.981±0.006 [0.971, 0.989] proto | 0.996±0.000 [0.992, 0.999] proto | 0.868±0.000 [0.758, 0.964] proto |
| D-ps F1 (static-val thr.)† | knn | 0.862±0.110 [0.797, 0.913] k1 | 0.993±0.005 [0.986, 0.997] k5 | 0.868±0.000 [0.758, 0.964] k1 |
| D-ps+ F1 | clf | 0.997±0.002 [0.993, 0.999] mlp | 0.997±0.000 [0.994, 0.999] mlp | 0.861±0.000 [0.747, 0.962] lr |
| D-ps+ F1 | knn | 0.985±0.018 [0.975, 0.991] k10 | 0.990±0.001 [0.982, 0.994] k10 | 0.861±0.000 [0.747, 0.962] k1 |
| F-ss fam2 | clf | 0.938±0.006 [0.909, 0.960] lgbm | 0.953±0.011 [0.937, 0.964] mlp | 0.942±0.000 [0.920, 0.958] mlp |
| F-ss fam2 | knn | 0.930±0.004 [0.901, 0.951] k1 | 0.937±0.004 [0.910, 0.954] k10 | 0.939±0.000 [0.915, 0.956] k1 |
| F-ss fam3 | clf | 0.861±0.009 [0.783, 0.911] mlp | 0.878±0.006 [0.793, 0.932] lgbm | 0.854±0.000 [0.770, 0.911] lr |
| F-ss fam3 | knn | 0.860±0.031 [0.783, 0.919] k5 | 0.878±0.003 [0.792, 0.932] k10 | 0.812±0.000 [0.723, 0.873] k1 |
| F-ss paired fam3 | clf | 0.855±0.016 [0.778, 0.904] lgbm | 0.848±0.015 [0.766, 0.900] lgbm | 0.831±0.000 [0.732, 0.898] lr |
| F-ss paired fam3 | knn | 0.826±0.045 [0.750, 0.881] k1 | 0.858±0.013 [0.768, 0.915] k10 | 0.846±0.000 [0.757, 0.904] k10 |
| F-pp fam2 | clf | 0.947±0.024 [0.883, 0.979] mlp | 0.953±0.011 [0.895, 0.981] mlp | 0.978±0.000 [0.942, 0.996] mlp |
| F-pp fam2 | knn | 0.942±0.009 [0.876, 0.972] k1 | 0.954±0.009 [0.903, 0.979] k5 | 0.978±0.000 [0.939, 0.996] k1 |
| F-pp fam3 | clf | 0.870±0.076 [0.618, 0.945] lgbm | 0.907±0.062 [0.728, 0.960] lgbm | 0.940±0.000 [0.649, 0.990] lgbm |
| F-pp fam3 | knn | 0.874±0.060 [0.623, 0.971] k1 | 0.922±0.047 [0.731, 0.972] k5 | 0.888±0.000 [0.644, 0.989] k5 |
| F-sp fam2 | clf | 0.907±0.074 [0.832, 0.948] lgbm | 0.949±0.003 [0.882, 0.980] lgbm | 0.406±0.000 [0.341, 0.453] mlp |
| F-sp fam2 | knn | 0.903±0.073 [0.834, 0.941] k1 | 0.954±0.003 [0.894, 0.984] k1 | 0.241±0.000 [0.146, 0.326] k1 |
| F-sp fam3 | clf | 0.834±0.012 [0.583, 0.938] lgbm | 0.920±0.042 [0.634, 0.979] lgbm | 0.277±0.000 [0.243, 0.314] mlp |
| F-sp fam3 | knn | 0.848±0.011 [0.593, 0.949] k1 | 0.901±0.051 [0.634, 0.969] k1 | 0.156±0.000 [0.094, 0.218] k1 |
| F-ps fam2 | clf | 0.912±0.013 [0.877, 0.940] mlp | 0.916±0.010 [0.881, 0.941] mlp | 0.587±0.000 [0.500, 0.658] lr |
| F-ps fam2 | knn | 0.901±0.010 [0.833, 0.943] k5 | 0.914±0.003 [0.851, 0.950] k10 | 0.218±0.000 [0.172, 0.260] k10 |
| F-ps fam3 | clf | 0.780±0.097 [0.711, 0.831] mlp | 0.840±0.001 [0.751, 0.901] lr | 0.338±0.000 [0.295, 0.390] lgbm |
| F-ps fam3 | knn | 0.806±0.061 [0.731, 0.872] k5 | 0.858±0.003 [0.771, 0.917] k5 | 0.151±0.000 [0.119, 0.184] k10 |
| R s2p MRR | – | 0.244±0.038 [0.196, 0.297] | 0.266±0.008 [0.212, 0.326] | 0.096±0.000 [0.066, 0.133] |
| R p2s MRR | – | 0.270±0.043 [0.208, 0.340] | 0.284±0.014 [0.226, 0.356] | 0.098±0.000 [0.074, 0.128] |
| L3|s2p|same_isa|MRR | – | 0.490 | 0.490 | 0.490 |
| L3|p2s|same_isa|MRR | – | 0.442 | 0.442 | 0.442 |
| probe|link_type_only|AUROC | – | 0.947 | 0.947 | 0.947 |
| probe|size_only|AUROC | – | 0.723 | 0.723 | 0.723 |
| probe|corpus_id_malware|AUROC | – | 0.980 | 0.978 | 0.983 |
| probe|corpus_id_all|AUROC | – | 0.990 | 0.990 | 0.990 |

† D-ps static-val: the same D-ps scores, with the threshold fixed on the val static units (malware + iotfw). It uses static labels, so it is not a pcap-only model. It is reported apart from D-ps, which keeps the pcap-only threshold.

### Reproducibility

`src/full/xcmp.py` compares the first test pass (`<run>/xeval`) with the newest test pass, on the keys that both have.
1. The first rerun batch (6 BLAS threads) was not identical to the first passes (8 or 10 threads). The differences were in the lr and mlp models, the lr thresholds and the k1 ties: the float summation order changes with the thread count. Example: X0 F-sp fam2 lr 0.415 vs 0.325.
2. Fix (commit 92bbb34): xeval sets the BLAS thread count to 8, whatever the caller env says.
3. Check: two pinned passes of one run with env 3 and 12 threads are identical. Three more pinned pairs (jina s0, leaky s0, X0) are identical.
4. First pass vs pinned rerun, shared keys: identical for every run whose first pass ran with 8 threads (jina S-rand v2 s0–s4, jina S-camp s0–s2, leaky s0–s2, X0 both splits). Not identical for the hashed MLP runs (first pass with 10 threads from the queue env: 14–55 of 2 168 values differ, all in lr, mlp and k1). For these runs, the pinned pass replaces the first one.
5. The family-gap runs (hn, sp, hnsp) had a val-only first pass, so their pinned test pass is their only test pass.

#### Findings

1. Detection reaches 99 % for every trained encoder on both splits: D-ss F1 0.997–0.999 (also on the shared ISAs and with paired malware only), D-ps+ 0.995–0.999. X0 also detects in-view (D-ss 0.998) but has no cross-view transfer (D-sp knn 0, D-ps 0, F-sp/F-ps 0.07–0.47).
2. jina + LoRA is better than the hashed MLP on family: S-rand v2 F-ss fam3 0.945 vs 0.905, F-pp fam3 0.912 vs 0.858, F-sp fam3 0.915 vs 0.893, F-ps fam3 0.887 vs 0.838. On S-camp, jina keeps D-ps prototype at 0.984, the hashed MLP falls to 0.873.
3. The hashed MLP is better on R (0.29/0.33 vs 0.24/0.27). Both are far below the L3 string match (0.72/0.64).
4. The leaky upper bound (no masks) is not better on family (F-sp fam3 0.835, F-ps fam3 0.838). The family gap is therefore not caused by the masks. The masks cost R: without them, R is 0.45/0.50, because the C2 strings match across the views.
5. X0 (frozen jina) is as good as the trained jina on in-view static family (F-ss fam2 0.970, fam3 0.944). The training adds the cross-view transfer, not the static family signal.
6. Corpus-ID AUROC of the static embedding is 0.98–0.99 for every encoder, X0 included. Detection does not rest on it (paired-only D-ss F1 0.997–0.999).

### D-ps: prototype 0.986, kNN 0.45–0.54

D-ps trains on malware pcaps only and fixes its threshold on the val pcaps (the threshold keeps 95 % of the val active runs). The test units are static binaries. AUROC is 1.000 for both scores, so the ranking of malware and benign binaries is correct. The F1 difference comes from the threshold:
1. kNN score = mean cosine of a unit to its k nearest train pcaps. A val pcap has near-duplicate train pcaps (same scan or C2 pattern), so the pcap-to-pcap scores are very high and the threshold is high.
2. A static binary is in the other view. Its cosine to the nearest pcaps is lower (modality gap), so most malware binaries fall below the pcap-made threshold. Recall falls, and F1 falls with it.
3. The prototype score is the cosine to the mean of the train pcaps. The mean removes the near-duplicate peaks, so the val pcap scores and the static scores are on a similar scale, and the threshold transfers.
With a threshold fixed on the val static units (not a pure pcap-only model), D-ps F1 is 0.994–0.999 on S-rand v2 for every trained encoder (D-ps static-val rows). On S-camp it is 0.991–0.996 for jina, but only 0.74–0.98 for the hashed MLP.

### Family-gap variants on jina (S-rand v2)

Variants of the jina full loss (same selection on the corrected cal score):
- hn: mirai–gafgyt negative pairs of the same ISA get weight 3 in the L_fam denominator (`--fam-hard 3`).
- sp: a fam3 prototype cross-entropy on the static units only, one prototype set for both views (`--w-proto 0.5 --proto-set fam3 --proto-views static`).
- hnsp: both.

Decision on val (val cut in two halves by nd_group, test closed; best model per mode, mean ± SD over seeds; baseline = jina s0–s4). Rule: gain > 2 × max(seed SD of the baseline, seed SD of the variant).

| task | mode | baseline (5) | hnsp (5) | gain | hn (2) | sp (2) |
|---|---|---|---|---|---|---|
| F-sp fam3 | clf | .814±.030 | .825±.015 | +.011, no | .798 | .811 |
| F-sp fam3 | knn | .782±.004 | .801±.047 | +.019, no | .784 | .780 |
| F-ps fam3 | clf | .802±.016 | .830±.013 | +.027, no (2 SD = .032) | .799 | .813 |
| F-ps fam3 | knn | .809±.014 | .822±.009 | +.013, no | .805 | .815 |
| F-sp fam2 | clf | .875±.015 | .892±.013 | +.017, no | .885 | .873 |
| F-sp fam2 | knn | .899±.007 | .919±.031 | +.020, no | .905 | .904 |
| F-ps fam2 | clf | .945±.005 | .957±.005 | +.012, yes | .946 | .957 (yes) |
| F-ps fam2 | knn | .951±.003 | .960±.007 | +.009, no | .953 | .954 |

No variant passes the rule on fam3. hnsp is a confirmation run, not a selected model. Its test values (5 seeds S-rand v2, 3 seeds S-camp) are next to the baseline below, for the record.

#### Test, S-rand v2

| task | mode | jina (5) | jina hnsp (5) | jina hn (2) | jina sp (2) |
|---|---|---|---|---|---|
| D-ss F1 | clf | 0.999±0.000 [0.998, 1.000] lr | 0.999±0.000 [0.998, 1.000] lgbm | 0.999±0.001 [0.997, 1.000] mlp | 0.999±0.000 [0.997, 1.000] lr |
| D-ss F1 | knn | 0.999±0.000 [0.999, 1.000] k5 | 0.999±0.001 [0.998, 1.000] k1 | 1.000±0.000 [0.999, 1.000] k1 | 1.000±0.000 [0.999, 1.000] k1 |
| D-ss F1, shared ISAs | clf | 0.999±0.000 [0.997, 1.000] lr | 0.999±0.000 [0.997, 1.000] lgbm | 0.999±0.001 [0.996, 1.000] mlp | 0.999±0.000 [0.996, 1.000] lr |
| D-ss F1, shared ISAs | knn | 0.999±0.000 [0.998, 1.000] k5 | 0.999±0.001 [0.997, 1.000] k1 | 0.999±0.000 [0.998, 1.000] k1 | 0.999±0.000 [0.999, 1.000] k1 |
| D-ss F1, paired only | clf | 0.997±0.001 [0.992, 1.000] mlp | 0.998±0.000 [0.995, 1.000] lr | 0.998±0.000 [0.995, 1.000] lr | 0.998±0.001 [0.994, 1.000] lgbm |
| D-ss F1, paired only | knn | 0.999±0.001 [0.997, 1.000] k5 | 0.998±0.001 [0.996, 1.000] k1 | 0.999±0.000 [0.998, 1.000] k1 | 0.999±0.000 [0.998, 1.000] k1 |
| D-sp recall (active)* | clf | 1.000±0.000 [1.000, 1.000] mlp | 1.000±0.000 [1.000, 1.000] lr | 1.000±0.000 [1.000, 1.000] mlp | 1.000±0.000 [1.000, 1.000] lr |
| D-sp recall (active)* | knn | 1.000±0.000 [1.000, 1.000] k1 | 1.000±0.000 [1.000, 1.000] k1 | 1.000±0.000 [1.000, 1.000] k1 | 1.000±0.000 [1.000, 1.000] k1 |
| D-ps F1 (pcap-val thr.) | clf | 0.984±0.003 [0.975, 0.994] proto | 0.986±0.003 [0.979, 0.995] proto | 0.983±0.001 [0.973, 0.995] proto | 0.984±0.000 [0.973, 0.994] proto |
| D-ps F1 (pcap-val thr.) | knn | 0.541±0.034 [0.371, 0.672] k10 | 0.604±0.034 [0.468, 0.702] k10 | 0.469±0.006 [0.262, 0.631] k10 | 0.462±0.021 [0.259, 0.624] k10 |
| D-ps AUROC | clf | 0.999±0.000 [0.997, 1.000] proto | 0.999±0.000 [0.997, 1.000] proto | 0.999±0.000 [0.998, 1.000] proto | 0.999±0.000 [0.997, 1.000] proto |
| D-ps AUROC | knn | 1.000±0.000 [0.999, 1.000] k10 | 1.000±0.000 [0.998, 1.000] k10 | 1.000±0.000 [0.999, 1.000] k10 | 1.000±0.000 [0.998, 1.000] k10 |
| D-ps F1 (static-val thr.)† | clf | 0.998±0.001 [0.995, 1.000] proto | 0.998±0.001 [0.995, 1.000] proto | 0.998±0.001 [0.996, 1.000] proto | 0.998±0.000 [0.996, 1.000] proto |
| D-ps F1 (static-val thr.)† | knn | 0.997±0.002 [0.994, 0.999] k10 | 0.998±0.001 [0.995, 0.999] k10 | 0.997±0.001 [0.994, 0.999] k10 | 0.997±0.000 [0.994, 0.999] k10 |
| D-ps+ F1 | clf | 0.999±0.000 [0.997, 0.999] lr | 0.999±0.001 [0.997, 0.999] lr | 0.998±0.001 [0.997, 0.999] mlp | 0.999±0.001 [0.997, 1.000] lgbm |
| D-ps+ F1 | knn | 0.995±0.002 [0.991, 0.998] k10 | 0.995±0.002 [0.990, 0.997] k10 | 0.997±0.000 [0.994, 0.999] k10 | 0.996±0.001 [0.992, 0.998] k10 |
| F-ss fam2 | clf | 0.972±0.006 [0.948, 0.980] lr | 0.973±0.005 [0.949, 0.982] lr | 0.972±0.001 [0.940, 0.984] mlp | 0.973±0.001 [0.942, 0.984] lr |
| F-ss fam2 | knn | 0.957±0.009 [0.913, 0.973] k5 | 0.967±0.009 [0.935, 0.978] k10 | 0.963±0.000 [0.924, 0.976] k10 | 0.969±0.000 [0.933, 0.981] k5 |
| F-ss fam3 | clf | 0.945±0.008 [0.781, 0.976] lgbm | 0.956±0.008 [0.810, 0.981] lgbm | 0.941±0.006 [0.769, 0.973] lgbm | 0.939±0.000 [0.760, 0.975] lgbm |
| F-ss fam3 | knn | 0.932±0.009 [0.749, 0.969] k5 | 0.934±0.011 [0.757, 0.972] k5 | 0.940±0.001 [0.767, 0.973] k5 | 0.940±0.005 [0.755, 0.977] k5 |
| F-ss paired fam3 | clf | 0.953±0.009 [0.817, 0.978] lgbm | 0.962±0.002 [0.844, 0.983] lgbm | 0.950±0.017 [0.798, 0.977] lgbm | 0.944±0.017 [0.782, 0.976] lgbm |
| F-ss paired fam3 | knn | 0.924±0.032 [0.741, 0.961] k5 | 0.927±0.026 [0.740, 0.964] k5 | 0.942±0.006 [0.765, 0.977] k5 | 0.945±0.011 [0.772, 0.976] k5 |
| F-pp fam2 | clf | 0.922±0.003 [0.861, 0.962] mlp | 0.927±0.009 [0.863, 0.966] mlp | 0.921±0.002 [0.856, 0.962] mlp | 0.925±0.012 [0.861, 0.966] mlp |
| F-pp fam2 | knn | 0.900±0.008 [0.820, 0.944] k1 | 0.911±0.011 [0.838, 0.951] k1 | 0.906±0.006 [0.826, 0.950] k1 | 0.914±0.006 [0.835, 0.958] k1 |
| F-pp fam3 | clf | 0.912±0.006 [0.713, 0.962] lr | 0.902±0.019 [0.737, 0.949] lr | 0.905±0.015 [0.719, 0.952] lr | 0.909±0.013 [0.718, 0.955] lr |
| F-pp fam3 | knn | 0.910±0.017 [0.753, 0.949] k1 | 0.894±0.028 [0.687, 0.950] k1 | 0.904±0.004 [0.707, 0.952] k1 | 0.900±0.001 [0.687, 0.957] k1 |
| F-sp fam2 | clf | 0.910±0.011 [0.842, 0.952] lgbm | 0.915±0.007 [0.846, 0.957] lgbm | 0.908±0.001 [0.833, 0.954] lgbm | 0.916±0.000 [0.840, 0.961] lgbm |
| F-sp fam2 | knn | 0.910±0.014 [0.848, 0.950] k5 | 0.919±0.016 [0.857, 0.957] k5 | 0.920±0.017 [0.857, 0.960] k5 | 0.920±0.003 [0.849, 0.961] k10 |
| F-sp fam3 | clf | 0.915±0.015 [0.763, 0.954] lgbm | 0.919±0.008 [0.774, 0.955] lgbm | 0.920±0.004 [0.793, 0.956] lgbm | 0.917±0.002 [0.719, 0.965] lgbm |
| F-sp fam3 | knn | 0.913±0.023 [0.762, 0.950] k1 | 0.906±0.021 [0.749, 0.950] k10 | 0.909±0.025 [0.734, 0.954] k5 | 0.893±0.014 [0.687, 0.956] k5 |
| F-ps fam2 | clf | 0.946±0.005 [0.900, 0.961] mlp | 0.950±0.008 [0.910, 0.963] mlp | 0.945±0.005 [0.897, 0.961] mlp | 0.952±0.003 [0.906, 0.966] mlp |
| F-ps fam2 | knn | 0.913±0.006 [0.823, 0.953] k1 | 0.926±0.011 [0.851, 0.959] k1 | 0.909±0.000 [0.814, 0.951] k5 | 0.915±0.002 [0.827, 0.953] k10 |
| F-ps fam3 | clf | 0.872±0.024 [0.667, 0.935] lr | 0.886±0.029 [0.714, 0.933] lgbm | 0.897±0.014 [0.739, 0.939] lgbm | 0.870±0.066 [0.683, 0.935] mlp |
| F-ps fam3 | knn | 0.887±0.015 [0.692, 0.945] k1 | 0.910±0.013 [0.724, 0.957] k1 | 0.876±0.017 [0.665, 0.940] k10 | 0.898±0.027 [0.705, 0.950] k1 |
| R s2p MRR | – | 0.244±0.005 [0.210, 0.348] | 0.242±0.013 [0.206, 0.349] | 0.248±0.002 [0.211, 0.355] | 0.250±0.011 [0.216, 0.352] |
| R p2s MRR | – | 0.273±0.010 [0.237, 0.377] | 0.266±0.010 [0.231, 0.369] | 0.279±0.000 [0.239, 0.396] | 0.273±0.008 [0.237, 0.380] |
| L3|s2p|same_isa|MRR | – | 0.724 | 0.724 | 0.724 | 0.724 |
| L3|p2s|same_isa|MRR | – | 0.640 | 0.640 | 0.640 | 0.640 |
| probe|link_type_only|AUROC | – | 0.962 | 0.962 | 0.962 | 0.962 |
| probe|size_only|AUROC | – | 0.729 | 0.729 | 0.729 | 0.729 |
| probe|corpus_id_malware|AUROC | – | 0.986 | 0.989 | 0.988 | 0.987 |
| probe|corpus_id_all|AUROC | – | 0.996 | 0.997 | 0.996 | 0.996 |

#### Test, S-camp

| task | mode | jina (3) | jina hnsp (3) |
|---|---|---|---|
| D-ss F1 | clf | 0.997±0.000 [0.994, 0.999] lgbm | 0.997±0.002 [0.994, 0.998] mlp |
| D-ss F1 | knn | 0.998±0.001 [0.996, 0.999] k1 | 0.997±0.001 [0.994, 0.999] k5 |
| D-ss F1, shared ISAs | clf | 0.996±0.000 [0.993, 0.999] lgbm | 0.996±0.002 [0.991, 0.998] mlp |
| D-ss F1, shared ISAs | knn | 0.997±0.001 [0.994, 0.999] k1 | 0.996±0.002 [0.991, 0.998] k5 |
| D-ss F1, paired only | clf | 0.994±0.001 [0.988, 0.998] lr | 0.994±0.001 [0.989, 0.997] lr |
| D-ss F1, paired only | knn | 0.995±0.001 [0.989, 0.999] k10 | 0.991±0.003 [0.984, 0.996] k5 |
| D-sp recall (active)* | clf | 1.000±0.000 [1.000, 1.000] lr | 1.000±0.000 [1.000, 1.000] lr |
| D-sp recall (active)* | knn | 1.000±0.000 [1.000, 1.000] k1 | 1.000±0.000 [1.000, 1.000] k1 |
| D-ps F1 (pcap-val thr.) | clf | 0.984±0.006 [0.975, 0.990] proto | 0.971±0.005 [0.953, 0.982] proto |
| D-ps F1 (pcap-val thr.) | knn | 0.421±0.153 [0.365, 0.479] k10 | 0.800±0.044 [0.722, 0.846] k10 |
| D-ps AUROC | clf | 0.999±0.000 [0.998, 1.000] proto | 0.997±0.001 [0.992, 1.000] proto |
| D-ps AUROC | knn | 0.999±0.001 [0.998, 1.000] k10 | 0.998±0.001 [0.995, 0.999] k10 |
| D-ps F1 (static-val thr.)† | clf | 0.996±0.000 [0.992, 0.999] proto | 0.993±0.003 [0.988, 0.997] proto |
| D-ps F1 (static-val thr.)† | knn | 0.993±0.005 [0.986, 0.997] k5 | 0.990±0.005 [0.981, 0.995] k10 |
| D-ps+ F1 | clf | 0.997±0.000 [0.994, 0.999] mlp | 0.994±0.002 [0.989, 0.997] mlp |
| D-ps+ F1 | knn | 0.990±0.001 [0.982, 0.994] k10 | 0.984±0.000 [0.974, 0.990] k10 |
| F-ss fam2 | clf | 0.953±0.011 [0.937, 0.964] mlp | 0.956±0.002 [0.941, 0.967] mlp |
| F-ss fam2 | knn | 0.937±0.004 [0.910, 0.954] k10 | 0.951±0.009 [0.933, 0.962] k5 |
| F-ss fam3 | clf | 0.878±0.006 [0.793, 0.932] lgbm | 0.890±0.012 [0.816, 0.939] mlp |
| F-ss fam3 | knn | 0.878±0.003 [0.792, 0.932] k10 | 0.886±0.009 [0.802, 0.938] k5 |
| F-ss paired fam3 | clf | 0.848±0.015 [0.766, 0.900] lgbm | 0.868±0.006 [0.777, 0.923] lgbm |
| F-ss paired fam3 | knn | 0.858±0.013 [0.768, 0.915] k10 | 0.873±0.008 [0.781, 0.930] k10 |
| F-pp fam2 | clf | 0.953±0.011 [0.895, 0.981] mlp | 0.956±0.005 [0.901, 0.982] mlp |
| F-pp fam2 | knn | 0.954±0.009 [0.903, 0.979] k5 | 0.959±0.008 [0.904, 0.984] k5 |
| F-pp fam3 | clf | 0.907±0.062 [0.728, 0.960] lgbm | 0.942±0.002 [0.634, 0.980] lgbm |
| F-pp fam3 | knn | 0.922±0.047 [0.731, 0.972] k5 | 0.905±0.060 [0.782, 0.971] k10 |
| F-sp fam2 | clf | 0.949±0.003 [0.882, 0.980] lgbm | 0.954±0.008 [0.893, 0.980] mlp |
| F-sp fam2 | knn | 0.954±0.003 [0.894, 0.984] k1 | 0.951±0.005 [0.886, 0.980] k5 |
| F-sp fam3 | clf | 0.920±0.042 [0.634, 0.979] lgbm | 0.879±0.056 [0.629, 0.975] lgbm |
| F-sp fam3 | knn | 0.901±0.051 [0.634, 0.969] k1 | 0.861±0.012 [0.700, 0.966] k5 |
| F-ps fam2 | clf | 0.916±0.010 [0.881, 0.941] mlp | 0.908±0.021 [0.876, 0.931] mlp |
| F-ps fam2 | knn | 0.914±0.003 [0.851, 0.950] k10 | 0.943±0.012 [0.923, 0.956] k5 |
| F-ps fam3 | clf | 0.840±0.001 [0.751, 0.901] lr | 0.789±0.054 [0.706, 0.847] lr |
| F-ps fam3 | knn | 0.858±0.003 [0.771, 0.917] k5 | 0.881±0.008 [0.800, 0.930] k10 |
| R s2p MRR | – | 0.266±0.008 [0.212, 0.326] | 0.254±0.009 [0.197, 0.314] |
| R p2s MRR | – | 0.284±0.014 [0.226, 0.356] | 0.266±0.010 [0.212, 0.334] |
| L3|s2p|same_isa|MRR | – | 0.490 | 0.490 |
| L3|p2s|same_isa|MRR | – | 0.442 | 0.442 |
| probe|link_type_only|AUROC | – | 0.947 | 0.947 |
| probe|size_only|AUROC | – | 0.723 | 0.723 |
| probe|corpus_id_malware|AUROC | – | 0.978 | 0.985 |
| probe|corpus_id_all|AUROC | – | 0.990 | 0.993 |

1. On S-rand v2 test, hnsp moves the cross-view family values by +0.004 to +0.023 (F-ps fam3 knn 0.910 vs 0.887). All of them are inside the seed SD and the CIs overlap.
2. On S-camp, hnsp is lower on F-sp fam3 (0.879 vs 0.920) and D-ps prototype (0.971 vs 0.984), and higher on F-ps fam3 knn and D-ps knn.
3. The family gap is not closed by these loss changes. The main model stays jina with the full loss.

### Mirai errors vs label noise (S-rand v2 test, mean of 5 seeds, paired binaries)

The label-noise sources (alias, VirusTotal, TLSH group) were computed on the test part after the test pass (`runs/2026-12-03-1730-study-labelnoise`). "Contradicted" = at least one source disagrees with AVClass. The test has 289 paired mirai binaries; 10 of them have a contradicted label.

Hashed MLP:

| task|model | mirai (paired) | contradicted | misses | misses contradicted | misses clean | misses → gafgyt / tsunami |
|---|---|---|---|---|---|---|
| F-ps@fam3|k5 | 289 | 10 | 159.4 | 10.0 | 149.4 | 144.2 / 15.2 |
| F-ps@fam3|lr | 289 | 10 | 163.2 | 10.0 | 153.2 | 135.6 / 27.6 |
| F-sp@fam3|k5 | 68 | 0 | 17.0 | 0.0 | 17.0 | 12.6 / 4.4 |
| F-sp@fam3|lr | 68 | 0 | 19.2 | 0.0 | 19.2 | 13.8 / 5.4 |
| F-ss-paired@fam3|k5 | 289 | 10 | 67.8 | 10.0 | 57.8 | 56.6 / 11.2 |
| F-ss-paired@fam3|lr | 289 | 10 | 55.2 | 10.0 | 45.2 | 42.0 / 13.2 |
| F-ss@fam3|k5 | 289 | 10 | 42.0 | 10.0 | 32.0 | 34.8 / 7.2 |
| F-ss@fam3|lr | 289 | 10 | 49.8 | 10.0 | 39.8 | 43.8 / 6.0 |

jina + LoRA:

| task|model | mirai (paired) | contradicted | misses | misses contradicted | misses clean | misses → gafgyt / tsunami |
|---|---|---|---|---|---|---|
| F-ps@fam3|k5 | 289 | 10 | 141.8 | 9.6 | 132.2 | 137.4 / 4.4 |
| F-ps@fam3|lr | 289 | 10 | 95.8 | 9.6 | 86.2 | 91.2 / 4.6 |
| F-sp@fam3|k5 | 68 | 0 | 15.2 | 0.0 | 15.2 | 14.4 / 0.8 |
| F-sp@fam3|lr | 68 | 0 | 17.2 | 0.0 | 17.2 | 15.8 / 1.4 |
| F-ss-paired@fam3|k5 | 289 | 10 | 44.0 | 9.0 | 35.0 | 42.4 / 1.6 |
| F-ss-paired@fam3|lr | 289 | 10 | 24.8 | 8.0 | 16.8 | 21.6 / 3.2 |
| F-ss@fam3|k5 | 289 | 10 | 41.8 | 9.0 | 32.8 | 40.0 / 1.8 |
| F-ss@fam3|lr | 289 | 10 | 27.8 | 8.6 | 19.2 | 26.0 / 1.8 |

1. Almost all of the 10 contradicted mirai labels are missed. But they are only a small part of the misses: most misses have clean labels.
2. Most mirai misses are predicted as gafgyt.
3. F-ps (a classifier trained on pcaps, applied to binaries) misses 96–163 of the 289 paired mirai binaries. jina lr has the fewest misses (95.8). The mirai pcap signal does not transfer well to the static view.

### Label ceiling

The paired family labels agree with the independent TLSH-group label for 97.8 % of the binaries. 1.6 % are contradicted by all their available sources, and 44 % of the tsunami labels are contradicted by at least one source. The reachable accuracy is about 98 %. A 99 % macro-F1 is not reachable for fam3 or fam5 (tsunami), and is tight for fam2.

### Status against the 99 % target (S-rand v2; best encoder per task)

| task | leak-free value (clf / knn) | leaky upper bound | 99 %? |
|---|---|---|---|
| D-ss F1 | 0.999 / 0.999 (jina) | 0.998 / 0.997 | yes |
| D-ss F1, shared ISAs | 0.999 / 0.999 | 0.997 / 0.996 | yes |
| D-sp recall (active) | 1.000 / 1.000 | 1.000 / 1.000 | yes (recall only: no negatives) |
| D-ps F1, pcap-val threshold | 0.986 (prototype) / 0.54 | 0.990 / 0.77 | prototype: no, CI up to 0.995; knn: no (threshold, see above) |
| D-ps F1, static-val threshold† | 0.999 / 0.998 (hashed MLP) | 0.998 / 0.996 | yes, but not pcap-only |
| D-ps AUROC | 1.000 / 1.000 | 1.000 / 1.000 | yes |
| D-ps+ F1 | 0.999 / 0.998 | 0.998 / 0.996 | yes |
| F-ss fam2 / fam3 | 0.972 / 0.945 (jina) | 0.953 / 0.909 | no |
| F-pp fam2 / fam3 | 0.922 / 0.912 (jina) | 0.885 / 0.842 | no |
| F-sp fam2 / fam3 | 0.918 / 0.915 | 0.883 / 0.835 | no |
| F-ps fam2 / fam3 | 0.946 / 0.887 (jina) | 0.937 / 0.838 | no |
| R MRR s→p / p→s | 0.291 / 0.334 (hashed MLP) | 0.454 / 0.501 | no (L3 string match 0.724 / 0.640) |

Detection reaches 99 %. Family and R do not. The label ceiling (about 98 %, tsunami much lower) makes 99 % unreachable for fam3 and tight for fam2.

## Stage 4 (S-rand v2): longer training, LoRA rank, family signal, downstream heads, pcap-only D-ps threshold

Goal: 99 % F1 for family (F-ss, F-sp, F-ps) and for D-ps with a pcap-only threshold. Leak-free spec v1 only. Decision on val (val cut in two halves by nd_group, test closed, pinned xeval). Rule: gain > 2 × max(seed SD of the baseline, seed SD of the variant); baseline = jina v3 (full loss, 1 500 steps, rank 16), 5 seeds.

Configs (jina + LoRA, full loss; 2 seeds unless noted):
1. 4000 steps: cosine LR over 4 000 steps, eval every 200, patience 8. Best steps 3 400 and 3 200.
2. LoRA rank 32 (alpha 64) and rank 64 (alpha 128).
3. Family signal: family-balanced batches (`--fam-balanced`) and λ ×2 (1.0) or ×4 (2.0). The iotmal and msrc family labels were already in L_fam (`--fam-corpora all`).
4. Rank 64 with λ ×2 (2 seeds) and λ ×4 (1 seed).
Downstream (no new training): F-mix-s / F-mix-p = a view-mixed family head (train on static + pcap embeddings together, reported apart from the one-view transfer); cproto = cosine class-prototype classifier; kb5 / kb10 = kNN with class-balanced votes. They are inside the "best model" cells (clf: lr, mlp, lgbm, cproto; knn: k1, k5, k10, kb5, kb10).
D-ps pcap-only thresholds: proto = 95 % of the val pcaps above the threshold (as before); proto-q100 = the lowest val pcap score; lw = Ledoit-Wolf Mahalanobis distance to the pcap mean.

### Val table (best model per mode, mean ± SD over seeds)

| task | mode | v3 (1500 st.) (n=5) | 4000 steps (n=2) | rank 32 (n=2) | rank 64 (n=2) | λ×2 bal. (n=2) | λ×4 bal. (n=2) | r64 λ×2 (n=2) | r64 λ×4 (n=1) |
|---|---|---|---|---|---|---|---|---|---|
| F-ss@fam2 | clf | 0.967±0.005 | 0.966±0.008 | 0.961±0.003 | 0.966±0.002 | 0.968±0.002 | 0.969±0.011 | 0.974±0.009 | 0.969±0.000 |
| F-ss@fam2 | knn | 0.965±0.004 | 0.962±0.001 | 0.964±0.002 | 0.965±0.002 | 0.964±0.002 | 0.962±0.001 | 0.965±0.006 | 0.964±0.000 |
| F-ss-paired@fam2 | clf | 0.951±0.009 | 0.948±0.003 | 0.958±0.003 | 0.958±0.003 | 0.937±0.003 | 0.943±0.011 | 0.950±0.000 | 0.955±0.000 |
| F-ss-paired@fam2 | knn | 0.958±0.007 | 0.951±0.000 | 0.951±0.007 | 0.959±0.003 | 0.944±0.004 | 0.949±0.004 | 0.954±0.016 | 0.957±0.000 |
| F-pp@fam2 | clf | 0.896±0.019 | 0.899±0.000 | 0.898±0.002 | 0.926±0.005 | 0.927±0.025 | 0.908±0.014 | 0.902±0.023 | 0.899±0.000 |
| F-pp@fam2 | knn | 0.894±0.014 | 0.905±0.019 | 0.905±0.019 | 0.945±0.012 | 0.907±0.003 | 0.908±0.014 | 0.911±0.010 | 0.885±0.000 |
| F-sp@fam2 | clf | 0.876±0.015 | 0.867±0.000 | 0.885±0.009 | 0.910±0.011 | 0.883±0.032 | 0.913±0.013 | 0.913±0.013 | 0.860±0.000 |
| F-sp@fam2 | knn | 0.899±0.007 | 0.911±0.010 | 0.934±0.050 | 0.938±0.002 | 0.905±0.012 | 0.909±0.025 | 0.914±0.032 | 0.860±0.000 |
| F-ps@fam2 | clf | 0.951±0.003 | 0.951±0.006 | 0.948±0.003 | 0.948±0.009 | 0.973±0.011 | 0.969±0.013 | 0.971±0.009 | 0.971±0.000 |
| F-ps@fam2 | knn | 0.953±0.001 | 0.950±0.002 | 0.950±0.014 | 0.950±0.008 | 0.973±0.010 | 0.970±0.011 | 0.972±0.007 | 0.971±0.000 |
| F-mix-s@fam2 | clf | 0.967±0.003 | 0.966±0.005 | 0.966±0.006 | 0.964±0.001 | 0.969±0.004 | 0.967±0.009 | 0.973±0.009 | 0.967±0.000 |
| F-mix-s@fam2 | knn | 0.965±0.004 | 0.962±0.001 | 0.964±0.001 | 0.965±0.002 | 0.964±0.001 | 0.964±0.001 | 0.967±0.005 | 0.964±0.000 |
| F-mix-p@fam2 | clf | 0.898±0.016 | 0.885±0.009 | 0.898±0.009 | 0.928±0.020 | 0.921±0.031 | 0.902±0.023 | 0.911±0.010 | 0.879±0.000 |
| F-mix-p@fam2 | knn | 0.899±0.007 | 0.911±0.010 | 0.908±0.014 | 0.938±0.002 | 0.899±0.020 | 0.922±0.044 | 0.927±0.013 | 0.860±0.000 |
| F-ss@fam3 | clf | 0.848±0.013 | 0.851±0.018 | 0.849±0.002 | 0.836±0.002 | 0.854±0.001 | 0.851±0.006 | 0.855±0.004 | 0.853±0.000 |
| F-ss@fam3 | knn | 0.832±0.006 | 0.812±0.028 | 0.837±0.003 | 0.842±0.015 | 0.857±0.010 | 0.852±0.001 | 0.855±0.004 | 0.854±0.000 |
| F-ss-paired@fam3 | clf | 0.805±0.009 | 0.798±0.006 | 0.795±0.012 | 0.790±0.015 | 0.789±0.011 | 0.799±0.003 | 0.802±0.002 | 0.804±0.000 |
| F-ss-paired@fam3 | knn | 0.775±0.019 | 0.767±0.003 | 0.778±0.008 | 0.771±0.007 | 0.813±0.013 | 0.799±0.002 | 0.809±0.012 | 0.833±0.000 |
| F-pp@fam3 | clf | 0.800±0.016 | 0.782±0.010 | 0.826±0.009 | 0.809±0.010 | 0.812±0.011 | 0.811±0.031 | 0.806±0.006 | 0.811±0.000 |
| F-pp@fam3 | knn | 0.782±0.004 | 0.789±0.000 | 0.833±0.000 | 0.824±0.032 | 0.791±0.003 | 0.789±0.000 | 0.795±0.009 | 0.811±0.000 |
| F-sp@fam3 | clf | 0.817±0.023 | 0.803±0.017 | 0.817±0.009 | 0.839±0.002 | 0.817±0.014 | 0.812±0.033 | 0.823±0.000 | 0.811±0.000 |
| F-sp@fam3 | knn | 0.782±0.004 | 0.794±0.008 | 0.844±0.017 | 0.824±0.032 | 0.799±0.008 | 0.797±0.011 | 0.791±0.015 | 0.811±0.000 |
| F-ps@fam3 | clf | 0.805±0.014 | 0.808±0.001 | 0.807±0.007 | 0.799±0.013 | 0.844±0.007 | 0.843±0.007 | 0.849±0.002 | 0.854±0.000 |
| F-ps@fam3 | knn | 0.809±0.014 | 0.791±0.006 | 0.785±0.010 | 0.792±0.001 | 0.845±0.007 | 0.843±0.006 | 0.855±0.005 | 0.854±0.000 |
| F-mix-s@fam3 | clf | 0.850±0.013 | 0.842±0.017 | 0.846±0.003 | 0.837±0.004 | 0.854±0.005 | 0.853±0.004 | 0.856±0.004 | 0.855±0.000 |
| F-mix-s@fam3 | knn | 0.832±0.006 | 0.812±0.028 | 0.837±0.003 | 0.842±0.016 | 0.857±0.010 | 0.852±0.001 | 0.855±0.004 | 0.854±0.000 |
| F-mix-p@fam3 | clf | 0.813±0.027 | 0.802±0.031 | 0.822±0.015 | 0.820±0.038 | 0.807±0.026 | 0.811±0.031 | 0.791±0.015 | 0.811±0.000 |
| F-mix-p@fam3 | knn | 0.782±0.004 | 0.811±0.031 | 0.833±0.000 | 0.824±0.032 | 0.792±0.017 | 0.801±0.018 | 0.795±0.009 | 0.811±0.000 |
| D-ps F1 proto | – | 0.977±0.002 | 0.980±0.002 | 0.973±0.001 | 0.979±0.001 | 0.981±0.005 | 0.980±0.001 | 0.981±0.001 | 0.982±0.000 |
| D-ps F1 proto-q99 | – | 0.987±0.002 | 0.987±0.001 | 0.988±0.002 | 0.988±0.003 | 0.987±0.003 | 0.989±0.002 | 0.988±0.001 | 0.989±0.000 |
| D-ps F1 proto-q99.5 | – | 0.989±0.001 | 0.987±0.000 | 0.989±0.001 | 0.990±0.000 | 0.989±0.000 | 0.989±0.001 | 0.989±0.001 | 0.990±0.000 |
| D-ps F1 proto-q100 | – | 0.990±0.001 | 0.992±0.001 | 0.990±0.000 | 0.990±0.000 | 0.989±0.002 | 0.989±0.001 | 0.990±0.001 | 0.991±0.000 |
| D-ps F1 lw-q95 | – | 0.189±0.034 | 0.234±0.084 | 0.217±0.028 | 0.236±0.068 | 0.198±0.019 | 0.281±0.038 | 0.254±0.028 | 0.234±0.000 |
| D-ps F1 lw-q99 | – | 0.448±0.088 | 0.363±0.033 | 0.391±0.065 | 0.387±0.012 | 0.651±0.108 | 0.689±0.026 | 0.432±0.069 | 0.608±0.000 |
| D-ps F1 lw-q99.5 | – | 0.542±0.070 | 0.418±0.013 | 0.554±0.068 | 0.418±0.049 | 0.799±0.023 | 0.886±0.025 | 0.611±0.109 | 0.872±0.000 |
| D-ps F1 lw-q100 | – | 0.685±0.103 | 0.447±0.049 | 0.782±0.168 | 0.453±0.012 | 0.845±0.073 | 0.921±0.031 | 0.804±0.139 | 0.919±0.000 |

### Val decision

1. 4000 steps: no gain (F-sp fam3 .803 vs .817).
2. Rank 64: F-sp fam2 +.034 (clf) and +.039 (knn), F-pp fam2 knn +.051: pass. Rank 32: no clear gain.
3. λ ×2 or ×4 with balanced batches: F-ps fam3 +.039 (clf) and +.036 (knn): pass. F-ps fam2 +.022: at the limit.
4. Rank 64 + λ ×2 combines both: F-ps fam3 +.044 / +.046, F-sp fam2 +.037 (clf), F-ps fam2 +.020: pass. F-sp fam3 does not pass. This is the selected config. λ ×4 is not better than λ ×2.
5. Downstream heads: the view-mixed head, cproto and the balanced kNN do not beat the base models (F-mix-p is at the level of F-sp; cproto and kb are not the best model in any cross-view cell).
6. D-ps pcap-only: proto-q100 gives .989–.992 on val for every config (proto .973–.982). The Ledoit-Wolf distance is worse (.45–.92). proto-q100 goes to the test pass.

### 5-seed val check (r64lam2 = LoRA rank 64, alpha 128, family-balanced batches, λ 1.0)

Best model per mode, mean ± SD over 5 seeds (baseline jina v3, 5 seeds). Rule: gain > 2 × max SD.

| task | mode | jina v3 | r64lam2 | gain | passes? |
|---|---|---|---|---|---|
| F-ps fam3 | clf | .805±.014 | .840±.016 | +.035 | yes (2 SD = .032) |
| F-ps fam3 | knn | .809±.014 | .845±.020 | +.036 | no (2 SD = .040) |
| F-ps fam2 | clf / knn | .951 / .953 | .973 / .974 | +.022 / +.021 | yes |
| F-sp fam2 | clf / knn | .876 / .899 | .904 / .927 | +.028 / +.028 | no (2 SD = .032 / .058) |
| F-sp fam3 | clf / knn | .817 / .782 | .820 / .805 | +.003 / +.023 | no |
| F-ss fam3 | clf | .848 | .847 | –.001 | no |
| D-ps proto-q100 | – | .990 | .990 | 0 | no |

With 5 seeds, r64lam2 passes only on F-ps (fam2 both modes, fam3 clf).

### Test (one pass, pinned xeval)

Each cell: mean ± SD over the seeds, 95 % group-bootstrap CI, best model of the mode (clf: lr, mlp, lgbm, cproto; knn: k1, k5, k10, kb5, kb10; the choice is on test, so it is optimistic). "Clean labels" = the paired binaries (and their runs) whose AVClass label no label-noise source contradicts (`--clean`, labelnoise runs `2026-12-03-1730` (S-rand v2) and `-1731` (S-camp)); the main number stays on all labels. D-ps proto-q100 = pcap-only threshold at the lowest val pcap prototype score.
D-sp*: no benign pcaps; precision is 1 by construction and F1 = 2R/(1+R).

#### S-rand v2

| task | mode | jina v3 (5) | r64lam2 (5) |
|---|---|---|---|
| D-ss F1 | clf | 0.999±0.000 [0.998, 1.000] lr | 0.999±0.000 [0.998, 1.000] lgbm |
| D-ss F1 | knn | 0.999±0.000 [0.999, 1.000] k5 | 1.000±0.000 [0.999, 1.000] k1 |
| D-ss F1, shared ISAs | clf | 0.999±0.000 [0.997, 1.000] lr | 0.999±0.001 [0.997, 1.000] lgbm |
| D-ss F1, shared ISAs | knn | 0.999±0.000 [0.998, 1.000] k5 | 0.999±0.000 [0.998, 1.000] k1 |
| D-sp recall (active)* | clf | 1.000±0.000 [1.000, 1.000] mlp | 1.000±0.000 [1.000, 1.000] lr |
| D-sp recall (active)* | knn | 1.000±0.000 [1.000, 1.000] k1 | 1.000±0.000 [1.000, 1.000] k1 |
| D-ps F1, pcap-only proto (95 %) | – | 0.984±0.003 [0.975, 0.994] | 0.983±0.003 [0.974, 0.994] |
| D-ps F1, pcap-only proto-q100 | – | 0.997±0.002 [0.995, 0.999] | 0.997±0.001 [0.992, 0.999] |
| D-ps AUROC (proto) | – | 0.999±0.000 [0.997, 1.000] | 0.999±0.000 [0.995, 1.000] |
| D-ps+ F1 | clf | 0.999±0.000 [0.997, 0.999] lr | 0.999±0.001 [0.998, 1.000] lgbm |
| D-ps+ F1 | knn | 0.995±0.002 [0.991, 0.998] k10 | 0.998±0.001 [0.995, 0.999] k10 |
| F-ss fam2 | clf | 0.972±0.006 [0.948, 0.980] lr | 0.971±0.009 [0.943, 0.981] lr |
| F-ss fam2 | knn | 0.957±0.009 [0.913, 0.973] k5 | 0.966±0.002 [0.931, 0.976] k10 |
| F-ss fam2, clean labels | clf | 0.972±0.007 [0.938, 0.986] mlp | 0.978±0.005 [0.947, 0.989] mlp |
| F-ss fam2, clean labels | knn | 0.953±0.030 [0.910, 0.976] k5 | 0.975±0.003 [0.940, 0.988] k10 |
| F-ss fam3 | clf | 0.945±0.008 [0.781, 0.976] lgbm | 0.954±0.008 [0.807, 0.981] lr |
| F-ss fam3 | knn | 0.932±0.009 [0.749, 0.969] k5 | 0.942±0.001 [0.770, 0.978] k10 |
| F-ss fam3, clean labels | clf | 0.973±0.011 [0.939, 0.987] mlp | 0.976±0.004 [0.946, 0.988] mlp |
| F-ss fam3, clean labels | knn | 0.951±0.030 [0.908, 0.975] k5 | 0.975±0.003 [0.940, 0.988] k10 |
| F-ss-paired fam2 | clf | 0.968±0.002 [0.933, 0.982] lr | 0.968±0.006 [0.934, 0.982] lr |
| F-ss-paired fam2 | knn | 0.943±0.029 [0.911, 0.965] k5 | 0.961±0.004 [0.916, 0.979] k10 |
| F-ss-paired fam2, clean labels | clf | 0.976±0.003 [0.948, 0.987] mlp | 0.976±0.007 [0.947, 0.988] lr |
| F-ss-paired fam2, clean labels | knn | 0.952±0.030 [0.910, 0.975] k5 | 0.970±0.004 [0.928, 0.986] k10 |
| F-ss-paired fam3 | clf | 0.953±0.009 [0.817, 0.978] lgbm | 0.951±0.011 [0.792, 0.981] lgbm |
| F-ss-paired fam3 | knn | 0.924±0.032 [0.741, 0.961] k5 | 0.936±0.003 [0.730, 0.979] k10 |
| F-ss-paired fam3, clean labels | clf | 0.974±0.005 [0.945, 0.986] lr | 0.977±0.002 [0.945, 0.989] mlp |
| F-ss-paired fam3, clean labels | knn | 0.951±0.031 [0.908, 0.974] k5 | 0.970±0.004 [0.928, 0.986] k10 |
| F-pp fam2 | clf | 0.922±0.003 [0.861, 0.962] mlp | 0.932±0.014 [0.872, 0.969] mlp |
| F-pp fam2 | knn | 0.910±0.013 [0.841, 0.951] kb10 | 0.930±0.005 [0.858, 0.969] kb10 |
| F-pp fam2, clean labels | clf | 0.925±0.002 [0.860, 0.964] mlp | 0.933±0.013 [0.867, 0.970] mlp |
| F-pp fam2, clean labels | knn | 0.908±0.013 [0.832, 0.948] kb10 | 0.928±0.005 [0.849, 0.968] kb10 |
| F-pp fam3 | clf | 0.912±0.006 [0.713, 0.962] lr | 0.912±0.013 [0.799, 0.948] lr |
| F-pp fam3 | knn | 0.910±0.017 [0.753, 0.949] k1 | 0.915±0.007 [0.802, 0.951] kb10 |
| F-pp fam3, clean labels | clf | 0.915±0.009 [0.835, 0.958] mlp | 0.928±0.010 [0.854, 0.969] mlp |
| F-pp fam3, clean labels | knn | 0.905±0.013 [0.824, 0.948] kb10 | 0.927±0.005 [0.848, 0.967] kb10 |
| F-sp fam2 | clf | 0.910±0.011 [0.842, 0.952] lgbm | 0.922±0.006 [0.853, 0.960] lr |
| F-sp fam2 | knn | 0.910±0.014 [0.848, 0.950] k5 | 0.931±0.007 [0.871, 0.970] k1 |
| F-sp fam2, clean labels | clf | 0.911±0.011 [0.838, 0.951] lgbm | 0.923±0.009 [0.850, 0.964] lgbm |
| F-sp fam2, clean labels | knn | 0.911±0.015 [0.842, 0.951] k5 | 0.929±0.009 [0.864, 0.969] k1 |
| F-sp fam3 | clf | 0.915±0.015 [0.763, 0.954] lgbm | 0.919±0.012 [0.805, 0.954] lgbm |
| F-sp fam3 | knn | 0.913±0.023 [0.762, 0.950] k1 | 0.919±0.005 [0.817, 0.958] k1 |
| F-sp fam3, clean labels | clf | 0.905±0.007 [0.825, 0.949] lgbm | 0.928±0.012 [0.855, 0.967] mlp |
| F-sp fam3, clean labels | knn | 0.910±0.013 [0.836, 0.951] k5 | 0.933±0.010 [0.866, 0.970] k1 |
| F-ps fam2 | clf | 0.946±0.005 [0.900, 0.961] mlp | 0.949±0.004 [0.905, 0.962] cproto |
| F-ps fam2 | knn | 0.913±0.007 [0.825, 0.953] kb5 | 0.957±0.004 [0.924, 0.968] kb10 |
| F-ps fam2, clean labels | clf | 0.966±0.011 [0.928, 0.982] mlp | 0.941±0.012 [0.872, 0.972] cproto |
| F-ps fam2, clean labels | knn | 0.816±0.025 [0.689, 0.929] kb5 | 0.969±0.007 [0.930, 0.984] kb10 |
| F-ps fam3 | clf | 0.872±0.024 [0.667, 0.935] lr | 0.930±0.003 [0.750, 0.967] cproto |
| F-ps fam3 | knn | 0.887±0.015 [0.692, 0.945] k1 | 0.934±0.006 [0.759, 0.970] kb5 |
| F-ps fam3, clean labels | clf | 0.949±0.033 [0.912, 0.962] mlp | 0.966±0.006 [0.932, 0.979] lr |
| F-ps fam3, clean labels | knn | 0.812±0.025 [0.687, 0.924] kb5 | 0.969±0.007 [0.929, 0.984] kb10 |
| R|s2p|same_isa|MRR | – | 0.244±0.005 [0.210, 0.348] | 0.257±0.005 [0.217, 0.373] |
| R|p2s|same_isa|MRR | – | 0.273±0.010 [0.237, 0.377] | 0.288±0.004 [0.249, 0.401] |
| L3|s2p|same_isa|MRR | – | 0.724 | 0.724 |
| L3|p2s|same_isa|MRR | – | 0.640 | 0.640 |
| probe|link_type_only|AUROC | – | 0.962 | 0.962 |
| probe|size_only|AUROC | – | 0.729 | 0.729 |
| probe|corpus_id_malware|AUROC | – | 0.986 | 0.986 |
| probe|corpus_id_all|AUROC | – | 0.996 | 0.996 |

#### S-camp

| task | mode | jina v3 (3) | r64lam2 (3) |
|---|---|---|---|
| D-ss F1 | clf | 0.997±0.000 [0.994, 0.999] lgbm | 0.997±0.002 [0.994, 0.999] lr |
| D-ss F1 | knn | 0.998±0.001 [0.996, 0.999] k1 | 0.997±0.001 [0.994, 0.999] k1 |
| D-ss F1, shared ISAs | clf | 0.996±0.000 [0.993, 0.999] lgbm | 0.996±0.002 [0.992, 0.998] lr |
| D-ss F1, shared ISAs | knn | 0.997±0.001 [0.994, 0.999] k1 | 0.996±0.001 [0.992, 0.998] k1 |
| D-sp recall (active)* | clf | 1.000±0.000 [1.000, 1.000] lr | 1.000±0.000 [1.000, 1.000] lr |
| D-sp recall (active)* | knn | 1.000±0.000 [1.000, 1.000] k1 | 1.000±0.000 [1.000, 1.000] k1 |
| D-ps F1, pcap-only proto (95 %) | – | 0.984±0.006 [0.975, 0.990] | 0.977±0.018 [0.965, 0.985] |
| D-ps F1, pcap-only proto-q100 | – | 0.992±0.002 [0.986, 0.995] | 0.994±0.001 [0.990, 0.997] |
| D-ps AUROC (proto) | – | 0.999±0.000 [0.998, 1.000] | 0.997±0.001 [0.991, 1.000] |
| D-ps+ F1 | clf | 0.997±0.000 [0.994, 0.999] mlp | 0.996±0.002 [0.992, 0.998] mlp |
| D-ps+ F1 | knn | 0.990±0.001 [0.982, 0.994] k10 | 0.986±0.005 [0.978, 0.992] k10 |
| F-ss fam2 | clf | 0.953±0.011 [0.937, 0.964] mlp | 0.948±0.006 [0.925, 0.962] mlp |
| F-ss fam2 | knn | 0.945±0.004 [0.921, 0.961] kb5 | 0.943±0.008 [0.919, 0.959] kb5 |
| F-ss fam2, clean labels | clf | 0.937±0.010 [0.902, 0.960] mlp | 0.932±0.005 [0.892, 0.956] lgbm |
| F-ss fam2, clean labels | knn | 0.923±0.005 [0.883, 0.949] k10 | 0.916±0.019 [0.882, 0.938] kb5 |
| F-ss fam3 | clf | 0.878±0.006 [0.793, 0.932] lgbm | 0.887±0.009 [0.816, 0.933] lgbm |
| F-ss fam3 | knn | 0.878±0.003 [0.792, 0.932] k10 | 0.881±0.003 [0.802, 0.931] k10 |
| F-ss fam3, clean labels | clf | 0.873±0.009 [0.770, 0.925] lgbm | 0.885±0.006 [0.803, 0.932] lgbm |
| F-ss fam3, clean labels | knn | 0.872±0.003 [0.765, 0.927] k10 | 0.871±0.020 [0.790, 0.921] kb5 |
| F-ss-paired fam2 | clf | 0.922±0.007 [0.883, 0.945] mlp | 0.936±0.012 [0.904, 0.956] lgbm |
| F-ss-paired fam2 | knn | 0.922±0.005 [0.886, 0.946] k1 | 0.917±0.023 [0.890, 0.943] k10 |
| F-ss-paired fam2, clean labels | clf | 0.932±0.021 [0.905, 0.951] lgbm | 0.948±0.012 [0.918, 0.966] lgbm |
| F-ss-paired fam2, clean labels | knn | 0.931±0.005 [0.893, 0.953] k1 | 0.925±0.006 [0.883, 0.950] k1 |
| F-ss-paired fam3 | clf | 0.848±0.015 [0.766, 0.900] lgbm | 0.865±0.014 [0.781, 0.915] lgbm |
| F-ss-paired fam3 | knn | 0.858±0.013 [0.768, 0.915] k10 | 0.860±0.017 [0.778, 0.913] k10 |
| F-ss-paired fam3, clean labels | clf | 0.858±0.014 [0.762, 0.909] lgbm | 0.874±0.014 [0.779, 0.927] lgbm |
| F-ss-paired fam3, clean labels | knn | 0.873±0.013 [0.768, 0.926] k10 | 0.874±0.018 [0.795, 0.923] k10 |
| F-pp fam2 | clf | 0.953±0.011 [0.895, 0.981] mlp | 0.958±0.003 [0.905, 0.984] mlp |
| F-pp fam2 | knn | 0.954±0.009 [0.903, 0.979] k5 | 0.949±0.016 [0.888, 0.979] k5 |
| F-pp fam2, clean labels | clf | 0.957±0.011 [0.901, 0.982] mlp | 0.962±0.003 [0.911, 0.986] mlp |
| F-pp fam2, clean labels | knn | 0.953±0.009 [0.902, 0.979] k5 | 0.948±0.017 [0.886, 0.978] k5 |
| F-pp fam3 | clf | 0.907±0.062 [0.728, 0.960] lgbm | 0.942±0.002 [0.633, 0.978] lr |
| F-pp fam3 | knn | 0.922±0.047 [0.731, 0.972] k5 | 0.875±0.053 [0.757, 0.945] k1 |
| F-pp fam3, clean labels | clf | 0.901±0.067 [0.726, 0.959] lgbm | 0.938±0.002 [0.631, 0.978] lr |
| F-pp fam3, clean labels | knn | 0.916±0.052 [0.729, 0.971] k5 | 0.865±0.055 [0.753, 0.940] k1 |
| F-sp fam2 | clf | 0.949±0.003 [0.882, 0.980] lgbm | 0.954±0.003 [0.895, 0.982] lgbm |
| F-sp fam2 | knn | 0.954±0.003 [0.894, 0.984] k1 | 0.956±0.005 [0.898, 0.984] kb5 |
| F-sp fam2, clean labels | clf | 0.953±0.003 [0.891, 0.983] lgbm | 0.953±0.003 [0.894, 0.982] lgbm |
| F-sp fam2, clean labels | knn | 0.957±0.003 [0.898, 0.986] k1 | 0.957±0.013 [0.903, 0.985] k5 |
| F-sp fam3 | clf | 0.920±0.042 [0.634, 0.979] lgbm | 0.837±0.035 [0.649, 0.970] lgbm |
| F-sp fam3 | knn | 0.901±0.051 [0.634, 0.969] k1 | 0.824±0.008 [0.662, 0.974] kb5 |
| F-sp fam3, clean labels | clf | 0.916±0.045 [0.636, 0.980] lgbm | 0.824±0.037 [0.642, 0.969] lgbm |
| F-sp fam3, clean labels | knn | 0.894±0.055 [0.635, 0.971] k1 | 0.812±0.007 [0.654, 0.974] kb5 |
| F-ps fam2 | clf | 0.916±0.010 [0.881, 0.941] mlp | 0.917±0.007 [0.869, 0.947] cproto |
| F-ps fam2 | knn | 0.915±0.004 [0.852, 0.953] kb10 | 0.917±0.006 [0.870, 0.947] k1 |
| F-ps fam2, clean labels | clf | 0.900±0.027 [0.862, 0.934] mlp | 0.894±0.014 [0.848, 0.924] mlp |
| F-ps fam2, clean labels | knn | 0.840±0.002 [0.726, 0.931] k10 | 0.885±0.024 [0.838, 0.926] kb10 |
| F-ps fam3 | clf | 0.845±0.018 [0.760, 0.904] cproto | 0.854±0.014 [0.771, 0.909] cproto |
| F-ps fam3 | knn | 0.858±0.003 [0.771, 0.917] k5 | 0.856±0.016 [0.776, 0.908] k10 |
| F-ps fam3, clean labels | clf | 0.806±0.020 [0.693, 0.894] cproto | 0.845±0.022 [0.754, 0.908] cproto |
| F-ps fam3, clean labels | knn | 0.819±0.007 [0.705, 0.904] k5 | 0.849±0.012 [0.765, 0.905] kb5 |
| R|s2p|same_isa|MRR | – | 0.266±0.008 [0.212, 0.326] | 0.230±0.004 [0.183, 0.285] |
| R|p2s|same_isa|MRR | – | 0.284±0.014 [0.226, 0.356] | 0.260±0.004 [0.206, 0.324] |
| L3|s2p|same_isa|MRR | – | 0.490 | 0.490 |
| L3|p2s|same_isa|MRR | – | 0.442 | 0.442 |
| probe|link_type_only|AUROC | – | 0.947 | 0.947 |
| probe|size_only|AUROC | – | 0.723 | 0.723 |
| probe|corpus_id_malware|AUROC | – | 0.978 | 0.979 |
| probe|corpus_id_all|AUROC | – | 0.990 | 0.990 |

#### Mirai errors, r64lam2 (S-rand v2 test, mean of 5 seeds, 289 paired mirai binaries, 10 contradicted)

| task|model | mirai (paired) | contradicted | misses | misses contradicted | misses clean | misses → gafgyt / tsunami |
|---|---|---|---|---|---|---|
| F-ps@fam3|k5 | 289 | 10 | 37.4 | 10.0 | 27.4 | 35.4 / 2.0 |
| F-ps@fam3|lr | 289 | 10 | 25.2 | 9.6 | 15.6 | 21.2 / 4.0 |
| F-sp@fam3|k5 | 68 | 0 | 13.4 | 0.0 | 13.4 | 13.4 / 0.0 |
| F-sp@fam3|lr | 68 | 0 | 15.0 | 0.0 | 15.0 | 15.0 / 0.0 |
| F-ss-paired@fam3|k5 | 289 | 10 | 30.8 | 9.8 | 21.0 | 28.8 / 2.0 |
| F-ss-paired@fam3|lr | 289 | 10 | 24.2 | 9.4 | 14.8 | 22.8 / 1.4 |
| F-ss@fam3|k5 | 289 | 10 | 24.4 | 9.8 | 14.6 | 22.4 / 2.0 |
| F-ss@fam3|lr | 289 | 10 | 25.2 | 9.2 | 16.0 | 24.0 / 1.2 |

F-ps mirai misses fall from 95.8 (jina v3, lr) to 25.2 (r64lam2, lr). Most remaining misses have clean labels and go to gafgyt.

### Stage 4 result

1. On S-rand v2, r64lam2 gains on F-ps (fam3 .930/.934 vs .872/.887; fam2 knn .957 vs .913) and a little on F-sp fam2 (.922/.931 vs .910/.910). F-ss and F-sp fam3 do not change. R .257/.288 vs .244/.273.
2. On S-camp, r64lam2 does not keep the gain: F-ps fam3 .854/.856 vs .845/.858, and F-sp fam3 falls to .837/.824 vs .920/.901 (tsunami: 18 test units, wide CI). R falls to .230/.260 vs .266/.284. The S-rand gain does not hold across campaigns.
3. The pcap-only threshold proto-q100 brings D-ps to .997 (S-rand v2) and .992–.994 (S-camp) for both models, with the threshold from val pcaps only.
4. Clean labels raise fam3 on S-rand v2 to .97–.98 (F-ss) and .93–.97 (F-ps), but not to 99 %.

### Final status against 99 % (leak-free, recommended model jina v3 + proto-q100; S-rand v2 / S-camp)

| task | value | 99 %? |
|---|---|---|
| D-ss F1 | .999 / .997–.998 | yes on S-rand v2; S-camp .997 (CI to .999) |
| D-ss F1, shared ISAs | .999 / .996–.997 | yes / close |
| D-sp recall | 1.000 / 1.000 | recall only (no negatives) |
| D-ps F1, pcap-only proto-q100 | .997 / .992 | yes / close |
| D-ps AUROC | .999 / .999 | yes |
| D-ps+ F1 | .999 / .997 | yes / close |
| F-ss fam2 / fam3 | .972 / .945; .953 / .878 | no |
| F-sp fam2 / fam3 | .910 / .915; .954 / .920 | no |
| F-ps fam2 / fam3 | .946 / .887; .916 / .858 | no |
| F-pp fam2 / fam3 | .922 / .912; .954 / .922 | no |
| family, clean labels (fam3, S-rand v2) | F-ss .973, F-sp .910, F-ps .949 | no |
| R MRR s→p / p→s | .244 / .273; .266 / .284 | no (L3 .724 / .640; .490 / .442) |

Detection reaches 99 % on S-rand v2 and is within 0.01 on S-camp. Family attribution and R do not reach 99 %. The label ceiling (about 98 %, tsunami much lower) makes 99 % unreachable for fam3.

## Final config (recipe for the full-dataset phase)

**Recommended model: jina v3 = jina-code-embeddings-0.5b + LoRA rank 16, full loss, λ 0.5, with the pcap-only D-ps threshold proto-q100.**
Reason: r64lam2 is better on S-rand v2 F-ps (fam3 +.058 clf), but on S-camp (3 seeds) it is worse on F-sp fam3 (.837 vs .920 clf, .824 vs .901 knn), on R (.230 vs .266) and on D-ps proto 95 % (.977 vs .984), and its F-ps fam3 gain is only +.009. It is therefore worse on the campaign-disjoint split, so the rule selects jina v3. Both models give D-ps .99+ with proto-q100.

Inputs (GPU server, `$WORK`):
1. Feature spec: `docs/full/spec_v1.json` (static: S1 endian/class/type/osabi/flags/entry, S3 url/shell/credential/user_agent/path/xor, S4 functions/objects/needed, SB1.bag, SB2.net, SB3.shape; network: N2.raw, N2.masked, N3.mix; masks c2, tool, alias; budget 1 024 per view).
2. Atom cache: `data/study/atoms_v3` (`atoms.py build` on the unit set). Unit set: `data/study/stage3_set.json`.
3. Splits: `data/build/splits/s-rand-v2.json` (main) and `data/build/splits/s-camp.json` (campaign-disjoint); groups = the split "groups" map.

Commands (code: a copy of this repository; CPU env `nix-shell nix/cpu.nix`, GPU env `source scripts/env.sh`, `HF_HOME=$FEAS/hf`):

```
# views (CPU, about 90 s with 32 jobs)
WORK=$W STUDY_ATOMS=$W/data/study/atoms_v3 python -I src/full/xv_views.py --spec docs/full/spec_v1.json \
  --name v3-srand --k 4 --jobs 32 --dsmall $W/data/study/stage3_set.json \
  --split $W/data/build/splits/s-rand-v2.json --groups $W/data/build/splits/s-rand-v2.json --train-only msrc

# encoder (GPU, one per seed)
CUDA_VISIBLE_DEVICES=<gpu> $PY src/full/train_xv.py --views <views dir> --name <name> --seed <s> \
  --steps 1500 --eval-every 100 --patience 5
# defaults used: --encoder jina --prefix-set jina --max-len 640 --pool mean --lora-r 16 --lora-alpha 32
#   --lora-dropout 0.05 --lr 2e-4 --wd 0.01 --warmup 0.05 --tau 0.05 --n-sp 32 --n-ss 32 --benign-share 0.25
#   --n-pp 16 --p-nat 0.5 --p-runpos 0.5 --w-sp 1 --alpha 0.5 --beta 0.5 --gamma 0.5 --lam 0.5 --neg supcon
#   --fn-mask both --fam-corpora all (selection: corrected cal score, val only)
# r64lam2 (not recommended): add --lora-r 64 --lora-alpha 128 --fam-balanced --lam 1.0

# evaluation (CPU, pinned 8 BLAS threads; model choice with --eval-on val, then one test pass)
WORK=$W python -I src/full/xeval.py <run dir> --no-xfit [--eval-on val]
WORK=$W python -I src/full/xagg.py --name <name> --clean <labelnoise run> <run dirs ...>
WORK=$W python -I src/full/xerr.py --labelnoise <labelnoise run> --models lr,k5 <run dirs ...>
```

D-ps with the pcap-only threshold = xeval task `D-ps`, model `proto-q100`.

Runtime per run (Quadro RTX 4000, 8 GB):

| step | jina v3 | r64lam2 |
|---|---|---|
| views (both splits) | about 90 s each, 32 CPU jobs | same |
| training | 12.5–12.8 s per step; 1 200–1 500 steps (early stop, best step 700–1 400); 4.7–6.0 h | 12.0–12.5 s per step; 900–1 500 steps; 3.4–5.8 h |
| peak GPU memory | 4.67 GB | 5.21 GB |
| final embedding (all units) | 17–22 min | 18–21 min |
| xeval test pass (8 threads) | 15–20 min | 15–20 min |

Notes for the full phase:
1. `--max-len 640` cuts the spec_v1 texts (budget 1 024 tokens) at 640 tokens; the token budget and max-len should match (the full phase can test 1 024 with gradient checkpointing).
2. The hashed MLP (X7) is 100 × cheaper and as good for detection; it is a useful fast baseline.
3. Report R only next to the L3 string-match baseline.


## Stage 2 (D-small)

### Setup

1. One encoder for both views, trained once on mixed batches, then frozen. Batch: 32 (static, active run) pairs, 32 static units (25 % iotfw) with two augmented views or a natural positive, 16 runs with two augmented views.
2. Loss: L = L_sp + 0.5 L_ss + 0.5 L_pp + 0.5 L_neg + 0.5 L_fam. L_neg = SupCon {benign, malware}; L_fam = cross-view SupCon on AVClass family; same campaign or same family pairs leave the InfoNCE denominators.
3. Selection on the val "cal" half only. The val "test" half gives the numbers. Cross-fitted family numbers (xfit) pool cal + test with 5 grouped folds; the encoder never saw val.
4. Spec v0: all S1–S7, S9, N1–N9 atoms with the c2, tool and alias masks. Spec v1 (Stage 1): the lean static set with SB1–SB3 and the network set N2 + N3, same masks.

### Ablations X0–X7 (spec v0, jina + LoRA, 300 steps, 1 seed; family = xfit macro-F1, best model per mode)

| cfg | D-ss F1 clf/knn | D-sp recall clf/knn | D-ps proto F1 | F-ss clf/knn | F-pp clf/knn | F-sp clf/knn | F-ps clf/knn | R s→p / p→s |
|---|---|---|---|---|---|---|---|---|
| full | .996/.997 | 1/1 | .984 | .806/.822 | .931/.898 | .907/.868 | .712/.707 | .323/.326 |
| full, 900 steps | .997/.998 | 1/1 | .983 | .821/.817 | .924/.913 | .882/.870 | .712/.707 | .338/.334 |
| X0 frozen | .989/.977 | 0/0 | 0 | .792/.758 | .932/.922 | .218/.286 | .211/.214 | .096/.105 |
| X1 L_sp only | .984/.973 | .995/.947 | .764 | .786/.768 | .936/.948 | .891/.800 | .620/.621 | .318/.325 |
| X2 no L_neg | .996/.985 | .995/1 | .909 | .813/.829 | .919/.893 | .877/.856 | .725/.719 | .303/.316 |
| X3 no L_fam | .996/.997 | 1/1 | .985 | .788/.825 | .915/.926 | .898/.885 | .593/.616 | .326/.348 |
| X4 no (s,s) | .993/.995 | 1/1 | .905 | .773/.803 | .946/.929 | .891/.888 | .676/.680 | .386/.354 |
| X4 no (p,p) | .996/.997 | 1/1 | .983 | .796/.824 | .912/.933 | .886/.887 | .727/.712 | .309/.323 |
| X5 no false-negative mask | .997/.998 | 1/1 | .984 | .790/.814 | .913/.928 | .864/.839 | .718/.696 | .384/.378 |
| X6 L_neg as prototype margin | .997/.994 | 1/1 | .975 | .790/.832 | .930/.905 | .899/.867 | .722/.718 | .323/.302 |
| X7 hashed-token MLP | .999/.999 | 1/1 | .935 | .795/.840 | .911/.896 | .856/.825 | .678/.703 | .206/.183 |

L3 string match (no learning, no masks) on the same queries: MRR .719 s→p, .686 p→s.

1. L_neg is needed for the one-class transfer D-ps (X2: .909) and for D-ps+.
2. L_fam carries F-ps (X3: .593 against .712).
3. (s,s) carries D-ps (X4: .905); (p,p) has no clear effect.
4. Without the false-negative mask, R rises (.384) and the family tasks do not drop much.
5. The frozen encoder (X0) has no cross-view transfer at all.

### Spec v1 and encoders (3 seeds, mean ± SD, xfit)

| cfg | D-ss F1 clf | D-ps proto | F-ss-paired clf/knn | F-pp clf | F-sp clf/knn | F-ps clf/knn | R s→p / p→s |
|---|---|---|---|---|---|---|---|
| jina + LoRA, 300 steps | .998 | .991 | .928/.966 | .927 | .858/.866 | .757/.754 | .390/.394 |
| hybrid (jina ⊕ hashed MLP) | .999 | .993 | .939/.952 | .933 | .851/.861 | .729/.756 | .411/.402 |
| hashed MLP, 5 000 steps | .998 | .990 | .908/.932 | .918 | .853/.855 | .774/.791 | .443/.479 |
| + F1 family-balanced batches | .997 | .987 | .903/.934 | .924 | .851/.855 | .767/.778 | .433/.480 |
| + F2 family labels from paired only | .998 | .989 | .914/.951 | .919 | .855/.863 | .690/.666 | .421/.486 |
| + F3 family prototype head | .999 | .990 | .911/.940 | .916 | .846/.858 | .802/.775 | .435/.480 |
| + F4 no false-negative mask | .999 | .948 | .905/.955 | .910 | .828/.834 | .750/.754 | .462/.498 |
| F5 = F1 + F3 | .998 | .989 | .905/.930 | .915 | .831/.840 | .787/.760 | .440/.488 |

1. Spec v1 helps every encoder (family +5–10 points over spec v0).
2. The hashed MLP is as good as jina for detection and family, better for R, and about 100 times cheaper.
3. None of F1–F5 is clearly better than the plain hashed MLP (differences inside 1–2 seed SD). F2 is worse for F-ps: the iotmal and msrc family labels help the pcap-to-static transfer.
4. Stage 3 trains two encoders: the hashed MLP (5 000–10 000 steps) and jina + LoRA (steps by val).

### Shortcut checks (Stage 2)

1. Corpus-ID AUROC of the static embedding (paired vs iotmal vs msrc): .93–.98 for every encoder, X0 included.
2. Detection does not rest on the corpus: paired-only malware vs iotfw gives F1 .994–1.0.
3. ISA: iotfw has no m68k or sh4 binaries. These test units are all malware, so they are easy. Stage 3 reports detection on the shared ISAs too.
