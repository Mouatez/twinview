# E30 time drift (TESSERACT style)

Date: 2026-12-10. Work dir: `W=$WORK`. Logs: `$W/logs/e30/`.
Question: S-time shows that detection stays but family and retrieval fall over time (F3). E30 tests whether
retraining over time recovers family and retrieval, and at what cost. The method follows TESSERACT
(Pendlebury et al. 2019): train on all data before a cut, test on each later time window, and summarise with AUT
(area under time).

No step executed a sample. The pcaps are offline. All splits are by binary hash.

## 1. Windows and cuts (fixed before training)

The windows are quarters of the paired VT-known binaries by `vt.first_submission_date`. A quarter with fewer
than 100 paired test binaries merges forward. The rule and the windows are in `docs/full/e30_windows.json`,
committed before any training (`src/full/drift/windows.py`). The old S-time cut (2017-12-01) is a window start.

| window | period | paired VT-known |
|---|---|---:|
| w0 | 2016-06 .. 2016-12 | 114 |
| w1 | 2016-12 .. 2017-03 | 195 |
| w2 | 2017-03 .. 2017-06 | 322 |
| w3 | 2017-06 .. 2017-09 | 594 |
| w4 | 2017-09 .. 2017-12 | 1382 |
| w5 | 2017-12 .. 2018-03 | 4890 |
| w6 | 2018-03 .. 2018-06 | 482 |
| w7 | 2018-06 .. 2020-06 | 292 |

Training cuts (each needs at least 250 paired binaries before it): 2017-03, 2017-06, 2017-09, 2017-12, 2018-03,
2018-06. For a cut the split is `splits.s_time(cut=...)`: paired VT-known before the cut go to train/val 85/15 by
`nd_group` (a group with a member at or after the cut is dropped: test wins); paired at or after the cut go to
test; VT-unknown paired are not in the split. iotmal seen pool: scan year 2019-2020 train/val, 2021-2022 test in
every cut. iotfw: the S-rand v2 parts (no time axis; a stated limit). The cut at 2017-12-01 equals the old
S-time split (checked: identical train/val/test id lists). H0 passes on all 6 unit sets (`h0_sets_e30.json`,
0 errors; no test-window hash in any train or val set).

## 2. Strategies (3 seeds each)

| id | strategy | encoder | downstream |
|---|---|---|---|
| T0 | no retrain | trained once at the first cut (2017-03) | fixed |
| T1 | head-only | the first-cut encoder | LR and the k-NN gallery refit on data before the cut (`drift/reembed.py`, no new training) |
| T2 | incremental | fine-tune the previous adapter on data before the cut (`train_xv.py --init-adapter`, lr 1e-4, 500 steps) | refit |
| T3 | full retrain | a fresh LoRA on data before the cut (recipe jv3, 1500 steps) | refit |

T3 at a cut is the model for the window that starts at that cut. T0 is the first-cut T3 run on every later
window. The `--init-adapter` dry run reproduced the parent val metrics exactly (cal R 0.1063, det 0.9999,
fam 0.4283, score 0.5115).

## 3. Metrics

Per test window (paired test binaries of the window): D-ss recall at a fixed 1 % FPR on the iotfw test set (and
AUROC), F-ss / F-ps / F-pp fam3 macro-F1, and R (mean of s->p and p->s MRR, same-ISA gallery). Fixed downstream
models (D-ss LR, fam3 k-NN k10, same-ISA retrieval), as `f3_summary.py`. Summary: AUT per metric and strategy
(`src/full/drift/evalwin.py`, `drift/agg.py` -> `docs/full/full/e30.json`). Mean +- SD over 3 seeds.

## 4. Results

The AUT (area under time) over the six test windows (2017-03 .. 2018-06) is in T10 and
`docs/full/full/e30.json`. Values: mean ± SD over 3 seeds, and in brackets the 95 % CI of the seed-mean AUT
(paired bootstrap, B = 1000: the nd_groups of each test window are drawn with replacement, the same draws for every
strategy and seed; every per-window metric is computed again from the raw per-unit outputs of `evalwin.py`).
F16 shows each metric per test window and strategy.

| metric | T0 no retrain | T1 head-only | T2 incremental | T3 full retrain |
|---|---:|---:|---:|---:|
| D-ss recall@FPR1 | 0.988±0.008 [0.984, 0.991] | 0.991±0.007 [0.987, 0.993] | 0.992±0.004 [0.988, 0.994] | 0.987±0.005 [0.982, 0.990] |
| D-ss AUROC | 0.998±0.001 [0.997, 0.999] | 0.999±0.001 [0.998, 0.999] | 0.999±0.001 [0.998, 0.999] | 0.998±0.001 [0.997, 0.999] |
| F-ss | 0.215±0.058 [0.200, 0.233] | 0.350±0.053 [0.333, 0.369] | 0.408±0.044 [0.393, 0.423] | 0.424±0.025 [0.406, 0.442] |
| F-ps | 0.125±0.065 [0.106, 0.145] | 0.213±0.058 [0.192, 0.233] | 0.276±0.027 [0.251, 0.304] | 0.271±0.009 [0.245, 0.297] |
| F-pp | 0.055±0.000 [0.039, 0.073] | 0.213±0.005 [0.189, 0.240] | 0.194±0.017 [0.167, 0.223] | 0.202±0.011 [0.177, 0.230] |
| R | 0.058±0.003 [0.052, 0.066] | 0.074±0.003 [0.067, 0.084] | 0.095±0.003 [0.086, 0.107] | 0.100±0.002 [0.091, 0.113] |
| GPU-h (train + embed) | 13.4 (= the first-cut T3 runs) | 5.5 | 36.9 | 95.2 |

Findings:
1. Detection does not drift. D-ss recall at 1 % FPR stays near 0.99 for all strategies (the CIs overlap).
   Retraining is not needed for detection.
2. Family and retrieval drift, and retraining recovers them. T0 (no retrain) gives F-ss AUT 0.215, F-pp 0.055 and
   R 0.058. Full retrain T3 raises F-ss to 0.424, F-pp to 0.202 and R to 0.100. The CIs of T0 and T3 do not
   overlap for any family or retrieval metric.
3. A fresh gallery gives part of the gain; the encoder update gives the rest. T1 (head-only: refit the LR and
   the k-NN gallery on recent data, the first-cut encoder) raises F-ss to 0.350 and F-pp to 0.213. The encoder
   update (T2, T3) adds about 0.06–0.07 F-ss and 0.06 F-ps over T1 (CIs do not overlap) and the most R
   (0.074 -> 0.100). For F-pp, T1 is as good as T2/T3 (the CIs overlap).
4. Cost vs gain. Incremental T2 (500 steps from the previous adapter) reaches F-ss 0.408 and R 0.095, close to
   full retrain T3 (0.424, 0.100; the CIs overlap), at about 40 % of the GPU time. Head-only T1 costs 5.5 GPU-h
   (embedding only).

GPU time (wall, train + embed, from `done.json`): T1 5.5 GPU-h (15 reembed runs), T2 36.9 GPU-h (15 runs, 500
steps), T3 95.2 GPU-h (18 runs, 1500 steps). T0 reuses the 3 first-cut T3 runs (13.4 GPU-h, already in T3).
Total new compute for the retrain strategies: 137.6 GPU-h.

Correction (2026-12-12). The first aggregate counted T1 at the first cut as missing ("Missing runs: 3" in T10).
A head-only refit at the first cut is the first-cut model itself, so T1 now uses the first-cut T3 run there, as
T2 already did. Before the fix, T1 AUT was over 5 windows and the other strategies over 6, and T1 looked better
than it is (F-ss 0.404 -> 0.350, F-ps 0.248 -> 0.213, F-pp 0.259 -> 0.213, R 0.077 -> 0.074). No run was missing.

Raw outputs and the bootstrap check. `evalwin.py` now writes the per-unit outputs (`e30win-N/preds.jsonl.gz`:
D-ss scores, family predictions, retrieval ranks, nd_group) and the commit of `GIT_COMMIT` (the first version
wrote only the metrics and "HEAD"). With all weights 1, the bootstrap code gives the stored metrics again: 432
values, max difference 5e-7 (the 6-decimal rounding of the stored values). A first version saved the D-ss scores
with 7 decimals; many scores are near 1.0, so the rounding made false ties, and AUROC differed by up to 0.003.
The scores are now saved at full precision.

Recompute: `drift/evalwin.py` was run again on 6 runs (T0/T3 first cut s0, T3 2017-12 s1, T1 2017-12 s0, T2
2018-03 s2, T1 2018-06 s1, T2 2017-06 s0) into a new dir (`$W/runs/2026-12-11-2133-e30-recompute/`): 260 metric
values, 0 differences from the stored `e30win/metrics.json`.

## 5. Traces

Each run has its own dir under `$W/runs/*-xv-e30-t{0,1,2,3}-<cut>-s<k>` (config with the git commit and seed, the
split hash lists, the embeddings, the per-window `e30win/` metrics, the logs). The views are
`*-xv-views-e30-cut-<cut>`. Nothing old was deleted or overwritten.
