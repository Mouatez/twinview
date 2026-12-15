# F3/F4/F5 inference and analysis passes on the main models

Date: 2026-12-06. Work dir: `$WORK` (`W`). Code commit on the GPU server: see `code/GIT_COMMIT` (synced before each pass).
Main runs: `f-srand-jv3-s0..s4` and `f-scamp-jv3-s0..s4` (`f1_main.md` §2). Run list: `scripts/f5_runs.sh`.
Aggregates copied to the repo: `docs/full/full/f5_agg_f-srand-jv3.json`, `f5_agg_f-scamp-jv3.json`, `f5_bl_cca.json`, `f5_e27_cases_samples.json`, `f5_e27_cases_summary.json`.

Status (2026-12-08): all passes are done. The 66 GPU jobs of section 9 finished; the final aggregation is in section 10 (`runs/2026-12-08-1901-f5-agg-c`, driver `scripts/f5_agg_c.sh`). Final aggregates in the repo: `docs/full/full/f5c_*.json`.

## 1. Commands and sub dirs

All drivers run on the GPU server from `$W/code`. Logs: `$W/logs/f5/`.

| step | command | output (per run) |
|---|---|---|
| xembed prep (CPU) | `scripts/f5_prep.sh` | `<s0>/xembed-{msrc_evalparts_srand,mollvm,iotmal_seen_2122,iotmal_unseen,iotobf,iotmalx_pairs,iotfw_pool}`, `<scamp s0>/xembed-msrc_evalparts_scamp` |
| msrc embed (CPU, `--cpu`) | `scripts/f5_cpu_embed.sh <prep> <run> ...` | prep dir (s0) or `<prep>/emb-<run>` |
| E12–E14 pass | `xeval.py R --only --open-set --open-extra <msrc emb> --fewshot --vt-bins` (`scripts/f5_cpu_a.sh`) | `xeval-3` |
| E14 pass after the VT fix | `xeval.py R --only --vt-bins` (`scripts/f5_cpu_b.sh`) | `xeval-4` |
| E16 msrc | `xcross.py R <msrc emb> --name xcross-msrc` | `xcross-msrc` |
| E5/E6 | `cluster.py R --msrc <msrc emb>` (s0 also `--src frozen=<X0> --src handcrafted=$W/data/full/baselines/static_hc.npz`) | `cluster` |
| frozen jina + CCA | `cca.py --views <views f-srand> --name f-srand-cca-frozen-s<k> --source emb:<X0> --seed <k>`, then `xeval.py` | `runs/2026-12-06-*-bl-f-srand-cca-frozen-s0..4/xeval` |
| E27 prep | `attrib.py prep R --n 200`; `attrib.py prep <s0> --cases xeval-2` | `explain`, `explain-cases-2` |
| E27 run (CPU) | `scripts/f5_attrib_cpu.sh <run> [explain-cases-2]` | same dir |
| GPU passes | `scripts/f5_gpu_jobs.sh > $W/tmp/f5/gpu_jobs.txt`; `scripts/f5_gpu.sh $W/tmp/f5/gpu_jobs.txt` | section 9 |
| summary | `f5_agg.py --name <group> <5 runs> --out ...`; `baselines/agg.py ...`; `robust/agg.py <kind> '<score glob>'` | `runs/2026-12-06-1832-f5-agg-b/` |

X0 = `runs/2026-12-06-0437-xv-f-srand-x0-s0` (frozen jina, f-srand units).
New tools: `src/full/xcross.py` (E16), `src/full/f5_agg.py` (mean ± SD over seeds of all F5 metrics), `src/full/robust/agg.py` (E8/E23 drop vs strength). Changes: `attrib.py --cases` (5 case studies), `cost.py` (host load per mode), `xeval.py` E14 (iotmal VT counts).

Notes:
1. CPU embedding: torch saw the busy GPUs and failed with "CUDA error: out of memory" on the first try. The drivers now set `CUDA_VISIBLE_DEVICES=""` for every CPU job. The failed dirs are in `<prep>/_failed_cuda_oom/`. The training jobs did not stop.
2. E14 fix: the manifest has `vt_known` empty for iotmal, so the first E14 pass (`xeval-3`) put all iotmal test units in `vt_unknown`. `xeval-4` uses `vt_malicious` when `vt_known` is not `0`. Use `xeval-4` for E14.
3. Case-study prep: the first `--cases` dir (`explain-cases`) has 4 samples (the VT lookup used the md5 key). Use `explain-cases-2`.

## 2. E12 open set (AUROC, unknown = positive; mean ± SD, 5 seeds)

Score: `proto` = 1 − max cosine to the known-family prototypes; `k10` = 1 − mean cosine to the 10 nearest fit units. Known = gafgyt, mirai, tsunami.

| unknown group | view | S-rand proto | S-rand k10 | S-camp proto | S-camp k10 |
|---|---|---|---|---|---|
| hajime | static | 0.979 ± 0.005 | 0.995 ± 0.002 | 0.991 ± 0.008 | 0.994 ± 0.003 |
| hajime | network | 0.689 ± 0.247 | 0.975 ± 0.029 | 0.768 ± 0.085 | 0.969 ± 0.019 |
| other (test) | static | 0.944 ± 0.014 | 0.589 ± 0.010 | 0.938 ± 0.006 | 0.465 ± 0.053 |
| msrc pnscan | static | 0.930 ± 0.039 | 0.921 ± 0.029 | 0.976 ± 0.014 | 0.938 ± 0.033 |
| msrc redmenshen | static | 0.950 ± 0.017 | 0.978 ± 0.013 | 0.930 ± 0.066 | 0.943 ± 0.040 |
| msrc lightaidra | static | 0.882 ± 0.040 | 0.833 ± 0.077 | 0.885 ± 0.060 | 0.861 ± 0.045 |

The static view separates the unknown families well. Hajime pcaps need the k10 score (proto is unstable over seeds). The `other` group is near the known units in k10 (AUROC 0.47–0.59): many `other` units share code with the known families.
LOFO groups come from the LOFO runs (F3 queue, not yet trained).

## 3. E13 few-shot (macro-F1 fam3, lr, 10 draws per seed; mean ± SD over 5 seeds)

| task | split | 1 shot | 5 shots | 10 shots | 50 shots | full fit (F1, lr) |
|---|---|---|---|---|---|---|
| F-ss | S-rand | 0.703 ± 0.032 | 0.832 ± 0.018 | 0.832 ± 0.016 | 0.813 ± 0.019 | 0.938 |
| F-pp | S-rand | 0.771 ± 0.029 | 0.893 ± 0.017 | 0.895 ± 0.017 | 0.903 ± 0.014 | 0.922 |
| F-sp | S-rand | 0.761 ± 0.012 | 0.886 ± 0.015 | 0.883 ± 0.019 | 0.877 ± 0.021 | 0.878 |
| F-ps | S-rand | 0.706 ± 0.041 | 0.854 ± 0.014 | 0.850 ± 0.016 | 0.863 ± 0.016 | 0.797 |
| F-ss | S-camp | 0.738 ± 0.018 | 0.801 ± 0.020 | 0.786 ± 0.022 | 0.800 ± 0.027 | – |
| F-pp | S-camp | 0.837 ± 0.068 | 0.918 ± 0.035 | 0.918 ± 0.039 | 0.924 ± 0.037 | – |
| F-sp | S-camp | 0.845 ± 0.022 | 0.906 ± 0.037 | 0.903 ± 0.046 | 0.923 ± 0.044 | – |
| F-ps | S-camp | 0.724 ± 0.039 | 0.819 ± 0.020 | 0.811 ± 0.027 | 0.816 ± 0.021 | – |

Five labelled samples per family give 0.80–0.92 macro-F1. The curve is flat after 5 shots. Balanced few-shot fits give a higher F-ps value than the full, mirai-heavy fit (0.85 vs 0.80). k1 and cproto values are in the aggregate JSON (`E13/<task>/n<k>/<model>/mean`).

## 4. E14 TPR per VirusTotal engine-count bin (test malware; `xeval-4`)

| bin | S-rand n | S-rand D-ss lr | S-rand D-ps proto-q100 | S-camp n | S-camp D-ss lr | S-camp D-ps proto-q100 |
|---|---|---|---|---|---|---|
| 0–4 | 213 | 0.993 ± 0.005 | 0.997 ± 0.006 | 138 | 0.999 ± 0.003 | 0.939 ± 0.035 |
| 5–9 | 256 | 1.000 | 0.998 ± 0.002 | 221 | 1.000 | 0.996 ± 0.003 |
| 10–19 | 460 | 0.998 ± 0.002 | 1.000 ± 0.001 | 397 | 0.997 ± 0.004 | 0.998 ± 0.004 |
| 20–29 | 859 | 0.998 ± 0.002 | 1.000 | 898 | 0.997 ± 0.001 | 0.988 ± 0.006 |
| 30–39 | 1 757 | 0.998 ± 0.001 | 1.000 ± 0.001 | 1 811 | 0.998 ± 0.001 | 0.992 ± 0.003 |
| 40–49 | 684 | 0.999 | 0.999 ± 0.001 | 581 | 1.000 ± 0.001 | 0.993 ± 0.005 |
| VT unknown (paired) | 335 | 0.999 ± 0.001 | 0.990 ± 0.005 | 266 | 0.984 ± 0.005 | 0.887 ± 0.038 |

No test binary has 50 or more engines. The static detector does not depend on the VT count. The pcap detector (D-ps) on S-camp loses recall on the binaries with 0–4 engines and on the VT-unknown binaries (0.94 and 0.89).

## 5. E16 cross-dataset (msrc val + test, 420 units; downstream fit on the run's train part)

| metric | S-rand | S-camp |
|---|---|---|
| malware recall at the cal threshold | 0.985 ± 0.006 | 0.985 ± 0.014 |
| recall at FPR 1 % (test iotfw) | 0.995 ± 0.005 | 0.995 ± 0.004 |
| AUROC vs test iotfw | 1.000 | 1.000 |
| fam3 macro-F1, kNN10 paired gallery | 0.485 ± 0.021 | 0.590 ± 0.081 |
| fam3 macro-F1, LR on paired | 0.516 ± 0.032 | 0.642 ± 0.056 |
| fam3 macro-F1, kNN10 all fit malware | 0.550 ± 0.017 | 0.687 ± 0.006 |
| fam3 macro-F1, kNN10 pcap gallery (F-ps) | 0.424 ± 0.020 | 0.582 ± 0.039 |

msrc builds (compiled from source, several ISAs and opt levels) are detected, but the family transfer from the paired data is weak (0.42–0.69). The iotmal 2021–22 part of E16 waits for its embeddings (section 9).

## 6. E5/E6 cluster structure (test part, f-srand)

Ours = mean ± SD over 5 seeds; frozen and handcrafted = s0 test units (`cluster` of s0).

| metric | ours static | ours network | frozen static | frozen network | handcrafted static |
|---|---|---|---|---|---|
| silhouette (cos), family | 0.358 ± 0.005 | 0.397 ± 0.020 | −0.157 | 0.198 | 0.025 |
| silhouette (cos), campaign | 0.584 ± 0.014 | 0.687 ± 0.009 | 0.341 | 0.626 | 0.067 |
| DBI, campaign | 1.36 ± 0.05 | 1.19 ± 0.04 | 2.04 | 1.32 | 2.68 |
| 1-NN accuracy, family | 0.984 ± 0.001 | 0.974 ± 0.002 | 0.981 | 0.958 | 0.979 |
| 1-NN accuracy, campaign | 0.938 ± 0.021 | 0.904 ± 0.007 | 0.833 | 0.914 | 0.750 |
| HDBSCAN ARI / NMI, campaign | 0.653 / 0.833 | 0.751 / 0.862 | 0.526 / 0.793 | 0.731 / 0.858 | 0.215 / 0.737 |
| agglomerative ARI / NMI, campaign | 0.658 / 0.880 | 0.706 / 0.907 | 0.628 / 0.819 | 0.522 / 0.842 | 0.256 / 0.595 |
| malware vs benign silhouette | 0.642 ± 0.005 | – | 0.104 | – | 0.066 |
| static vs network agreement ARI / NMI | 0.663 / 0.585 | | 0.181 / 0.301 | | – |

msrc variant 1-NN accuracy (same source, other ISA or opt level): 0.944 ± 0.009.
Family clusters: HDBSCAN family ARI is low for all sources (0.01–0.02), because HDBSCAN finds campaign-size clusters (120–150 static clusters). The family structure shows in 1-NN accuracy and silhouette.
The contrastive model gives a much better static–network cluster agreement than frozen jina (ARI 0.66 vs 0.18).

## 7. Frozen jina + CCA vs ours (f-srand, test; 5 seeds, CCA SD 0)

| metric | ours (jina v3) | frozen jina + CCA | handcrafted CCA |
|---|---|---|---|
| R s→p MRR, same-ISA | 0.250 ± 0.005 | 0.235 | 0.187 |
| R p→s MRR, same-ISA | 0.278 ± 0.006 | 0.262 | 0.213 |
| F-ss fam3 macro-F1 (lr / k10) | 0.938 / 0.918 | 0.832 / 0.939 | 0.774 / 0.721 |
| F-sp fam3 macro-F1 (lr / k10) | 0.878 / 0.919 | 0.686 / 0.814 | 0.785 / 0.780 |
| F-ps fam3 macro-F1 (lr / k10) | 0.797 / 0.869 | 0.488 / 0.528 | 0.650 / 0.461 |
| F-pp fam3 macro-F1 (lr / k10) | 0.922 / 0.905 | 0.879 / 0.914 | 0.870 / 0.859 |
| D-ss AUROC (lr / lgbm) | 1.000 / 1.000 | 0.964 / 0.999 | 0.950 / 0.997 |
| L3 string match MRR s→p / p→s (C2-leak upper bound) | 0.724 / 0.640 | same queries | same queries |

The retrieval gain over frozen jina + CCA is small (+0.015 MRR). The large gain is in the cross-view family transfer (F-ps +0.31 to +0.34, F-sp +0.10 to +0.19) and in the shared cluster structure (section 6). The CCA fit does not use the seed (SD 0). Handcrafted CCA = `bl-f-srand-cca-hc-s0..4` (F4), fam3 values from the same aggregate. f-scamp frozen + CCA waits for the frozen f-scamp embeddings (GPU job `frozen-scamp`).

## 8. E27 case studies (f-srand-jv3-s0, `explain-cases-2`, CPU, 32 IG steps)

| case | sample (sha256 prefix, ISA) | model output | top IG words | largest group drop (partner) |
|---|---|---|---|---|
| cross-ISA campaign c0011 (gafgyt; test members arm, mips ×3, x86, x86_64 ×2) | `fdf3183c7d5a` arm | F-ss, F-ps gafgyt (correct); partner cos 0.947 | static: `./hacka`, `wget`, `connectTimeout`, `Mozilla/5.0`; pcap: `no-answer`, `tcp/19` | S3 strings 0.097; N2 0.051 |
| correct mirai | `cd34392392af` x86 | F-ss, F-ps mirai; partner cos 0.911 | static: `/dev/watchdog`, `ioctl`, user agents; pcap: `tcp/2323`, `telnet`, `tcp/80` | SB2 0.028, S3 0.028 |
| mirai → gafgyt miss | `a566206385cd` x86_64 | F-ss and F-ps predict gafgyt | static: `wget`, `juantech` (credential), `777`; pcap: `no-answer`, `tcp/23` | S3 0.022; N2 0.039 |
| VT unknown (no family) | `025d36034314` mips | nearest prototype gafgyt; partner cos 0.757 | string-table counts, ELF header fields; pcap: high ports | SB1 0.038 |
| benign iotfw near the boundary | `ed6013ac212f` ppc | D-ss lr score 0.512 (highest test iotfw) | string-table counts, ELF header fields | SB1 0.065, S1 0.045 |

Signature share of the top-20 IG tokens over the 5 cases: static 0.17 (base rate 0.08), network 0.075 (base rate 0.025). The IG completeness error is low for the three family cases (0.02–0.35) and high for the two cases without a family (1.2–3.4); read their IG maps with care.
Sample-level token attributions: `explain-cases-2/tokens.jsonl.gz` (tokens, words, groups, IG, token-occlusion drop per view).
The 200-sample E27 runs (s0, s1, s2) run on the CPU now (`logs/f5/attrib_cpu_<run>-explain.log`, about 5–6 h each).

## 9. GPU passes (driver `scripts/f5_gpu.sh`; done 2026-12-08)

The driver takes a GPU only when it has < 500 MiB in use at two checks 60 s apart. It does not touch `queue/gpu.txt`. State: `$W/logs/f5/gpu/<job>.{started,done,fail}`, log `$W/logs/f5/gpu.log`. Stop: `touch $W/tmp/f5/STOP`.

Job order (65 jobs, `$W/tmp/f5/gpu_jobs.txt`), each with a CPU post step:
1. s0: iotfw pool → `xeval --only --pool` (E11); robust net → `score.py net` (E8, E23 pcap edits); robust static → `score.py static` (E23 strip); iotmal 2021–22 → `xcross.py --name xcross-2122` (E16); mollvm and iotobf → `score.py obf`; iotmalx → `score.py pairs`; iotmal unseen → `cluster.py --unseen` (E29).
2. frozen f-scamp embeddings → frozen jina + CCA on f-scamp (5 seeds) + xeval.
3. MalConv, 5 seeds × 2 splits (`baselines/run_gpu.sh`).
4. The same lists for s1–s4; iotfw pool and robust net/static for the 5 f-scamp runs.
5. E28 `cost.py` on s0 (all modes; the host load per mode is in `summary.json`).

After the GPU passes:
1. `robust/agg.py net|static|pairs|obf '<prep>/emb-*/score-<kind>*'` (E8/E23 drop vs strength, mean ± SD).
2. `f5_agg.py` again (E11, E16 2021–22, E29), `baselines/agg.py` for MalConv and f-scamp frozen CCA.
3. Fill the E11, E8/E23, E28, E29 and MalConv tables here.

Not started: E17 LOAO and the LOFO open-set groups (their runs are in the training queue).

## 10. Final aggregation (2026-12-08, after the GPU passes)

Command (GPU server, `$W/code`): `nix-shell nix/cpu.nix --run 'bash scripts/f5_agg_c.sh'`. Output dir: `runs/2026-12-08-1901-f5-agg-c` (`f5_f-{srand,scamp}-jv3.json`, `robust_<group>.json` + `.md`, `bl_f-{srand,scamp}.json` + `.md`, `e28_cost_summary.json`, `links/` = one symlink per seed to the newest score dir). Repo copies: `docs/full/full/f5c_*.json`.
Cells: mean ± SD over 5 seeds unless noted. Paper tables and figures: `src/full/paper/` (T3–T9, F7, F8, F13, F14).

### 10.1 E11 realistic prevalence (iotfw exec pool)

Negatives: the 117 206 pool ELF minus the 17 000 train and val iotfw units of the run = 100 206. Positives: the test malware (S-rand 4 564, S-camp 4 312). Model choice of the paper: lr (val-chosen for D-ss AUROC).

| split | model | AUROC | TPR@1%FPR | TPR@0.1%FPR | TPR@0.01%FPR | cal FPR | precision at 1 % / 0.1 % (cal threshold) |
|---|---|---|---|---|---|---|---|
| S-rand | lr | 0.99994 | 1.000 | 0.999 ± 0.001 | 0.952 ± 0.026 | 0.0005 ± 0.0004 | 0.951 ± 0.031 / 0.681 ± 0.143 |
| S-rand | lgbm | 1.0000 | 1.000 | 1.000 | 0.966 ± 0.038 | 0.0008 ± 0.0007 | 0.926 ± 0.055 / 0.602 ± 0.203 |
| S-rand | k10 | 0.9999 | 1.000 | 1.000 | 0.000 | 0.0003 ± 0.0001 | 0.974 ± 0.006 / 0.789 ± 0.038 |
| S-camp | lr | 1.0000 | 1.000 | 0.996 ± 0.001 | 0.949 ± 0.036 | 0.0018 ± 0.0010 | 0.854 ± 0.066 / 0.387 ± 0.098 |
| S-camp | k10 | 0.9992 | 0.999 | 0.995 ± 0.001 | 0.000 | 0.0018 ± 0.0011 | 0.854 ± 0.080 / 0.415 ± 0.196 |

1. The cal threshold (chosen on val with 3 000 iotfw units) gives 0.05–0.2 % FPR on the pool. At 1 % prevalence the precision is 0.85–0.97; at 0.1 % it falls to 0.39–0.79.
2. A threshold set on the pool at FPR 1e-4 gives precision 0.90 (S-rand) and 0.90 (S-camp) at 0.1 % prevalence with TPR 0.93–0.94. This threshold uses the pool itself, so it is optimistic; it shows what a site-specific benign calibration can give.
3. kNN scores are discrete: TPR at FPR 1e-4 is 0.

### 10.2 E8 early detection (S-rand test runs, 699 active; kNN10 F-pp/F-sp fam3, same-ISA MRR)

| network input | F-pp | F-sp | R p→s | R s→p |
|---|---|---|---|---|
| all packets (base) | 0.902 ± 0.017 | 0.919 ± 0.012 | 0.256 ± 0.005 | 0.250 ± 0.005 |
| first 1 packet | 0.670 ± 0.121 | 0.584 ± 0.111 | 0.150 ± 0.017 | 0.137 ± 0.009 |
| first 5 | 0.681 ± 0.108 | 0.704 ± 0.115 | 0.162 ± 0.010 | 0.144 ± 0.007 |
| first 10 | 0.719 ± 0.062 | 0.738 ± 0.073 | 0.164 ± 0.002 | 0.163 ± 0.005 |
| first 20 | 0.606 ± 0.017 | 0.636 ± 0.040 | 0.158 ± 0.007 | 0.162 ± 0.008 |
| first 10 s / 60 s | 0.717 / 0.689 | 0.675 / 0.712 | 0.167 / 0.165 | 0.158 / 0.165 |

S-camp gives the same pattern (base F-pp 0.954; first 1–20 packets 0.58–0.71; first 60 s 0.84).
Every cut loses 0.18–0.30 F-pp and about 0.09 MRR, and the loss does not shrink from 1 to 20 packets. The cut texts differ from the full texts also in the N3 shares and the flow counts, which the model saw only for whole runs (no cut augmentation in training). Early detection is therefore weak with this model; a model trained with cut augmentations is an open item.

### 10.3 E23 pcap edits (S-rand; drop = base − variant)

| edit | F-pp | F-sp | R p→s | cosine to base |
|---|---|---|---|---|
| padding 64 / 256 / 1 024 B | 0.902 (no change) | 0.919 | 0.256 | 1.000 |
| fragmentation ×2 / ×4 | 0.873 / 0.855 | 0.885 / 0.862 | 0.255 / 0.253 | 0.999 |
| jitter 0.5 / 2 / 10 s | 0.889 / 0.895 / 0.867 | 0.896 / 0.899 / 0.871 | 0.229 / 0.227 / 0.228 | 0.993 |
| sandbox noise ×0.1 / 0.5 / 1 | 0.893 / 0.872 / 0.889 | 0.909 / 0.901 / 0.896 | 0.229 / 0.231 / 0.233 | 0.880 |
| packet drop 10 / 30 / 50 % | 0.820 / 0.830 / 0.870 | 0.819 / 0.825 / 0.875 | 0.175 / 0.175 / 0.174 | 0.981 |
| dummy flows 1 / 5 / 20 | 0.861 / 0.800 / 0.716 | 0.855 / 0.770 / 0.675 | 0.239 / 0.201 / 0.132 | 0.888 |

1. The network text has no payload sizes, so padding has no effect. Fragmentation, jitter and noise cost at most 0.05 F-pp.
2. Dummy flows are the strongest edit: 20 dummy flows cost 0.19 F-pp, 0.24 F-sp and halve R p→s.
3. Packet drop costs 0.03–0.08 F-pp and 0.08 MRR; the drop does not grow with the rate (the noise filter and the per-run shares absorb it).

### 10.4 E23 static edits, packing, obfuscation (S-rand, 5 seeds)

| test | units | malware recall (cal threshold) | other |
|---|---|---|---|
| original test units (paired + iotmal + msrc + iotfw) | 7 564 | 0.998 ± 0.001 | FPR 0.0007; F-ss kNN10 0.918 |
| `strip --strip-all` (files that strip reads; matched units) | 6 659 (3 664 malware) | 0.9975 ± 0.0012 (base 0.998) | FPR 0.0007; F-ss 0.909; cosine 0.989 |
| strip + .comment/.note removed | 6 659 | 0.9975 ± 0.0012 | F-ss 0.909 |
| S-camp strip | 6 591 | 0.9974 ± 0.0014 | F-ss falls 0.869 → 0.752 |
| UPX-packed copy vs unpacked copy (iotmalx, 49 522 pairs) | 2 × 49 522 | 0.9996 / 0.9993 | cosine 0.905 (p10 0.870); family agreement 0.981 |
| mollvm none / bcf / fla / split / sub | 870 / 175 each | 0.989 / 0.987 each | family acc. 0.93; cosine to the none build 0.98–1.00 |
| iotobf none (no obfuscation pass) | 285 | 0.663 | family acc. 0.61 |
| iotobf bcf / sub / split | 5 470 / 3 244 / 572 | 0.892 / 0.898 / 0.915 | family acc. 0.84–0.87 |
| iotobf strenc / vm / constenc / adec | 1 178 / 779 / 887 / 1 195 | 0.507 / 0.594 / 0.639 / 0.629 | family acc. 0.55–0.62 |

1. Stripping does not change detection. On S-camp, it lowers static family F1 by 0.12 (symbol names carry campaign-specific family cues).
2. The packed and the unpacked copy get the same verdict (recall ≥ 0.999); the packing test compares S1/S3/S4 only (same SB atoms, `f0_data.md` §4).
3. iotobf recall is low also without an obfuscation pass (none 0.663): the iotobf builds (aarch64, armv7 and x86_64 dynamic builds of other sources) are far from the training malware. The pass effect is therefore not separable from this corpus shift. mollvm (same sources as msrc) stays at 0.99.

### 10.5 E16 iotmal 2021–2022 (23 674 units, static; downstream fit on the S-rand train part)

| metric | S-rand (5 seeds) |
|---|---|
| malware recall at the cal threshold / at FPR 1 % | 0.9998 ± 0.0001 / 1.000 |
| AUROC vs test iotfw | 1.000 |
| fam3 macro-F1, kNN10 all fit malware | 0.894 ± 0.015 |
| fam3 macro-F1, kNN10 paired gallery / LR on paired | 0.852 ± 0.023 / 0.648 ± 0.037 |
| fam3 macro-F1, kNN10 pcap gallery (F-ps) / pcap prototypes | 0.723 ± 0.052 / 0.736 ± 0.028 |
| same, units not in the train TLSH clusters ("new") kNN10 all / pcap | 0.934 ± 0.008 / 0.800 ± 0.042 |

Two later scan years are detected without loss. The family transfer from the pcap gallery reaches 0.72–0.80.

### 10.6 E29 in-the-wild linking (iotmal unseen pool, 24 451 units)

The link rule needs precision ≥ 0.9 on the paired binaries of the part. The campaign top-1 accuracy of the paired calibration units is 0.691 ± 0.013 (534 units, 785 campaigns), so the rule gives the threshold cosine 1.0, and 0.4 ± 0.5 units link (share 1.6e-5). **E29 links almost nothing at this precision.** The cosine histogram (F13c) shows that the unseen units are as close to the campaign centroids as the paired units with the wrong campaign. C2 campaigns (defined by shared C2 IPs and domains) are not recoverable from the masked static view at a high precision.

### 10.7 Baselines after the GPU passes (test; full table: paper T3)

| baseline | split | D-ss AUROC | D-ss F1 | F-ss fam3 | R s→p / p→s (same ISA) | F-sp / F-ps fam3 (lr) |
|---|---|---|---|---|---|---|
| MalConv (5 seeds) | S-rand | 0.999 ± 0.001 | 0.992 ± 0.004 | 0.670 ± 0.039 | – | – |
| MalConv (5 seeds) | S-camp | 0.999 ± 0.001 | 0.987 ± 0.005 | 0.613 ± 0.033 | – | – |
| frozen jina + CCA | S-camp | 0.957 | 0.902 | 0.772 | 0.248 / 0.248 | 0.788 / 0.521 |
| ours (val-chosen) | S-camp | 1.000 | 0.997 ± 0.001 | 0.863 ± 0.013 | 0.259 / 0.274 | 0.950 / 0.827 |

### 10.8 E28 cost (f-srand-jv3-s0; host shared with other jobs, load 8–26 of 96 cores)

| mode | latency static / network (ms, batch 1) | throughput static / network (samples/s) | peak memory | cosine to fp32 |
|---|---|---|---|---|
| GPU fp16 (Quadro RTX 4000) | 54 / 55 | 38.9 / 347 | 1.74 GB GPU | 1.000 |
| CPU fp32, 32 threads | 514 / 60 | 2.1 / 18.4 | 3.4 GB RSS | 1 |
| CPU fp32, 4 cores | 915 / 163 | 1.1 / 8.4 | 3.4 GB | 1 |
| CPU int8 attention-only, 32 threads | 387 / 67 | 2.6 / 23.2 | 4.6 GB | 0.983 / 0.995 |
| CPU int8 all Linear, 32 threads | 249 / 52 | 1.9 / 22.9 | 4.9 GB | 0.716 / 0.817 |

Model: 494 M base parameters + 8.8 M LoRA (adapter file 35 MB). Feature extraction per sample (median, one core): static 67 ms + bridge 38 ms; network 217 ms. Mean tokens: static 490, network 35.
int8 on all Linear layers changes the embeddings too much (cosine 0.72); int8 on the attention projections keeps cosine ≥ 0.98 with a 25 % lower static latency. The CPU values are upper bounds because the host was not idle.

### 10.9 Open after F5

1. E17 LOAO test passes: done 2026-12-08 22:06 (`scripts/f3_loao_eval.sh`, `xeval-2` in the 7 LOAO runs; values in `paper/shared/tables/t5_general.md`).
2. E8: no cut augmentation in training; the early-detection result is a lower bound for the method.
3. E19 U2(c) YARA scan: not run.
