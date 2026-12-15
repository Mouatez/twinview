# Full-phase report: answers to RQ1–RQ7

Date: 2026-12-08, updated 2026-12-09 (F8: E10 vendor and OpenWrt time holdout, E19 YARA, LOFO tsunami s0, baseline reruns; `f8_close.md`). Work dir: `W=$WORK`. All run dirs are in `$W/runs/`.
Stage reports: `f0_data.md`, `f1_main.md`, `f2_ablations.md`, `f3_generalization_runs.md`, `f4f5_code.md`, `f5_inference.md`, `f7_release.md`, `f8_close.md`.
Paper items: `paper/shared/figs/` (F1–F15), `paper/shared/tables/` (T1–T9), `paper/shared/extra/` (reviewer material). Generator: `src/full/paper/make_all.py`. It reads only run dirs and aggregates. It does no training.

## 0. How to read the numbers

1. The main model is jina v3: jina-code-embeddings-0.5b + LoRA rank 16, λ 0.5, spec v1 masks. Main runs: `f-srand-jv3-s0..4` (S-rand v2) and `f-scamp-jv3-s0..4` (S-camp, campaign-disjoint).
2. Each task uses a downstream model on the frozen space. We choose this model on val (mean over the seeds). Then we use the test part once. The tables give the test value of the val-chosen model.
3. A cell is mean ± SD over the seeds and a 95 % CI. The CI comes from the cluster bootstrap by near-duplicate group (xagg) when it exists. Else it is the t interval over the seeds.
4. Seeds: 5 for main runs and baselines, 3 for ablations and generalization runs, 1 for the group drops, LOAO, training size and the run split.
5. Task names: R = retrieval (s→p binary to traffic, p→s traffic to binary, same-ISA gallery, MRR). D-ss = static malware vs iotfw. D-ps = pcap-only threshold (proto-q100) on static units. F-xy = family macro-F1 (fam3 = gafgyt, mirai, tsunami), query view x, fit view y.

## RQ1. Which features and text formats give the best shared space?

**Answer.** Spec v1 stays the choice: static S1, S3, S4, SB; network N2, N3; JSON; 1 024 tokens; c2, tool and alias masks. No single group carries detection. The strings (S3) carry retrieval. The bridge atoms (SB) carry the static family and the pcap → static family. The network endpoints (N2) carry the network family. The text-format search is from the sample phase only.

| evidence (S-rand v2 test, 1 seed per drop) | D-ss F1 | F-ss | F-pp | F-sp | F-ps | R s→p | R p→s |
|---|---|---|---|---|---|---|---|
| full model (5 seeds) | 0.999 | 0.941 | 0.907 | 0.924 | 0.877 | 0.250 | 0.278 |
| drop S3 strings | 0.999 | 0.939 | 0.908 | 0.907 | 0.820 | 0.166 | 0.176 |
| drop SB bridge atoms | 0.999 | 0.844 | 0.889 | 0.928 | 0.794 | 0.242 | 0.271 |
| drop S4 imports | 0.999 | 0.919 | 0.915 | 0.936 | 0.833 | 0.246 | 0.278 |
| drop N2 endpoints | 0.999 | 0.959 | 0.842 | 0.833 | 0.869 | 0.230 | 0.272 |

Items: T6, F9. Runs: `f-srand-drop-{s1,s3,s4,sb,n2,n3}-s0`. Sample phase: `features.md`, `report_sample_phase.md`.

## RQ2. How well does a binary find its traffic, and traffic its binary?

**Answer.** The shared space links a binary and its own run better than all baselines. The absolute level is moderate: MRR 0.25 (s→p) and 0.28 (p→s) in a same-ISA gallery, Recall@10 about 0.5. The masks remove the C2 strings. Without masks, R rises to 0.64. The raw C2 string match gets 0.72 / 0.64. Thus most of the easy retrieval signal is C2 identity.

| method (S-rand v2 test) | R s→p MRR | R p→s MRR |
|---|---|---|
| ours (5 seeds) | 0.250 ± 0.005 [0.216, 0.359] | 0.278 ± 0.006 [0.244, 0.387] |
| ours, S-camp (5) | 0.259 ± 0.008 | 0.274 ± 0.010 |
| frozen jina + CCA (5) | 0.235 | 0.262 |
| handcrafted static × flow CCA (5) | 0.187 | 0.213 |
| frozen jina, no training (X0) | 0.040 | 0.041 |
| leaky model, no masks (3) | 0.637 ± 0.011 | 0.634 ± 0.011 |
| no false-negative mask (X5, 3) | 0.323 ± 0.008 | 0.353 ± 0.003 |
| L3 raw C2 string match (leak bound) | 0.724 | 0.640 |

Items: T3, F3, T7. Runs: main runs `xeval-2`; `bl-f-srand-cca-{frozen,hc}-s0..4`; `f-srand-{leaky,x5}-s0..2`.

## RQ3. Do families, variants and campaigns form groups? Can we attribute a family from either view?

**Answer.** Yes. The family is clear in both views and across the views: fam3 macro-F1 0.88–0.94 on S-rand and 0.83–0.95 on S-camp. The space forms campaign-size clusters. The static and the network clusters of the same binaries agree (ARI 0.66; frozen jina 0.18). The main error is mirai traffic that the model reads as gafgyt (F-ps: 10 % of mirai). Early detection from the first packets is weak.

| evidence | S-rand v2 | S-camp |
|---|---|---|
| F-ss fam3 (static) | 0.941 ± 0.009 (lgbm) | 0.863 ± 0.013 (lr) |
| F-pp fam3 (pcap) | 0.907 ± 0.033 (lgbm) | 0.937 ± 0.015 (lr) |
| F-sp fam3 (static → pcap fit) | 0.924 ± 0.015 (lgbm) | 0.950 ± 0.014 (lgbm) |
| F-ps fam3 (pcap → static fit) | 0.877 ± 0.015 (cproto) | 0.827 ± 0.017 (cproto) |
| silhouette by family, static: ours / frozen / handcrafted | 0.358 / −0.157 / 0.025 | – |
| static vs network cluster ARI: ours / frozen | 0.663 / 0.181 | – |
| msrc variant 1-NN (other ISA or opt level) | 0.944 ± 0.009 | – |
| E8: F-pp with the first 10 packets / all packets | 0.72 / 0.90 | 0.61 / 0.95 |

Items: T4, F4, F5, F6, F7(a, b), F10. Runs: main runs (`xeval-2`, `cluster`, `cluster-2`); `robust-net-f-{srand,scamp}` scores (`f5-agg-c`).

## RQ4. Can the space separate malware from real firmware without benign traffic?

**Answer.** Yes, at a very high level. The result does not come from the known metadata shortcuts. D-ss AUROC is 1.000 and F1 is 0.999. On a test set matched by ISA, link type, stripped state and size, AUROC stays 1.000. Against the full iotfw exec pool (100 206 ELF), the val threshold gives precision 0.95 at 1 % prevalence and 0.68 at 0.1 % prevalence. A pcap alone sets a threshold for the static view (D-ps 0.998; S-camp 0.988).

| evidence (S-rand v2 test unless noted) | value |
|---|---|
| D-ss AUROC / F1 (lr, 5 seeds) | 1.000 / 0.999 ± 0.000 |
| D-ss AUROC, matched test units | 1.0000 ± 0.0000 |
| D-ps F1, pcap-only threshold (S-rand / S-camp) | 0.998 ± 0.000 / 0.988 ± 0.003 |
| E11 pool: TPR at FPR 0.1 % / 0.01 % | 0.999 ± 0.001 / 0.952 ± 0.026 |
| E11 pool: precision at 1 % / 0.1 % prevalence (cal threshold) | 0.951 ± 0.031 / 0.681 ± 0.143 |
| same, S-camp | 0.854 ± 0.066 / 0.387 ± 0.098 |
| E10 one iotfw source left out of training (4 sources) | AUROC ≥ 0.9996 (T5; vendor lowest) |
| E10 one vendor left out (8 vendors, 2 565–23 179 pool ELF each; lr) | AUROC ≥ 0.9995 (avm lowest); FPR at the cal threshold ≤ 0.0016 |
| E10 OpenWrt series ≥ 23.05 left out (3 865 pool ELF; lr) | AUROC 1.0000; FPR 0.0003 |
| H0 floor: link type alone (paired vs iotfw) | AUROC 0.979 |
| handcrafted + LightGBM without tool columns | D-ss F1 0.997, AUROC 1.000 |

Items: T3, T5, T7, F8. Runs: main runs `xeval-2` (test), `xeval-5` (pool); `bl-f-*-trees-*`.

## RQ5. Does the model generalize?

**Answer.** Partly. Detection generalizes to all tested shifts: time, other datasets, VT-unknown samples and left-out ISAs. Open-set scores separate novel and left-out families in the static view (AUROC 0.92–0.99). A left-out ISA keeps detection (AUROC ≥ 0.9987) but loses family F1 on arm, x86_64 and m68k+sh4. Family attribution does not generalize well over time: with training before 2017-12, F-ss falls to 0.54 and F-ps to 0.53. The family transfer to binaries built from leaked source (msrc) is weak (0.42–0.55).

| evidence | value |
|---|---|
| E12 open set, static k10 AUROC: hajime / msrc pnscan / msrc redmenshen | 0.995 / 0.921 / 0.978 |
| E12 LOFO, static k10 AUROC: left-out mirai / tsunami (3 seeds each) | 0.978 ± 0.004 / 0.984 ± 0.003 |
| E12 LOFO, network k10 AUROC: left-out mirai / tsunami | 0.932 ± 0.025 / 0.864 ± 0.022 |
| E13 few-shot fam3 macro-F1, 5 samples per family (F-ss / F-pp / F-sp / F-ps) | 0.83 / 0.89 / 0.89 / 0.85 |
| E14 TPR of VT-unknown paired test binaries (D-ss / D-ps), S-rand | 0.999 / 0.990 |
| E15 S-time (3 seeds): D-ss F1 / D-ps F1 / F-ss / F-ps / R s→p | 0.985 / 0.989 / 0.539 / 0.532 / 0.019 |
| E16 iotmal 2021–22: recall / fam3 kNN10 all fit / pcap gallery | 0.9998 / 0.894 / 0.723 |
| E16 msrc builds: recall / fam3 kNN10 all fit / pcap gallery | 0.985 / 0.550 / 0.424 |
| E17 LOAO (1 seed per left-out ISA): D-ss AUROC / D-ps recall | ≥ 0.9987 / 0.962–1.000 |
| E17 LOAO: F-ss fam3 (arm, x86_64, m68k+sh4 lowest) | 0.835, 0.869, 0.783 (others 0.935–0.990) |
| E17 LOAO: R p→s MRR on the left-out ISA (smaller gallery, not comparable to S-rand) | 0.12–0.25 |
| E18 training size 12.5 % → 100 %; gallery size | F12 |
| E19 S-unk (3 seeds): TPR VT-known / VT-unknown | 0.996 / 0.993 |
| E19 S-unk: MRR p→s VT-known / VT-unknown | 0.152 / 0.076 |
| E19 S-unk: share in a campaign with train members, VT-unknown / VT-known | 0.019 / 0.147 |
| E19 S-unk: kNN family agrees with the C2-campaign majority (36 units) | 0.84 |
| E19 U2(c): public YARA rules (Elastic, pinned commit) match a family: VT-known / VT-unknown | 0.386 / 0.412 |
| E19 U2(c): YARA family = AVClass family (VT-known, 430 one-family hits) | 0.974 |
| E19 U2(c): kNN family = YARA family (VT-unknown, 672 one-family hits, 3 seeds) | 0.983 ± 0.006 |

Items: T5, T8, F7(c), F8(c), F11, F12, F13. Runs: `f-lofo-{mirai,tsunami}-jv3-s0..2`, `f-stime-jv3-s0..2`, `f-sunk-jv3-s0..2`, `f-loao-*-jv3-s0`, `f-srand-frac*-jv3-s0`; main runs (`xeval-3`, `xeval-4`, `xcross-msrc`, `xcross-2122`).

## RQ6. Does the model use shortcuts? Is it robust to evasion?

**Answer.** The known shortcuts do not carry the results. The masks cost only R. More toolchain masks (M1) cost at most 0.025. A random run split inflates the values (R +0.15, F-ps +0.06), so we split by binary. The campaign-disjoint split lowers F-ss by 0.08. Padding, fragmentation, jitter and noise change little. Dummy flows are the strongest pcap edit (F-pp −0.19 with 20 flows). Strip and UPX packing do not change detection. The model beats the baselines on the cross-view and the static family tasks. A flow-feature LightGBM is better on the pcap-only family task (F-pp 0.947 vs 0.907 on S-rand).

| evidence | value |
|---|---|
| leaky (no masks) vs masked: R s→p / F-ps | 0.637 / 0.842 vs 0.250 / 0.877 |
| M1 toolchain masks: D-ss F1 / F-ps | 0.998 / 0.852 |
| E21 run split vs hash split: R s→p / F-ps / F-pp | 0.400 / 0.940 / 0.977 vs 0.250 / 0.877 / 0.907 |
| E22 header-only / protocol-only network view: F-pp | 0.897 / 0.647 |
| E23 dummy flows 1 / 5 / 20: F-pp | 0.861 / 0.800 / 0.716 (base 0.902) |
| E23 strip: malware recall (matched units) | 0.9975 (base 0.998) |
| E23 UPX packed / unpacked copy: recall; cosine | 0.9996 / 0.9993; 0.905 |
| E23 mollvm passes / iotobf passes: recall | 0.987 / 0.51–0.92 (iotobf without a pass: 0.66) |
| E24/E25 F-ss: ours / LightGBM / MalConv | 0.941 / 0.833 / 0.670 |
| E24/E25 F-ps: ours / frozen jina + CCA / handcrafted CCA | 0.877 / 0.488 / 0.650 |
| E24/E25 F-pp: ours / LightGBM flows / packet CNN (S-rand) | 0.907 / 0.947 / 0.894 |
| E26 ablations: no L_fam / L_sp only / frozen: F-ps | 0.594 / 0.496 / 0.404 |

Items: T3, T6, T7, F9, F14, `paper/shared/extra/shortcut_summary.*`, `paper/shared/extra/ablation_full.*`. Runs: `f-srand-{x0..x8,x7hm,leaky,m1,nh,np}-s*`, `f-srunsplit-jv3-s0`, `bl-f-*`, robust scores (`f5-agg-c`).

Note on X4a. The run without (s,s) pairs (X4a, 3 seeds) is higher than the full model on F-ps (0.915 vs 0.877) and F-pp (0.935 vs 0.907). The CIs overlap, and |Δ| is about 2 seed SD. We do not change the recipe on test data. The paper reports X4a as it is (T6, `ablation_full`).

## RQ7. What does the model use, and what does it cost?

**Answer.** The top attributed static tokens match known Mirai/Gafgyt markers 2.6 times more often than the base rate (0.196 vs 0.075). Strings carry the largest share of the static attribution (0.40). Then come symbols, syscalls and network constants. Endpoints carry 0.65 of the network attribution. One sample costs 54 ms on the GPU. On 4 CPU cores, one static text costs about 0.9 s (fp32). Linking in-the-wild samples to known C2 campaigns at precision 0.9 links almost no sample.

| evidence | value |
|---|---|
| E27 top-20 IG tokens that match a signature, static / network (3 seeds, 200 samples) | 0.196 / 0.039 (base 0.075 / 0.019) |
| E27 IG share per static group: strings / symbols / syscalls / net constants / header | 0.40 / 0.19 / 0.16 / 0.15 / 0.09 |
| E28 GPU fp16: latency static / network; throughput | 54 / 55 ms; 39 / 347 per s |
| E28 CPU fp32, 4 cores: latency static / network | 915 / 163 ms |
| E28 CPU int8 (attention only): cosine to fp32, static / network | 0.983 / 0.995 |
| E28 model: base / LoRA parameters; adapter file | 494 M / 8.8 M; 35 MB |
| E29 iotmal unseen pool linked at precision 0.9 | 0.4 of 24 451 (campaign top-1 0.69) |

Items: T9, F13(c), F15, `paper/shared/extra/cases.md`, `paper/shared/extra/case*_attrib.pdf`. Runs: `f-srand-jv3-s{0,1,2}/explain`, `f-srand-jv3-s0/explain-cases-2`, `f-srand-jv3-s0/cost`, `cluster-2` of the S-rand runs.

## RQ → experiment → file map

| RQ | experiments | paper items | aggregates (repo `docs/full/full/`) | run dirs (`$W/runs/`) |
|---|---|---|---|---|
| RQ1 | E1–E3 | T6, F9 | `agg_f2-*.json` | `*-xv-f-srand-drop-*-s0`, `*-xv-f-srand-x{1..4b}-s*` |
| RQ2 | E4 | T3, F3 | `agg_f-{srand,scamp}-jv3.json`, `f5c_bl_f-*.json` | main runs, `*-bl-f-*-cca-*` |
| RQ3 | E5–E8 | T4, F4–F7, F10 | `f5c_f5_f-*-jv3.json`, `f5c_robust_net-*.json` | main runs `cluster*`, `robust-net-*` |
| RQ4 | E9–E11 | T3, T5, F8 | `f5c_f5_f-*-jv3.json` (E11) | main runs `xeval-2`, `xeval-5` |
| RQ5 | E12–E19 | T5, T8, F7, F8, F11–F13 | `f5c_f5_*` (E12–E16) | `*-f-lofo-*`, `*-f-stime-*`, `*-f-sunk-*`, `*-f-loao-*`, `*-frac*` |
| RQ6 | E20–E26 | T3, T6, T7, F9, F14 | `agg_f2-*`, `f5c_robust_*`, `f5c_bl_*` | `*-xv-f-srand-{x*,leaky,m1,nh,np}-s*`, `*-f-srunsplit-*`, `*-bl-*` |
| RQ7 | E27–E29 | T9, F13, F15, extra | `f5c_e28_cost_summary.json`, `f5c_f5_*` (E27, E29) | `explain*`, `cost`, `cluster-2` |

Last aggregation dir: `runs/2026-12-09-1411-f5-agg-c` (F8; the same values as `2026-12-08-1901-f5-agg-c`, with the F8 baseline runs). Paper items: `nix-shell nix/paper.nix --run 'python -I src/full/paper/make_all.py'` on the GPU server (output dir `$W/paper-out/<date>`, copied to `paper/`).

## Limits and threats to validity

1. One benign source. iotfw is the only benign corpus. Link type alone gives AUROC 0.98, libc alone 0.88. The matched test set and M1 control these cues. Other corpus cues can stay: a corpus-id probe gets AUROC 0.99.
2. No benign traffic. D-ps uses a pcap-only threshold on static units. We make no claim of traffic-only detection.
3. Labels. AVClass labels are noisy. Gafgyt dominates the paired set and mirai the iotmal set. Tsunami has 12–18 test units, so its per-class values have a large variance.
4. Time. The first-seen dates have bulk peaks (2017-12, 2018-01). Two months dominate the S-time test. The family values drop strongly over time (RQ5).
5. Retrieval is moderate when the C2 strings are masked. C2 identity is a large share of the cross-view signal (leaky R 0.64).
6. Single runs. LOAO, the group drops, the training-size runs and the run split have one seed. Read their differences with care.
7. Cost values come from a shared host (load 8–26 of 96 cores). The CPU values are upper bounds.
8. Model choice. The downstream model is chosen on val. The encoder recipe was fixed in the sample phase. No choice used the S-rand test set. `f1_main.md` and `f2_ablations.md` give best-on-test cells; the paper uses the val-chosen cells.
9. The iotobf corpus differs from the training malware also without obfuscation (recall 0.66 for the builds without a pass). The obfuscation effect is not separable from this corpus shift.
10. The early-detection texts were never seen in training (no cut augmentation). E8 is a lower bound for the method.
11. Adaptive attacker (E31). Feasible static edits by a white-box attacker evade D-ss for 56–74 % of the detected
    malware at 256 added tokens, and most of it transfers to other seeds. The injection mitigation does not fix
    this. E31 checks the attack in problem space only for the S3/S4 additions (objcopy); the header edits of A3 are
    not repeated on binaries. E30 has no time axis for iotfw (S-rand v2 parts in every cut).
12. Defences (E32). The recommended defence D1g is not provably robust; its search-free bound allows up to 10 % /
    17 % evasion. The provable defence D1 costs about 0.16 F1. The defences are fit and tested on S-rand v2 only.

## Limits (no new runs for them)

1. E8: the training used no cut-traffic augmentations, so the early-detection values are a lower bound.
2. E29: in-the-wild linking needs a campaign definition that does not need the masked C2 strings (for example, shared static code).
3. E10 vendor and OpenWrt time holdouts fit only the downstream model; the encoder saw these iotfw units in its training. A holdout with encoder retraining was not run.

Closed in F8 (`f8_close.md`): E19 U2(c) YARA, E10 vendor holdout and OpenWrt release-series time split, E12 LOFO tsunami s0 open-set pass, the release bundle v2 (`release.py`, `recompute.py` on the release copy).

## Add-on: E30 time drift, E31 adaptive attacker

Two new experiments address the two weak points that a security venue checks (details in `docs/full/e30_drift.md`,
`docs/full/e31_adaptive.md`, `docs/full/threat_model.md`).

- **E30 time drift (TESSERACT).** S-time shows that detection stays but family and retrieval fall over time. E30
  tests whether retraining recovers them. Quarterly windows of the paired VT-known binaries, fixed before training
  (`docs/full/e30_windows.json`: windows w0–w7, 6 training cuts 2017-03 .. 2018-06; the 2017-12 cut equals the old
  S-time split). Four strategies, 3 seeds: T0 no retrain, T1 head-only refit, T2 incremental fine-tune
  (`train_xv.py --init-adapter`), T3 full retrain. AUT (area under time) per metric (D-ss recall@1%FPR, F-ss, F-ps,
  F-pp, R). Code: `src/full/drift/` (windows, reembed, evalwin, agg). Output: `docs/full/full/e30.json`, T10, F16.
- **E31 white-box adaptive attacker.** An attacker who knows the encoder, the LoRA weights and the D-ss head makes
  only feasible edits. Static attacks A1 (add benign strings/symbols/imports), A2 (+ padding), A3 (+ header edits
  and strip), A0 (token HotFlip, reference), Ar (random baseline); network A4 (dummy flows). Goals: G1 evade D-ss, G2
  wrong family, G3 break the cross-view link. The single-text scorer (`src/full/adv/score1.py`) reproduces the
  stored embeddings (cosine 0.99999) and D-ss predictions. A problem-space check edits copies of binaries with
  `objcopy` and re-extracts the atoms. One mitigation retrains S-rand v2 with benign-item injection
  (`xv_views.py --inject`). Code: `src/full/adv/`. Output: `docs/full/full/e31.json`, T11, F17.

Both experiments run on the GPU server with the F1–F3 recipe unchanged, each run in a new dir, old runs untouched.

**E30 results (AUT over the 6 test windows, mean over 3 seeds, 95 % group-bootstrap CI; T10, F16,
`docs/full/full/e30.json`).** Detection does not drift: D-ss recall at 1 % FPR stays near 0.99 for all strategies.
Family and retrieval do drift and retraining recovers them: no retrain (T0) F-ss 0.215 [0.200, 0.233], F-pp 0.055,
R 0.058; full retrain (T3) F-ss 0.424 [0.406, 0.442], F-pp 0.202, R 0.100. A head-only refit of the gallery and
the LR (T1) gives part of the gain (F-ss 0.350, F-pp 0.213); the encoder update adds 0.06–0.07 F-ss and most of
the retrieval gain. Incremental fine-tune (T2) is close to full retrain (F-ss 0.408, R 0.095; the CIs overlap) at
about 40 % of the GPU time. GPU time: T1 5.5, T2 36.9, T3 95.2 GPU-h. (A first aggregate counted T1 at the first cut
as missing and overstated T1; corrected in `e30_drift.md`.)

**E31 results (3 seeds, about 118 detected targets per seed; T11, F17, `docs/full/full/e31.json`).** The budget
is the number of tokens added. A white-box attacker with feasible edits evades D-ss often: A1 (add benign
strings/symbols/imports, exact greedy) 0.31 at 16 tokens and 0.56 at 256 tokens; A3 (A1 + strip + benign header
values) 0.74 at 256 tokens. Random benign items (Ar) reach 0.04 at 16 and 0.45 at 256 tokens, so the adaptive gain
is large at small budgets (median tokens to success 15 vs 59). The token HotFlip A0 (0.33 at 256) is weaker than
the item attacks, so it is not an upper bound. Family flip (G2) is harder: 0.29 (A1), 0.41 (A3); the network
attack A4 flips the F-ps family for 22 % of the runs with 50 dummy flows (random flows 12 %). Black-box transfer
to the other seeds keeps most of the evasion (A1 0.45, A3 0.53). Problem space: the injected strings and symbols
are found again in edited binary copies (1.00 / 0.97); the D-ss decision of the real edit equals the atom-level
decision for all 89 binaries; the score is equal for 82 %, and the rest is a side effect of the added bytes on
SB3.shape and S3.credential. Mitigation (training with benign-item injection and padding) keeps the clean
metrics, removes the padding attack (A2 0.48 → 0.08), but helps little against the targeted attacks (A1 0.51,
A3 0.66 at 256 tokens; the attacker needs about 2.5x more tokens). Static detection is therefore not robust to an
adaptive attacker who knows the model; this is a stated limit.

**E32 defences (3 seeds; T12, T11, F17, `docs/full/e31_adaptive.md` §6).** The attacker knows the defence and
re-scores every edit through it. D1g (one embedding per atom group, unit score = max over the groups) is the
best defence: clean F1 0.993, FPR on iotfw 0.010 (D-ss: 0.999, 0.001), and the ASR at 256 added tokens falls from
0.56 to 0.02 (A1) and from 0.74 to 0.06 (A3), also with a D1g-specific candidate search; a search-free bound
limits any add-only attacker to 10 % of the detected malware (17 % with strip and header edits). D1 (a monotone
item detector: adding items cannot lower its score, 6 400 checks, 0 violations) gives ASR 0 for add-only attacks
and 0.025 for A3, but costs clean F1 (0.835, FPR 0.076). Robust rendering D2 alone makes the attack easier (A3
0.84); a cheap OR of D1 (at 1 % FPR) with D-ss or D2 keeps the clean metrics and removes a quarter to a third of
the evasions. The defended decisions hold in problem space (89/89 edited binary copies agree for every defence).
