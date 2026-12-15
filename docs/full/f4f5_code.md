# F4 and F5 code: tools, commands, tests, first baseline numbers

Date: 2026-12-05. Work dir: `W=$WORK`. Code: `$W/code` (a copy of this repository).
CPU env: `nix-shell nix/cpu.nix` (now with xgboost, umap-learn and all-target binutils).
GPU env: `export WORK=$W; source scripts/env.sh; export HF_HOME=$FEAS/hf`, then `$PY -I ...`.
The GPU python has no pyelftools. Make texts and features in the CPU env.

All 8 GPUs ran the F1/F2 training queue during this work. No GPU job of this stage ran. The GPU parts were tested on the CPU with small data.
Test model: `runs/2026-12-05-2119-xv-f-srand-dry` (6 training steps, full f-srand units). Its numbers only show that the tools work.

## 1. Tools

| tool | experiment | status |
|---|---|---|
| `src/full/xembed.py` | F1 inference: iotfw pool, extra sets, robust variants | tested (CPU); full passes wait for the F1 models and a GPU |
| `src/full/xeval.py` (new flags) | E11, E12, E13, E14, E17 LOAO | tested on the dry run; old outputs identical |
| `src/full/xv_views_runsplit.py` | E21 S-runsplit views | full views built |
| `src/full/baselines/` | E24, E25 | CPU baselines running; MalConv waits for a GPU |
| `src/full/robust/` | E8, E23 | variant atom caches built; embeddings wait for the F1 models |
| `src/full/explain/attrib.py` | E27 | tested (CPU, 2 samples) |
| `src/full/cost.py` | E28 | tested (CPU); GPU mode waits |
| `src/full/cluster.py` | E5, E6, E29 | tested on the dry run |

## 2. xembed.py (embed a unit list with a run)

Commands:
1. CPU env: `python -I src/full/xembed.py prep <run> --units data/full/extra/iotfw_pool.json [--views static,network] [--cache data/full/atoms_full] [--jobs 32] [--check]`
2. GPU env: `CUDA_VISIBLE_DEVICES=<free> $PY -I src/full/xembed.py embed <run>/xembed-<name> [--run <other run>] [--check]`
3. Sub list: `python -I src/full/xembed.py sublist data/full/set_srand.json --corpus msrc --parts val,test --out data/full/extra/msrc_evalparts_srand.json`

Inputs:
- A unit set or extra list (`{part: {corpus: [ids]}}`), or a direct list `{"static": [...], "network": [...], "meta": {...}}` with its own atom cache (`--cache`).
- The run config gives the spec, the prefix set, `max_len` and the pool. The tool loads the LoRA adapter with PEFT (fp32 LoRA, as in `train_xv.py`).

Outputs: `<run>/xembed-<name>/` with `units.jsonl` (metadata from `manifest.csv`), `texts.jsonl.gz`, `missing.json`, then `emb_static.npy`, `ids_static.json`, `emb_net.npy`, `ids_net.json`, `ntok_*.json`, `done.json`.
With `--run <other run>`, the output goes to `<prep dir>/emb-<run name>/` (with a copy of `units.jsonl`). One prep dir thus serves all seeds of the same spec.

Test (dry run):
- Texts: 400 of 400 static and 400 of 400 network texts are equal to the views base texts.
- Embeddings (CPU fp32): cosine to the run's own embeddings min 0.999999 on 50 static and 50 network units.
- CPU speed: 0.8–1.3 static units/s with 16–24 threads. Embed the 117 206 iotfw pool units on a GPU.
- Made: `data/full/extra/msrc_evalparts_{srand,scamp}.json` (420 msrc val + test units each; the views keep msrc in train only).

## 3. xeval.py additions

The new tasks are off by default. Without the new flags, the output does not change.
Check: a rerun on `runs/2026-12-03-1550-xv-v3s-jina-s0` (`xeval-9`) gives `metrics.json`, `table.csv` and `preds.jsonl.gz` identical to `xeval-8`. `xcmp.py`: identical, 2 168 common values, 0 differences.

| flag | experiment | method |
|---|---|---|
| `--loao <isa>` | E17 | A second pass with the test malware (static and runs) of the left-out ISA only. Fit, cal and test iotfw stay. Output: key `loao` in `metrics.json`, `LOAO:` rows in `table.csv`, `preds_loao.jsonl.gz`. |
| `--pool <xembed dir>` | E11 | Negatives: the iotfw pool minus the train and val units of the run. Positives: the test malware. Per model: AUROC, TPR at FPR 1 %, 0.1 %, 0.01 %; TPR, FPR, precision and F1 at prevalence 1 % and 0.1 % for the cal threshold and the pool thresholds with FPR 1e-3 and 1e-4; AP at each prevalence. |
| `--open-set [--open-extra <dir>] [--left-out f]` | E12 | Score = 1 − max cosine to the known-family prototypes (`proto`) or 1 − mean cosine to the 10 nearest fit units (`k10`). Unknown groups: hajime, the LOFO family, other, msrc raw families (pnscan, redmenshen, lightaidra, standalone). AUROC and AUPR per group and view. |
| `--fewshot` | E13 | 1, 5, 10, 50 shots per family (fam3), 10 draws; k1, cproto, lr; F-ss, F-pp, F-sp, F-ps. Mean, SD, and the shot ids per draw. |
| `--vt-bins` | E14 | TPR of the test malware per VT engine-count bin (0–4, 5–9, 10–19, …, 50+, vt_unknown) at the D-ss cal threshold and at the D-ps proto-q100 threshold. |
| `--only` | – | Runs only the additions (E14 also runs D-ss and D-ps). |

Command example (after the F1 runs):
`python -I src/full/xeval.py <run> --only --pool <run>/xembed-iotfw_pool --open-set --open-extra <run>/xembed-msrc_evalparts_srand --fewshot --vt-bins`

Test (dry run, `xeval` dir of the dry run, with a 600-unit pool sample): all four additions run in 45 min (most time in D-ss). Example values (6-step model): E11 lr AUROC 0.9997, precision at 1 % prevalence 0.63; E13 F-pp lr 0.45 (1 shot) to 0.73 (50 shots).
LOAO test: see §11.

Also: `git_hash()` in `xeval.py` and `xembed.py` now falls back to `code/GIT_COMMIT` when `git rev-parse` gives no commit hash (on the GPU server it gave "HEAD").

## 4. xv_views_runsplit.py (E21)

Command (CPU env): `STUDY_ATOMS=$W/data/full/atoms_full python -I src/full/xv_views_runsplit.py --spec docs/full/spec_v1.json --dsmall $W/data/full/set_srunsplit.json --train-only msrc --name f-srunsplit`

Method:
1. Each run gets the part of the set key `paired_run` (runs at random, not by binary).
2. A paired binary gets one static copy per part that holds one of its runs. The unit id is `<sha256>#<part>`. The texts of the copies are the same.
3. The run positives are computed again on the new train runs.
4. The text, augmentation and hash code is the `xv_views.py` worker code.

Output: the `xv_views.py` layout. `split.json` also lists the binaries with copies in more than one part.
Use `xeval.py --no-l3` on these runs (L3 reads the feature files by the real sha256).

Result: `runs/2026-12-05-2210-xv-views-f-srunsplit` (268 s). Static 53 156 units, runs 14 972. Binaries with copies: 8 644 in one part, 2 021 in two parts, 3 in three parts (2 024 leaky binaries).
Test: `train_xv.Views` loads the views. `make_batch` gives full batches, and all sp binaries are `#train` copies. A GPU dry run was not done (no free GPU).

## 5. baselines/ (E24, E25)

Feature caches: `$W/data/full/baselines/`. Runs: `$W/runs/<ts>-bl-<name>/` (config with git commit, seed, views, sha256 of `split.json` and caches; `metrics.json`, `table.csv`, `preds.jsonl.gz`, `log.txt`). Logs: `$W/logs/f45/`.

### static_feats.py
- Command: `python -I src/full/baselines/static_feats.py --views <views srand> <views scamp> --jobs 40 --bytes 131072 --out static_hc`
- Input: the bytes of each binary from its zip member, and the P1 static JSON. The tool does not execute a binary.
- Features (3 449 columns): ELF header, sections and segments, symbols, 256-bin byte histogram, 16 × 16 byte-entropy histogram, string statistics and hashed string tokens, capstone mnemonic 1-grams and 2-grams (hashed), packer fields. 37 columns `*.tool.*` (link type, interpreter, stripped, section header table, size, DT_NEEDED); `--drop tool` removes them.
- Output: `static_hc.npz` (ids, X, names), `static_hc.json`, and `static_hc_bytes.npy` (first 128 KiB per binary, the MalConv input).
- Test: 300 units in 7 s. Full: 65 499 units (f-srand ∪ f-scamp) in 236 s, 0 errors.

### net_feats.py
- Command: `python -I src/full/baselines/net_feats.py --views <views srand> <views scamp> --jobs 24 --out net_flow`
- Input: the P1 network JSON and the row store (kept packets only). No IP or domain value is a feature.
- Features (471 columns): P1 counts, packets and bytes per direction, length histograms, inter-arrival quantiles, TCP flag shares, remote port shares (23, 2323 and other known ports), flow quantiles, outbound payload byte histogram.
- Packet tensor `net_flow_pkt.npy`: uint16 [runs, 16 flows, 160] (16-byte header, 96 outbound and 48 inbound payload bytes; 256 = padding).
- Test: 300 runs in 22 s. Full: 14 972 runs in 146 s, 0 errors.

### trees.py
- Command: `python -I src/full/baselines/trees.py --views <views> --name f-srand-trees-notool-s0 --seed 0 --drop tool [--eval-on val] [--models lgbm,xgb,rf]`
- Parts and tasks as in xeval (xeval functions): D-ss, D-ss-paired, F-ss, F-ss-paired, F-pp (fam5, fam3, fam2). The seed sets `random_state`.
- Test: 4 000 units in 247 s. A full run takes 15–40 min with 16 threads.

### cca.py
- Command: `python -I src/full/baselines/cca.py --views <views> --name f-srand-cca-hc-s0 --source hc|emb:<run> --drop tool --seed 0`, then `python -I src/full/xeval.py <cca run>`.
- `hc`: handcrafted static × flow features (z-scored on the train pairs). `emb:<run>`: the embeddings of any train_xv run; "frozen jina + CCA" uses the X0 `--frozen` run.
- Fit: `stage2_eval.cca_fit` on the train pairs; pdim and k from an inner 80/20 split of the binaries, as in `stage3_cca.py`.
- Output: a run dir in the train_xv layout, so xeval gives all tasks, R, and the L3 string match.
- Test: `emb:` on the dry run (inner MRR 0.163); `hc` on f-srand (inner MRR 0.148, 2 983 train pairs).

### cnn.py (GPU env)
- Command: `CUDA_VISIBLE_DEVICES=<free> $PY -I src/full/baselines/cnn.py --views <views> --name f-srand-malconv-s0 --model malconv|pktcnn --seed 0 --epochs 6 [--cpu]`
- malconv: gated conv (width 512, stride 512) + global max pool; D-ss, D-ss-paired, F-ss.
- pktcnn: one conv per flow, mean and max over the flows; F-pp.
- Training: Adam; the epoch with the best loss on a 10 % stop set of the fit part (hash of nd_group, else unit id).
- Test (CPU): malconv 1 500 units, 1 epoch, D-ss F1 0.94; pktcnn 3 000 units, 2 epochs, 7 s.

### agg.py, run_cpu.sh, run_gpu.sh
- `agg.py '<runs glob>' ...`: mean, SD and n over the seeds (newest run per name; the newest `xeval*` dir for CCA runs).
- `run_cpu.sh`: CPU queue, 3 jobs with 16 threads each (trees without tool columns, handcrafted CCA + xeval, trees with all columns; 5 seeds × 2 splits).
- `run_gpu.sh` (`GPU=<free>`): MalConv, 5 seeds × 2 splits (about 1 GB GPU memory).

### Numbers so far (test part, 2026-12-06 01:15)

Summary command: `python -I src/full/baselines/agg.py "$W/runs/*-bl-f-srand-trees-notool-s*" ...` (mean ± SD over seeds, n = finished seeds).

Trees without the tool columns:

| split | metric | lgbm | xgb | rf |
|---|---|---|---|---|
| f-srand (n 5) | D-ss F1 | 0.9968 ± 0.0008 | 0.9963 ± 0.0001 | 0.9949 ± 0.0004 |
| | D-ss AUROC | 1.0000 | 0.9999 | 0.9999 |
| | D-ss TPR@1%FPR | 1.0000 | 0.9989 ± 0.0011 | 0.9965 ± 0.0006 |
| | F-ss macro-F1 | 0.822 ± 0.004 | 0.816 ± 0.003 | 0.803 ± 0.007 |
| | F-pp macro-F1 | 0.947 ± 0.005 | 0.946 ± 0.004 | 0.947 ± 0.008 |
| f-scamp (n 4) | D-ss F1 | 0.9968 ± 0.0005 | 0.9967 ± 0.0003 | 0.9941 ± 0.0005 |
| | D-ss AUROC | 1.0000 | 1.0000 | 0.9998 |
| | F-ss macro-F1 | 0.831 ± 0.005 | 0.797 ± 0.028 | 0.745 ± 0.022 |
| | F-pp macro-F1 | 0.911 ± 0.009 | 0.933 ± 0.002 | 0.919 ± 0.013 |

Packet CNN, F-pp macro-F1 (5 seeds, CPU): f-srand 0.894 ± 0.008; f-scamp 0.952 ± 0.027.

Handcrafted static × flow CCA, then xeval (n 3 per split so far; SD 0: the CCA fit does not use the seed):

| metric | f-srand | f-scamp |
|---|---|---|
| R s→p MRR, same-ISA / full gallery | 0.187 / 0.123 | – |
| R p→s MRR, same-ISA / full gallery | 0.213 / 0.126 | 0.179 / 0.073 |
| L3 s→p MRR, same-ISA / full gallery | 0.724 / 0.663 | – |
| L3 p→s MRR, same-ISA / full gallery | 0.640 / 0.561 | 0.442 / 0.312 |
| D-ss AUROC (lgbm) | 0.997 | 0.997 |
| F-ss / F-pp / F-sp / F-ps macro-F1 (lr) | 0.722 / 0.870 / 0.804 / 0.630 | 0.735 / 0.935 / 0.954 / 0.410 |

The CPU queue (`$W/logs/f45/bl_cpu.log`) still runs: the last tree and CCA seeds, then trees with all columns.

Notes:
1. The handcrafted static detection is almost perfect also without the tool columns. Corpus differences stay in the bytes, strings and sections. Report this next to the H0 shortcut floors (`f0_data.md` §5).
2. L3 uses raw IPs, domains and ports with no masks. It is a C2-leak upper bound, not a fair baseline.
3. Trees and CNNs have no shared space. D-sp, D-ps, F-sp, F-ps and R do not apply to them; `cca.py` gives these tasks.

## 6. robust/ (E8, E23)

### netvar.py
- Command (CPU env): `python -I src/full/robust/netvar.py build --views runs/<views dir> [--parts test] [--variants ...] [--source store|pcap] [--seed 0] [--jobs 28]`. Check: `netvar.py check --views runs/<views dir> --n 40`.
- Variants: `base`; E8 cuts n1, n3, n5, n10, n20 (first N kept packets) and t5, t10, t30, t60 (first T s); E23 edits drop0.1/0.3/0.5, noise0.1/0.5/1, pad64/256/1024, frag2/4, jitter0.5/2/10, dummy1/5/20 (the `rows.py` edits, netx.py RNG rule).
- With `--source pcap`, the tool copies the pcap from the v2 zip into `tmp/robust`, parses the copy with tshark (offline), and deletes it.
- Atoms: N2.raw, N2.masked, N3.mix (`atoms.network_atoms`).
- Output: `runs/<ts>-robust-net-<name>/` with `cache/network.jsonl.gz` (unit `<stem>@<variant>`), `units.json` (xembed direct list), `status.csv`, `done.json`.
- Test: row-store atoms equal pcap-copy atoms for all 9 tested variants (10 runs f-srand, 40 runs f-scamp). `base` atoms equal `atoms_full` on 40 of 40 runs.

### statvar.py
- Command (CPU env): `python -I src/full/robust/statvar.py build --views runs/<views dir> [--corpora paired,iotmal,msrc,iotfw] [--variants base,strip,strip_rc] [--jobs 30]`
- Method: copy of the zip member into `tmp/robust` (mode 0600), `strip --strip-all` on the copy (`strip_rc` also removes .comment and .note*), then `extract_static.extract_bytes`, `atoms.s9_bytes` and `bridge.analyse`. The tool never runs a sample.
- Output: `runs/<ts>-robust-static-<name>/` with `cache/static.jsonl.gz` (unit `<sha256>@<variant>`), `units.json`, `status.csv`, `done.json`.
- Test: `base` atoms equal `atoms_full` for 7 564 of 7 564 units (f-srand) and 7 312 of 7 312 (f-scamp).

### lists.py
- Command: `python -I src/full/robust/lists.py` → `runs/<ts>-robust-lists/` with `iotmalx_pairs.json` (packed → unpacked sha256, 49 522 pairs) and `obf_groups.json` (corpus|variant|isa|opt → {pass: [sha]}).
- mollvm: 845 groups, all with a `none` member (175 reference pairs per pass). iotobf: 1 085 groups, only 255 with a `none` member (xollvm only).

### score.py
- Command: `python -I src/full/robust/score.py net|static|pairs|obf <run> <xembed dir> [--pairs ...] [--groups ...]`
- The fit part of the run trains the downstream models (LR detection with the cal max-F1 threshold; fam3 kNN k 10).
- net: R s→p and p→s, F-sp, F-pp and the cosine to the run embedding per variant. static: AUROC, recall and FPR at the cal threshold, F-ss, cosine to the original (all units and changed units). pairs: packed/unpacked cosine, recall per half, family agreement. obf: recall, family accuracy, cosine to the `none` member per pass.
- Output: `<xembed dir>/score-<kind>/` with `metrics.json`, `preds.jsonl.gz`, `config.json`.
- Test: all four kinds run on the dry-run model; `base` cosine to the run embeddings 0.999999.

### Outputs made

| dir (`runs/`) | content |
|---|---|
| `2026-12-05-2211-robust-net-f-srand` | 2 835 test runs × 27 variants = 76 545 units, all ok (577 s) |
| `2026-12-05-2221-robust-net-f-scamp` | 1 838 × 27 = 49 626 units, all ok |
| `2026-12-05-2232-robust-static-f-srand` | 20 882 units: base 7 564; strip 6 659 ok, 905 failed |
| `2026-12-05-2235-robust-static-f-scamp` | 20 494 units: base 7 312; strip 6 591 ok, 721 failed |
| `2026-12-05-2211-robust-lists` | iotmalx pairs, OLLVM groups |

The xembed prep dirs (texts) of these four caches are under `runs/2026-12-05-2119-xv-f-srand-dry/xembed-robust-{net,static}-f-{srand,scamp}`. Embed them with `--run <main run>`.

Limits:
1. `strip` refuses 894 of the 1 717 f-srand paired test binaries ("file format not recognized" 818, "section extending past end of file" 76). These binaries have malformed ELF headers. The E23 strip numbers cover only the files that strip can read.
2. The packed and unpacked halves of an iotmalx pair have the same SB atoms (`--pair-unpacked`). The packing test compares S1/S3/S4 only.

## 7. explain/attrib.py (E27)

Commands:
1. CPU env: `python -I src/full/explain/attrib.py prep <run> [--n 200]`
2. GPU env: `$PY -I src/full/explain/attrib.py run <run>/explain[-k] [--ig-steps 32] [--window 8] [--topk 20]`

Method:
- Samples: test paired binaries with an active run, stratified by family (fam3).
- Texts: the base text, the base text minus one atom group, the base text minus one atom.
- Targets: `partner` (the run's embedding of the other view) and `proto` (the family mean of the fit static embeddings).
- Token occlusion: delete one window of tokens at a time.
- Integrated gradients: on the input embeddings, baseline = pad embedding, prefix fixed; the completeness error is reported.
- Signature check: the word around each top token is compared with telnet ports 23/2323, attack commands, scanner strings, default credentials, and Mirai/Gafgyt/Tsunami source function names. Output: the share of top tokens that match, next to the base rate.

Output: `run_config.json`, `occlusion.jsonl`, `tokens.jsonl.gz`, `summary.json`.
Test (dry run, CPU, 2 samples, 4 IG steps): runs from start to end. Median IG completeness error 0.45 with 4 steps; use 32 steps or more.

## 8. cost.py (E28)

Command (GPU env): `$PY -I src/full/cost.py <run> [--modes gpu,cpu,cpu4,int8,int8x4,int8a,int8ax4] [--n-gpu 512] [--n-cpu 64] [--n-lat 32] [--cpu-threads 32]`

Method:
- Each mode runs in its own subprocess (separate peak RSS). The 4-core modes use `sched_setaffinity` and 4 threads.
- `int8`: `quantize_dynamic` on all Linear layers of the merged model. `int8a`: attention projections only.
- Outputs: latency at batch size 1 (median, p90), batched throughput, peak GPU memory, peak RSS, model size, int8-vs-fp32 cosine, P1 feature times.

Test (dry run, CPU, small n, busy host):
- int8 on all Linear layers: cosine 0.78–0.82 to fp32 (too much loss). int8a: 0.994.
- Sizes: base 494 M parameters, LoRA 8.8 M parameters, adapter file 35 MB, int8 state dict 903 MB.
- Feature cost per sample (median): static extraction 67 ms, bridge 38 ms, network extraction 217 ms.
- The CPU latencies (240–540 ms per static text) are not final: the host was loaded. Measure again on an idle host.

## 9. cluster.py (E5, E6, E29)

Command (CPU env): `python -I src/full/cluster.py <run> [--src frozen=<X0 run>] [--src handcrafted=<npz>] [--msrc <xembed dir>] [--unseen <xembed dir>] [--part test]`

Method (per source and view; static = test malware, network = active test runs):
- UMAP 2-D coordinates (cosine, seed 0); static adds an iotfw sample of the same size.
- Silhouette (cosine), DBI, leave-one-out 1-NN and 5-NN accuracy for family (fam3) and campaign (≥ 5 members).
- HDBSCAN (min cluster size 10) and agglomerative (average, cosine, k = classes): ARI and NMI vs family and campaign.
- Family centroid cosine matrix; C2 matrix (Jaccard of the campaign sets between families).
- Static vs network agreement: ARI/NMI of the two agglomerative clusterings of the paired binaries and their first active run; same-campaign 1-NN share per view and for both views.
- msrc variant 1-NN: query = msrc val + test units, gallery = all msrc units (same ISA and opt excluded).
- E29: each iotmal unseen unit → nearest known-campaign centroid (paired static units); link threshold = precision ≥ 0.9 on the part's paired binaries (optimistic: those units are in the centroids); cosine histograms.

Output: `<run>/cluster[-k]/` with `metrics.json`, `umap_<src>_<view>.npy` + ids, `famsim_*.json`, `c2_matrix.json`, `e29_links.jsonl.gz`, `e29_hist.json`.
Handcrafted source: an `.npz` with `X_static` + `ids_static` (and `X_net` + `ids_net`) or `X` + `ids`. The features are standardized and L2-normalized. The baseline caches (`static_hc.npz`) use `X` + `ids`.

Test (dry run, `cluster-2`, 103 s): all parts run. msrc variant 1-NN 0.938 (420 queries); E29 on a 600-unit stand-in pool linked 0 units (the 6-step model has campaign top-1 accuracy 0.57, below the precision rule).

## 10. Work that waits for the F1 runs (f-srand-jv3-s*, f-scamp-jv3-s*) and a free GPU

R = a main run; P = its prep dir. One prep dir per spec serves all seeds (`embed P --run R`).
1. Prep once (CPU env), for each list: `xembed.py prep R --units data/full/extra/<list>.json` with `iotfw_pool`, `iotmal_unseen`, `iotmal_seen_2122`, `mollvm`, `iotobf`, `iotmalx_pairs`, `msrc_evalparts_srand` (and `_scamp` with an f-scamp run).
2. Embed (GPU env) for each S-rand seed: `xembed.py embed P --run R`. Also embed the robust prep dirs (§6).
3. xeval per run: `xeval.py R --eval-on val`, then the test pass, then `xeval.py R --only --pool <iotfw_pool emb> --open-set --open-extra <msrc emb> --fewshot --vt-bins`.
4. LOAO runs (F3): `xeval.py <loao run> --loao <isa>`.
5. Robust: `robust/score.py net|static|pairs|obf R <emb dir>`.
6. E27: `attrib.py prep R --n 200`, then `attrib.py run R/explain --ig-steps 32` (GPU).
7. E28: `cost.py R` (all modes) on one GPU and an idle host.
8. E5/E6/E29: `cluster.py R --src frozen=<X0 run> --src handcrafted=$W/data/full/baselines/static_hc.npz --msrc <msrc emb> --unseen <iotmal_unseen emb>`.
9. Baselines: MalConv (`GPU=<free> bash src/full/baselines/run_gpu.sh`), frozen jina + CCA (`cca.py --source emb:<X0 run>` + xeval), E21 training on `runs/2026-12-05-2210-xv-views-f-srunsplit`.

## 11. LOAO test

Command: `python -I src/full/xeval.py <dry run> --no-xfit --no-l3 --label-sets fam5 --loao ppc` (`xeval-3`, 48 min).
Result: the LOAO pass runs. `table.csv` has 205 `LOAO:` rows. Example values (6-step model, ppc): R s→p MRR 0.296, p→s 0.332; F-ss lr macro-F1 0.872.
Fix found by the test: when a label set has fewer than 2 fit classes after the merge rule (ppc: few test units per family), the family task is skipped and listed under the metrics key `skipped`. The first LOAO test (`xeval-2`) stopped with a LogisticRegression error for this reason and has no metrics.
