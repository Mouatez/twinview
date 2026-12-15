# F8 closing work

Date: 2026-12-09. Work dir: `W=$WORK`. Logs: `$W/logs/f8/`. Driver: `scripts/f8_jobs.sh`.
The steps follow the F8 plan (steps 1–6). No step trained an encoder. No step executed a sample.

## 1. E19 U2(c): YARA family rules

1. Rules: elastic/protections-artifacts, commit `7e5ed1dd70919e609e8a48f579406b1ba9f8fe40`, files `Linux_Trojan_{Mirai,Gafgyt,Tsunami}.yar` (98, 71 and 27 rules). License: Elastic License 2.0. The rules are not in the release. `config.json` keeps their sha256.
2. Tool: `src/full/study/yara_e19.py` in `nix/yara.nix` (pinned nixpkgs, yara-python 4.5). The tool reads each binary from the input zip into memory and scans the bytes. It writes no sample to disk.
3. Units: the 3 294 paired test binaries of S-unk (1 382 VT-known, 1 912 VT-unknown). Run dir: `runs/2026-12-09-0738-e19-yara`.

| check | value |
|---|---|
| a family rule matches: VT-known / VT-unknown | 0.386 / 0.412 |
| one-family match: VT-known / VT-unknown | 0.326 / 0.351 |
| YARA family = AVClass family (VT-known, 430 one-family matches) | 0.974 |
| kNN family = YARA family, VT-unknown (672 matches, 3 seeds) | 0.983 ± 0.006 |
| kNN family = YARA family, VT-known (451 matches, 3 seeds) | 0.970 ± 0.001 |

Result: the rules agree with AVClass on the VT-known binaries. On the VT-unknown binaries, the kNN family of the S-unk model agrees with the rule family for 98 % of the matched binaries. The rules cover about 40 % of the binaries. Most misses are mirai binaries (229 of 289 VT-known mirai have no match). New rows in T8.

## 2. E10 iotfw vendor holdout and OpenWrt time split

1. Tool: `xeval.py --vendor-holdout --pool <iotfw pool emb> --only` on the 5 `f-srand-jv3` runs (new pass `xeval-6`). No retraining of the encoder.
2. Rule: per `data/build/splits/fw-vendor-<v>.json`, the downstream fit and the cal part lose every iotfw unit of an image of vendor v. Benign test = all pool ELF only in images of vendor v. Positives = the test malware. The same rule for `fw-owrt-time.json` (OpenWrt series ≥ 23.05 held out).
3. Models: lr, mlp, lgbm (kNN on the pool is too slow; T5 uses the val-chosen D-ss model, lr).

| left out (lr, 5 seeds) | benign test ELF | D-ss AUROC | FPR at the cal threshold |
|---|---:|---:|---:|
| asus | 2 565 | 1.0000 | 0.0002 |
| avm | 11 012 | 0.9995 | 0.0014 |
| dlink | 23 179 | 1.0000 | 0.0016 |
| engenius | 15 735 | 1.0000 | 0.0007 |
| netgear | 10 979 | 1.0000 | 0.0004 |
| tplink | 11 335 | 0.9999 | 0.0010 |
| trendnet | 3 530 | 1.0000 | 0.0005 |
| zyxel | 4 646 | 1.0000 | 0.0011 |
| OpenWrt series ≥ 23.05 | 3 865 | 1.0000 | 0.0003 |

Result: a vendor or a newer OpenWrt series that the detector did not see keeps AUROC ≥ 0.9995 and FPR ≤ 0.0016. The values without the holdout (`reference` key) are almost the same. Limit: the encoder saw these iotfw units in its training. New rows in T5.

## 3. Documents, LOFO passes, paper items

1. `docs/full/f3_generalization_runs.md` is complete (sets, views, runs, passes, test table; `scripts/f3_summary.py`).
2. LOFO tsunami s0: new open-set passes `xeval-3` (val) and `xeval-4` (test). Static k10 AUROC 0.984, network k10 0.852. T5 now has 3 seeds: static 0.984 ± 0.003, network 0.864 ± 0.022.
3. LOFO mirai: the passes `xeval-4` (s0) and `xeval` (s1, s2) are in the recompute (§5). The empty `xeval`, `xeval-2` dirs of s0 stay.
4. Aggregates again: `runs/2026-12-09-1411-f5-agg-c` (`scripts/f5_agg_c.sh`). The values are the same as in `2026-12-08-1901-f5-agg-c`; only the baseline run lists changed. `F5AGG` in `src/full/paper/common.py` points to the new dir.
5. `make_all.py` again: `$W/paper-out/2026-12-09-f8`, copied to `paper/`. Changes: T5 (vendor, OpenWrt, LOFO tsunami 3 seeds), T8 (YARA). `MISSING.md` (not released) listed only T1.
6. Two generator fixes: the E10 pass (`--pool` with `--vendor-holdout`) is not an E11 pool pass (F8 failed without this fix); T5 LOAO m68k+sh4 reads the pass with both ISAs (`xeval-2`; F-ss fam3 0.783 as before).
7. `report_full.md` has the new results.

## 4. Baselines: exact scores and saved models

1. Change: `src/full/baselines/common.py` writes `scores.npz` (full-precision scores and probabilities with the unit ids) and `models/` (`*.joblib` trees, `*.pt` CNN state dicts). `recompute.py` uses `scores.npz` when it exists.
2. The old runs had no saved model. So all 40 runs ran again with the same seeds and args: trees (20, CPU), MalConv (10, GPU), packet CNN (10, CPU). New dirs: `runs/2026-12-09-*-bl-f-*`.
3. Result: all 40 runs give metrics identical to the old runs (all 727 / 175 / 43 values per run; only `seconds` differs). MalConv is deterministic here (fixed seed, same GPU type). The paper values do not change.
4. Recompute from `scores.npz`: identical for all values, also the D-ss values (F7: up to 0.057 off from the rounded scores).

## 5. Release v2 and checks

Code: commit `0022acd` in `release-v2/code` (`GIT_COMMIT`). License: MIT for code, data files and results (copyright 2026 ElMouatez Billah Karbab), `LICENSE` and `NOTICE` (base model, datasets, YARA rules, restricted part).

| part | path on the GPU server | size | sha256 |
|---|---|---:|---|
| bundle | `$W/release-v2/` | 55.0 GB, 33 961 files | `SHA256SUMS` (33 960 lines, with `data/build/splits/SHA256SUMS`) |
| tar part | `$W/release_tar_v2/release-v2.tar.zst.part-00` | 34.49 GB | `63766d8ae7b43652e30291b3bb7e897c88390cf11fd7fea7a8cec0ed75ea0ce4` |
| restricted dir | `$W/release-v2-restricted/` | 8.66 GB, 4 files | `SHA256SUMS` |
| restricted tar | `$W/release_tar_restricted/release-v2-restricted.tar.zst.part-00` | 1.44 GB | `2e4d25ca892c599cb8fe4f19d8a0192738d167d29d2b53e7d205536cd85c36c7` |

New in v2: `LICENSE` (MIT), `NOTICE`, `env/` (package lists of the cpu, paper, yara and GPU envs; driver 570.144, CUDA 12.8, torch 2.7.0+cu128, cuDNN 9.8; nix pins), `data/features/` (L3 inputs: 15 260 network files, 10 668 paired static files), the F8 runs, `MANIFEST.json` with the license and the sha256 of the restricted files, a complete `REPRODUCE.md` (one command per table and figure, recompute command and run time, GPU note).
The restricted part holds `static_hc_bytes.npy` and `net_flow_pkt.npy` (malware bytes). It stays on the GPU server. Do not publish it.

Checks:
1. `release.py scan`: 33 960 files, 0 ELF / pcap / zip / secret hits.
2. `sha256sum -c` of the bundle: OK before the tar, after the tar, and after the cleanup (`logs/f8/release_v2_final_check.log`). Both tar parts: OK. The tar lists 33 961 files (= bundle).
3. Recompute on the release copy (`WORK=$W/release-v2`, stored paths mapped to the copy): `runs/2026-12-09-0903-f8-recompute-release`. 140 jobs, 56 runs, 0 failed (about 11 h with 8–16 jobs).

| kind | jobs | identical | values | different | cause |
|---|---:|---:|---:|---:|---|
| xeval | 102 | 92 | 302 301 | 755 | E14 keys of `xeval-3` (pass before the VT fix; `xeval-4` holds the fixed values), as in F7 |
| cluster | 10 | 10 | 913 | 0 | – |
| xcross | 15 | 0 | 2 160 | 15 | `_meta/seconds` only |
| baselines from preds + `scores.npz` | 8 | 8 | 2 968 | 0 | – |
| explain (E27) | 4 | 0 | 580 | 14 | IG group shares and relerr, max 1e-6 (6-decimal values in `tokens.jsonl.gz`) |
| cost (E28 cosines) | 1 | 1 | 18 | 0 | timings are not compared (not reproducible) |

   All preds files are identical (102 of 102). The selection has every pass of the 10 main runs (also `xeval-6`, E10) and the lowest-seed test pass of every other group (LOFO mirai `xeval-4`, LOFO tsunami `xeval-2` and `xeval-4`, 7 LOAO, drops, ablations, frac, run split, S-time, S-unk, CCA, trees, MalConv, packet CNN).
4. `make_all.py` from the release (`release-v2/code`, `WORK=release-v2`): all 67 files of `paper/` are byte-identical (tables, figures, PDF, PNG, `MISSING.md`).
5. Copied to the repo: `docs/full/full/f5c_bl_f-*.json`, `paper/shared/`. The release manifest, the split hash lists and the env lists are in the dataset repository (`metadata/release-manifests/`, `metadata/splits/`, `metadata/env/`).
