# F7 reproducibility and release

Date: 2026-12-09. Work dir: `W=$WORK`.
Tools: `src/full/recompute.py`, `src/full/xcmp.py --pair`, `src/full/release.py`. Release texts of that bundle: not kept here. The texts of the public release are `README.md`, `REPRODUCE.md`, `LICENSE` and `NOTICE` at the root of this repository.
Logs: `$W/logs/f7/` (`recompute.log`, `rerun.log`, `rerun_eval.log`, `rerun_compare.json`, `release_tar.log`).

Result:
1. The metrics computed again from the saved embeddings are identical to the stored metrics (all main runs, one or more runs per other group). The only differences have known causes (§1).
2. The end-to-end rerun of `f-srand-jv3-s0` is not bit-identical (GPU nondeterminism). The test values stay within the seed spread (§2).
3. The release bundle is 50.2 GB in 5 972 files. `sha256sum -c` passes (§3).

## 1. Recompute from the raw outputs

Command (CPU env, at most 6 jobs at once, 8 pinned BLAS threads per job, `CUDA_VISIBLE_DEVICES=""`):

    python -I src/full/recompute.py run --select main,sample --jobs 6 --min-mem-gb 24

Output: `runs/2026-12-08-1907-f7-recompute/` (`results.jsonl`, `summary.json`, and per job a shadow dir with links to the run files and the new tool output).
A job never writes into a run dir. It runs the tool with the stored args (`config.json` of the pass) on a shadow dir, then compares the two `metrics.json` files (`xcmp.compare`, every common leaf) and the sha256 of the decompressed `preds*.jsonl.gz`.

Selection: every pass of the 10 main runs (`f-srand-jv3-s0..4`, `f-scamp-jv3-s0..4`: `xeval` val, `xeval-2` test, `xeval-3` E12–E14, `xeval-4` E14, `xeval-5` E11, `xcross-*`, `cluster*`); the test pass of the lowest-seed run of each other group (F2 ablations, spec drops, F3 splits, LOFO tsunami, 7 LOAO runs (val pass), frac, srunsplit, CCA baselines); the baselines without embeddings from `preds.jsonl.gz`.
Total: 120 jobs, 55 runs, no failed job.

| kind | jobs | identical | values compared | values different | preds identical |
|---|---:|---:|---:|---:|---:|
| xeval | 87 | 77 | 226 824 | 755 | 87 of 87 |
| cluster | 10 | 10 | 913 | 0 | – |
| xcross | 15 | 0 | 2 160 | 15 | 15 of 15 |
| baselines from preds | 8 | 2 | 2 968 | 87 | – |

Causes of the differences:
1. xeval: all 755 values are E14 keys of `xeval-3` (10 main runs). `xeval-3` ran before the E14 VT fix (commit `601adbf`, `f5_inference.md` §1 note 2). The recomputed E14 values are identical to the stored `xeval-4` values in all 10 runs. All other xeval values and all preds files are identical.
2. xcross: the one different value per job is `_meta/seconds` (run time).
3. Baselines from preds: the family values (predictions) are identical (252 values per tree run, 28 per CNN run). The detection values come from scores rounded to 6 decimals in `preds.jsonl.gz`, so ties change the AUROC and the cal threshold. Trees: max change 1.7e-4. MalConv f-scamp: max change 0.057, because 96 % of its stored scores round to 0.0. The stored metrics come from the unrounded scores; for an exact check, run the baseline again.

Not recomputed: `explain*` (E27, model attribution), `cost*` (E28, timing), and the LOFO mirai runs (their passes were running when the job list was made; they are in the bundle).

## 2. End-to-end rerun of f-srand-jv3-s0

Command: the queue command of the original run on the same GPU (GPU 0), with a new name so that no run-group glob takes the rerun:

    CUDA_VISIBLE_DEVICES=0 $PY src/full/train_xv.py --views runs/2026-12-05-2116-xv-views-f-srand --name rerun-f-srand-jv3-s0 --seed 0 --steps 1500 --eval-every 100 --patience 5

Then `scripts/xv_pool.sh xeval <run> full` (val pass `xeval`, test pass `xeval-2`). Run dir: `runs/2026-12-08-1901-xv-rerun-f-srand-jv3-s0`. Code: commit `349f5ac` (the training code is the same as in `fb1cdf3`).

Training is not bit-identical. The loss at step 1 is identical (13.26539). At step 2 it differs in the 5th decimal (13.43391 vs 13.43387). The cause is GPU nondeterminism (cuBLAS / atomic reductions under fp16 autocast). Both runs reach step 1 500 with the best step 1 500 (best cal score 0.7101 vs 0.7087).
Embeddings: cosine original vs rerun, static median 0.986 (min 0.913), network median 0.994 (min 0.941).

Test pass (`xeval-2`), original → rerun:

| metric | original | rerun | Δ | seed SD (5 runs) |
|---|---:|---:|---:|---:|
| D-ss F1 lr / k1 / lgbm | 0.9986 / 0.9993 / 0.9990 | 0.9987 / 0.9995 / 0.9985 | ≤ 0.0006 | 0.000 |
| D-ps F1 proto-q100 | 0.99792 | 0.99792 | −0.000001 | 0.000 |
| R MRR s→p, same ISA | 0.2583 | 0.2579 | −0.0004 | 0.005 |
| R MRR p→s, same ISA | 0.2762 | 0.2797 | +0.0035 | 0.006 |
| F-ss fam3, best clf (lgbm) | 0.9456 | 0.9467 | +0.0011 | 0.009 |
| F-sp fam3, lgbm | 0.9069 | 0.9094 | +0.0025 | 0.015 |
| F-ps fam3, cproto | 0.8991 | 0.8981 | −0.0010 | 0.015 |
| F-pp fam3, lgbm | 0.9232 | 0.9146 | −0.0086 | 0.022 |
| L3 string match (no model) | 0.7244 / 0.6402 | 0.7244 / 0.6402 | 0 | – |

Over all 1 635 numeric values of the test pass: median |Δ| 0.0015, 95th percentile 0.047. The large single-model changes are in small family cells (for example F-ps mlp −0.079, F-sp mlp −0.033). Thresholds in raw distance units (`lw-q*`) are not comparable between two models.
Decision: the rerun reproduces the main values within the seed spread. Single family models with few test units can move by up to 0.09 between two runs with the same seed. Report family values as mean ± SD over seeds, not per run.

## 3. Release bundle

Commands (on the GPU server, from `$W/code`):
1. Code at the release commit: `git archive --format=tar 952b13d | ssh <gpu-server> "mkdir -p $W/release/code && tar -x -C $W/release/code"` and `code/GIT_COMMIT`.
2. `python -I src/full/release.py build`, then `manifest`, `scan`, `sums`.
3. `python -I src/full/release.py tar --part-gb 45` (tar | zstd -9 | split, then `SHA256SUMS` and `sha256sum -c`).

Paths: bundle `$W/release/`, tarball `$W/release_tar/` (`release.tar.zst.part-00`, `SHA256SUMS`, `tar_report.json`).
Files of 8 MiB or more are hard links of the run files (no extra disk space; nothing is moved). Smaller files are copies, so a later append to a log does not change the bundle.

| part | content | size |
|---|---|---:|
| `runs/` | 206 run dirs: views, all `xv-f-*` runs (adapters, `model.pt` of x7hm, embeddings, xeval, xembed, F5 passes), `bl-f-*`, `robust-*`, aggregates, `f7-recompute`, the rerun, 2 label-noise study runs | about 49 GB |
| `data/` | unit sets, extra lists, H0 sets, atom caches (text), handcrafted feature matrices, splits, `manifest.csv`, dataset sha256 | about 1.2 GB |
| `code/`, `spec/`, `logs/` | code at `952b13d` (with `nix/`, `flake.lock`, `paper/`), spec JSONs, queue and pass logs | < 0.1 GB |
| `MANIFEST.json` | 206 runs: commit, seed, config sha256, args, split sha256, views split sha256, unit set and its sha256; dataset zip sha256; base model revision | – |
| total | 5 972 files; `SHA256SUMS` lists 5 970 (not itself and not `data/build/splits/SHA256SUMS`, which has the same name: a small gap of `release.py sums`) | 50.2 GB |
| tarball | 1 part (zstd), < 50 GB | 30.4 GB |

Tarball sha256: `568c763abb21e9f7b0f754456b2a05271343fea2f0998cc5d698c9a275553f37  release.tar.zst.part-00`.
Checks: `sha256sum -c SHA256SUMS` of the part: OK. `sha256sum -c` of the bundle before and after the tar: OK. The tar lists 5 972 files, the same count as the bundle.

Left out:
1. Malware binaries, pcaps and the input zips (hashes only; `data/dataset_sha256.txt`). `release.py scan` checks every file (and the members of `.npz` / `.pt` files) for ELF, pcap, pcapng and zip magic, and for key-file names: 0 hits.
2. `data/full/baselines/static_hc_bytes.npy` (first 128 KiB of each binary) and `net_flow_pkt.npy` (packet payload bytes). The MalConv and packet-CNN baselines need them. Make them again with `static_feats.py` / `net_feats.py` from the input zips.
3. Test, smoke and dry-run dirs (`bl-test-*`, `xv-views-test-*`, `xv-views-smoke-*`, `robust-*-test`, `xv-f-srand-dry`) and failed sub dirs (`_failed*`). This rule is of the F7 bundle. The public release keeps the 3 `_failed-killed-adv-v2-*` dirs of E31 (`REPRODUCE.md` §7).
4. The base model weights (jinaai/jina-code-embeddings-0.5b, revision `4db2351` in `MANIFEST.json`).

Commit of each run: `config.json` holds `HEAD` or `HEAD-dirty` for the runs before 2026-12-06 01:14 (the GPU-server copy had no `.git`). `MANIFEST.json` then gives the commit from the sync log and the stage notes (`git_source`), which is approximate for the runs between two syncs.
`code/` is at `952b13d`. The later commits `ebb3232` (release.py relink fix) and this note are not in it.

## 4. Verify

1. In the tarball dir: `sha256sum -c SHA256SUMS`.
2. Unpack: `cat release.tar.zst.part-* | zstd -dc | tar -xf -`.
3. In `release/`: `sha256sum -c --quiet SHA256SUMS`.
4. Recompute a pass: `WORK=<dir with runs/ and data/> python -I src/full/recompute.py run --select main --jobs 2` (the configs hold absolute paths of `$W`; link `$W` to the unpacked dir).

## 5. Open points

1. LICENSE: the text (code MIT, data CC BY 4.0, adapters under the base model license) is a proposal. The authors must confirm it before the upload.
2. REPRODUCE.md §6 (paper) is a placeholder that points to `src/full/paper/make_all.py`. Complete it from `paper/shared/make_all.json` when the paper work is final.
3. If runs change after this build (for example, the LOFO mirai passes), run `release.py build`, `manifest`, `sums` and `tar --tar <new dir>` again.
