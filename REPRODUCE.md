# Reproduce the paper

This file tells how to rebuild each figure, table and headline number of the paper (`paper/main.tex`).
The code is in this repository. The data is in the dataset repository <https://huggingface.co/datasets/Mouatez/twinview-iot-malware> (called `HF` below; all data paths in this file are paths in that repository).
The model weights are in <https://huggingface.co/Mouatez/twinview-lora>.
All tools come from nix. Levels 1 and 2 train no model and need no GPU. No step executes a malware sample.

## 1. What you need

| level | what it does | data (`HF` paths) | size | hardware |
|---|---|---|---|---|
| 1 | checks the headline numbers (41 claim lines: 37 printed in the paper text, 4 with no tex file) and 6 tables against their sources | none (sources are in this repository) | — | any CPU, seconds |
| 2 | rebuilds all figures and the reused tables | `figure-inputs/` (`MANIFEST.json`, `SHA256SUMS`), `expected-figures/` | 4.6 GB | CPU, about 10 min (measured at 9 min) |
| 3 | recomputes the stored metrics from the raw model outputs | `experiment-outputs/*.tar.zst`, `metadata/` | 45.7 GB + 1.2 GB | CPU, hours (see §5) |
| 4 | trains the models again | `experiment-outputs/training-views.tar.zst` (the released view texts) and `metadata/`, plus the base model; the original input zips (`metadata/inputs/SHA256SUMS`) only to rebuild the views and features, and for the CNN baselines (byte and packet tensors) | 1.9 GB + 1.2 GB | GPU (8 GB), see `docs/full_pipeline.md` |

`figure-inputs/` has the layout of the work dir (`runs/`, `data/`), so `WORK=figure-inputs` works.
It holds embeddings, predictions, metrics, logs and unit lists. It holds no binary and no pcap.

## 2. Levels 1 and 2: commands

Run each command from `paper/`. Use absolute paths for `FIGDATA` and `OUT`.

1. Check the numbers of the text and the tables against their sources:

       make check

2. Download the figure inputs and the expected outputs (`nix/hf.nix` gives the pinned `hf` command):

       nix-shell ../nix/hf.nix --run \
         "hf download Mouatez/twinview-iot-malware --repo-type dataset --include 'figure-inputs/*' --include 'expected-figures/*' --local-dir $PWD/../hfdata"

3. Check the download: `(cd ../hfdata/figure-inputs && sha256sum -c --quiet SHA256SUMS)`.
4. Rebuild all figures and the reused tables (new, empty output dir):

       make figs FIGDATA=$PWD/../hfdata/figure-inputs OUT=$PWD/../out

5. Compare the rebuild with the expected outputs:

       nix-shell ../nix/paper.nix --run "cd .. && python -I src/full/paper/figdata.py compare --got $PWD/../out \
         --exp-figs $PWD/../hfdata/expected-figures/figs --exp-figs $PWD/../hfdata/expected-figures/shared-figs \
         --exp-tables $PWD/../hfdata/expected-figures/shared-tables --names $(cat repro/items.txt) --out $PWD/../out/compare.md"

   `repro/items.txt` lists all 35 rebuilt items (30 of the first list, plus g17_confusion, g18_detection, g19_openset, g21_scaling and g22_retrieval, which came later). The expected files are the paper versions: `expected-figures/figs/` holds the paper figures, including the paper versions of f3_recall, f7_early_fewshot and f13_vtunk (Fig. 11).
6. Remake the Fig. 1 (c) data from the g14 CSVs, then build the PDF:

       make fig1 && make

   `make` builds `paper/main.pdf` again. The repository tracks this file, so git shows it as modified. That is expected.

## 3. Map of the paper items

Generators are in `src/full/paper/`. Run directory names are the names in the dataset (`runs_index.csv` gives the group of each run).

| paper item | generator | inputs (`figure-inputs/` unless marked) |
|---|---|---|
| Fig. 1 overview | `paper/figs/overview_tikz.tex`; data by `fig1_data.py` | g14 CSVs (`paper/figs/g14_umap_thumb*.csv`); example texts `paper/figs/fig1_example.json` (views run `2026-12-05-2116-xv-views-f-srand`) |
| Fig. 2 Sankey | `g09_sankey.py` | `units.jsonl` of the S-rand s0 run |
| Fig. 3 retrieval (recall@k, rank per ISA) | `g22_retrieval.py` | `xeval-2` predictions of the main runs; CCA baselines |
| Fig. 4 raincloud | `g02_raincloud.py` | embeddings of the S-rand, X0 and leaky s0–s2 runs |
| Fig. 5 UMAP | `g16_umap.py` | `cluster-2` UMAP of the S-rand s0 run; CCA baseline embeddings |
| Fig. 6 confusion, calibration | `g17_confusion.py` | `xeval-2` predictions of the main runs |
| Fig. 7 dots | `g07_dots.py` | metrics of the main and LOAO runs |
| Fig. 8 detection | `g18_detection.py` | `xeval-5` pool predictions; `E14/*` of the F5 aggregate `runs/2026-12-09-1411-f5-agg-c` |
| Fig. 9 ridgeline | `g03_ridgeline.py` | `xeval-5` pool predictions, seeds 0–2 |
| Fig. 10 open set | `g19_openset.py` | `E12/*`, `E16-*` of the F5 aggregate |
| Fig. 11 VT-unknown | `f13_tops.py` (writes `f13_vtunk`) | S-unk runs; E19 cache `paper/shared/data/e19_*.json` (this repository) |
| Fig. 12 polar | `g11_polar.py` | `explain/tokens.jsonl.gz` of the S-rand s0–s2 runs |
| Fig. 13 forest | `g01_forest.py` | metrics of the ablation and baseline runs |
| Fig. 14 correlation | `g06_corr.py` | metrics of 58 S-rand runs |
| Fig. 15 facets | `g08_facets.py` | `robust_*.json` of the F5 aggregate |
| Fig. 16 drift and training size | `g05_lines.py` | `docs/full/full/e30.json` (this repository); E18 `agg.json` |
| Fig. 17 attack success (panel d from the `g13_box.py` data) | `g15_asr.py` | `docs/full/full/e31.json` (this repository); `adv-e32-*` metrics; `adv-*` logs |
| Fig. 18 regression | `g12_regress.py` | `adv-v2-A1`, `adv-v2-A3` and `adv-e32-d1gx` logs |
| Fig. 19 scaling | `g21_scaling.py` | `emb_*.npy`, `ids_*.json` of the main runs |
| Tab. 4 main results | `make_all.py --only t03_main` → `paper/shared/tables/t3_main.md` | main runs and baselines (`xeval`, `xeval-2`) |
| Tab. 5 cases | text from `paper/shared/extra/cases.md` (4 values checked by `make check`; `extra_cases.py`, rules in `src/full/explain/attrib.py:pick_cases`) | `explain-cases-2` of the S-rand s0 run (`experiment-outputs/main-models-random-split.tar.zst`) |
| Tab. 6 ablations | `t06_ablation` | ablation runs; aggregates `docs/full/full/agg_f2-*.json` |
| Tab. 7 drift (area under time) | `t10_aut` | `docs/full/full/e30.json` |
| Tab. 8 defences | `t12_defence` | `adv-e32-*`, `def-*` outputs; `docs/full/full/e31.json` |
| Tab. 11 family | `t04_family` | `xeval-2` of the main runs |
| Tab. 12 generalization | `t05_general` and `t08_vtunk` | LOFO, LOAO, S-time, S-unk runs; `docs/full/full/f5c_f5_f-srand-jv3.json` |
| Tab. 1–3, 9, 10 | text tables of the paper | no run data (Tab. 3 counts: `t02_dataset`; Tab. 10: run configs) |
| headline numbers | `check_claims.py` | `paper/repro/claims.tsv` (46 rows: 37 numbers printed in the paper text, 4 numbers with no tex file, 5 helper rows; `make check` prints the 41 non-helper rows), `paper/repro/tables.tsv` (6 tables) |

The JSON sidecar of each figure (`paper/figs/g*.json`) names its sources, n, seeds and the plotted values.
Paths in sidecars are `$WORK/…` (the work dir or `figure-inputs/`) or `repo:…` (this repository).

## 4. Expected differences on another CPU

All files are identical except the UMAP images (g14 and/or g16), because UMAP layouts depend on the CPU. Fig. 1 (c) uses the committed g14 CSVs (`make fig1`), so the paper figure stays the same.
Known results (`HF:expected-figures/compare_second_host.md`):
1. A 32-thread Xeon host: 55 of 59 files identical. The 4 g14 thumbnail files differ.
2. The experiment host (96 cores), rerun in a new user account: 58 of 59 identical. Only `g16_umap.png` differs. Before the two fixes below, this host gave 53 of 59.

The two fixes:
1. The sources list of the g15 sidecar is sorted after the path normalization. Its order depended on the path layout.
2. `nix/paper.nix` sets `OPENBLAS_NUM_THREADS=32` and `OMP_NUM_THREADS=32`. g02 and g21 have float32 cosine ties, and their values depend on the BLAS thread count. With 32 threads they match the expected files.

Without the E19 cache, f13 and the VT-unknown table can differ at the same kind of ties. `make figs` copies the paper cache `paper/shared/data/e19_*.json`, so both are identical.

`figure-inputs/MANIFEST.json` lists the inputs per item for the first 30 items. The inputs of g17–g22 are in `figure-inputs/` too (their sidecars name them).

## 5. Level 3: recompute the metrics from the raw outputs

Run from the repository root.

1. Download the experiment outputs and the metadata (47.0 GB):

       nix-shell nix/hf.nix --run \
         "hf download Mouatez/twinview-iot-malware --repo-type dataset --include 'experiment-outputs/*' --include 'metadata/*' --local-dir <HFDIR>"

   For the passes that load a model (`xembed`, `explain`, `adv`, the baseline scoring), also download the model repository (5.5 GB):

       nix-shell nix/hf.nix --run "hf download Mouatez/twinview-lora --local-dir <MODELDIR>"

2. Check the tars: `(cd <HFDIR> && sha256sum -c --quiet --ignore-missing SHA256SUMS)`.
3. Make the work dir. The script unpacks the tars, links the metadata into the old layout, and links the tokenizer file `metadata/tokenizer/jina_tokenizer.json` to `$WORK/hf/jina_tokenizer.json`. With `MODELS=<MODELDIR>`, it also links the model files into the run dirs (`runs/<run>/adapter`, `runs/<run>/models/`, `runs/<run>/model.pt`); the dataset tars do not hold them. Without groups, it unpacks all tars:

       nix-shell -p zstd --run 'MODELS=<MODELDIR> bash release/hf_to_work.sh <HFDIR> <WORKDIR>'

   Give groups to unpack only a part. Every run needs the group `training-views`; the script adds it when you do not give it. The `xeval-5` passes of the S-camp runs read the iotfw pool in `srand-jv3-s*/xembed-iotfw_pool/`, so they also need `main-models-random-split`:

       nix-shell -p zstd --run 'MODELS=<MODELDIR> bash release/hf_to_work.sh <HFDIR> <WORKDIR> training-views main-models-random-split'

4. Recompute every pass of the 10 main runs and one run per other group (about 70 CPU-job hours; 7 h with 10 jobs):

       nix-shell nix/cpu.nix --run 'WORK=<WORKDIR> python -I src/full/recompute.py run --select main,sample --jobs 10 --min-mem-gb 12 --dir <new dir outside WORKDIR>'

   For a short test on one run, use `--select main --name-re 'scamp-jv3-s0$' --jobs 6` (about 30 min).

5. Summary: `nix-shell nix/cpu.nix --run 'python -I src/full/recompute.py summary <dir>'`. The stored results of earlier recomputes are in the group `reproducibility-checks` (`*-f7-recompute`, `*-f8-recompute-release`, E30–E32 checks).

Stored configs hold paths as `$WORK/...`; `recompute.py` maps them to `WORK`.
Expected differences:

1. The `cluster*` passes give HDBSCAN values that differ by up to 0.003 on another CPU type.
2. `_meta/seconds` is the run time, so it always differs.
3. `xeval-3`: the `E14/` keys differ, because this pass ran before the VirusTotal fix. The recomputed values equal those of `xeval-4`.

All other values are identical.

## 6. Level 4: train again

Run from the repository root.

1. Make the work dir as in §5 steps 1–3. The models train again from the released views (group `training-views`) and the base model.
2. Optional: get the input zips from the original sources (paper §5 Data and Leak-Free Protocol, and Appendix "Corpus Provenance"). You need them only to rebuild the views and the features, and for the byte and packet tensors of the CNN baselines (MalConv, packet CNN). Check them against `metadata/inputs/SHA256SUMS`. Put them in `$WORK/data/raw/` (or set `RAW`).
3. Set up the GPU environment from the repository root: `export WORK=<WORKDIR>; source scripts/env.sh` (builds the pinned python of `flake.nix`; nix needs the features `nix-command` and `flakes`, which the script turns on with `--extra-experimental-features`). Download the base model once: `HF_HUB_OFFLINE=0 $PY -I src/feas/model.py download`. The code also needs `$WORK/hf/jina_tokenizer.json` (from the dataset, step 3 of §5; it derives from the base model, CC BY-NC 4.0).
4. Follow `docs/full_pipeline.md` §3–§8. With the released views and features, skip §2 (F0: data, unit sets, views). The exact flags of each run are in `runs/<dir>/config.json` and in `metadata/release-manifests/release-v2-MANIFEST.json` (`runs.<dir>.args`).

The base model is `jinaai/jina-code-embeddings-0.5b`, revision `4db235132dafbe56a8b9c5f59b59795ecf58a4a7`.
GPU training is not bit-identical: a rerun of the main model differed by at most 0.0035 on the retrieval MRR and up to 0.09 on single family cells with few test units.

## 7. Notes on the release

1. Run directory names are the original names (`<date>-<time>-<kind>-<name>`). Configs and sidecars refer to them.
2. The git commit hashes in configs, sidecars, `MANIFEST.json` and the notes in `docs/` refer to the development history. This repository holds the code at the release state, not that history.
3. The release tools removed private paths and host names from all text files (`release/sanitize.py`, patterns kept outside the repository) and checked every file with `release/leak_gate.py`. `MANIFEST.json` of the release gives the sha256 of the original config files; the sha256 of the released (sanitized) files are in `experiment-outputs/<group>.files.tsv`.
4. The model weights of three hashed-MLP ablation runs (`*-xv-f-srand-x7hm-s0..2/model.pt`) were saved again with sanitized arguments; the tensors are identical.
5. The model files (LoRA adapters, baseline models, hashed-MLP weights) are only in the model repository. The dataset tars do not hold them. No figure or table input needs them.
6. Some gzip files are truncated in the original run dirs. They are released as they are:
   - `runs/2026-12-07-1136-xv-f-lofo-mirai-jv3-s0/xeval-2/preds.jsonl.gz` (group `leave-one-family-out`);
   - 14 `runs/2026-12-08-1907-f7-recompute/*/xeval-2/xeval/preds.jsonl.gz` and `runs/2026-12-09-0903-f8-recompute-release/*/xeval-2/xeval/preds.jsonl.gz` files (group `reproducibility-checks`);
   - 3 `runs/*-xv-f-srand-mit-jv3-s{1,2}/_failed-killed-adv-v2-A{1,3}/log.jsonl.gz` files of killed jobs (group `adaptive-attack-e31`).
   No paper number depends on them. The LOFO mirai s0 values of the paper come from `xeval-4/metrics.json` of that run. The recompute checks compare `metrics.json` files.
