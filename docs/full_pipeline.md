# Full pipeline: data, training, evaluation (deeper reproduction)

This file gives the commands of every stage of the full-phase experiments (from the release notes of the runs).
Use it to recompute metrics from the raw outputs (§8) or to train again (§2–§5). The quick path (figures and tables from
the figure inputs) is in `REPRODUCE.md`.

1. Run all commands from the root of this repository. The old notes say `code/`: that is this repository.
2. `W` is the work dir. Set `WORK=$W`. Make the work dir from the dataset repository with `release/hf_to_work.sh` (see `REPRODUCE.md` §5).
3. In the dataset repository, the paths of this file are (`release/hf_to_work.sh` makes these links):

   | path in this file (work dir) | path in the dataset repository |
   |---|---|
   | `runs/`, `logs/`, `data/e32/` | `experiment-outputs/*.tar.zst` |
   | `runs/<run>/adapter/`, `runs/<run>/models/`, `runs/<run>/model.pt` | model repository `Mouatez/twinview-lora`: `adapters/<group>/<run>/`, `baselines/<group>/<run>/` (linked with `MODELS=<dir>`) |
   | `data/build/splits/` | `metadata/splits/` |
   | `data/build/` (other files) | `metadata/manifest/` |
   | `data/full/set_*.json`, `data/full/units_all.json`, `data/full/h0_sets*.json`, `data/full/extra/` | `metadata/unit-sets/` |
   | `data/full/atoms_full/` (atom caches `static.jsonl.gz`, `network.jsonl.gz`, `meta.json`) | `metadata/texts/` |
   | `data/full/baselines/` | `metadata/features/baselines/` |
   | `data/features/{static,network}/` | `metadata/features/{static,network}.tar.zst` |
   | `spec/spec_v1*.json` | `metadata/spec/` |
   | `hf/jina_tokenizer.json` | `metadata/tokenizer/jina_tokenizer.json` |
   | `data/dataset_sha256.txt` | `metadata/inputs/SHA256SUMS` |
   | `MANIFEST.json` | `metadata/release-manifests/release-v2-MANIFEST.json` |
   | `env/` | `metadata/env/` |
4. The stage notes are in `docs/full/` of this repository.

## 0. Environments

1. CPU env (texts, features, evaluation, aggregates): `nix-shell nix/cpu.nix --run '<command>'`.
2. GPU env (training, embedding): `export WORK=$W; source scripts/env.sh; export HF_HOME=<HF cache with jinaai/jina-code-embeddings-0.5b>`, then `CUDA_VISIBLE_DEVICES=<gpu> $PY -I <script>`. The base model revision is in `MANIFEST.json` (`base_model`).
3. Paper env: `nix-shell nix/paper.nix --run '<command>'`.
4. YARA env (E19 U2(c)): `nix-shell nix/yara.nix --run '<command>'`.
5. Versions: `env/packages_*.txt` (Python packages of each env), `env/nvidia-smi.txt` (driver 570, CUDA 12.8), `env/nix_pins.txt`.

Do static analysis only. No step executes a malware sample.

## 1. Inputs (not in the bundle)

The inputs go to `$W/data/raw/` (or set `RAW`). `src/full/paths.py` reads these files:

| file | content | member layout |
|---|---|---|
| `iot_malware_pcap_dataset.zip` (version 2, 2026-12-02) | paired malware and pcaps, metadata sqlite | `iot_malware_pcap_dataset/files/<md5>`, `iot_malware_pcap_dataset/pcaps/<md5>_<run>.pcap`, `iot_malware_pcap_dataset/iot_malware_pcap_meta.sqlite` |
| `iotmal.zip`, `msrc.zip`, `mollvm.zip`, `iotobf.zip`, `iotfw.zip` | one corpus each | `<corpus>/files/<sha256>` |
| `iot_malware.zip` | UPXPairs: the packed originals (the unpacked copies are made with `upx -d`) | `iot_malware/cfiles/<sha256>`, `iot_malware/dfiles/<sha256>` |
| `iotmal.meta.db`, `msrc.meta.db`, `mollvm.meta.db`, `iotobf.meta.db`, `iotfw.meta.db`, `iotmalx.meta.db` | sqlite metadata of each corpus (family, ISA, build target, firmware source and vendor, packed/unpacked pairs) | — |

`data/dataset_sha256.txt` (= `metadata/inputs/SHA256SUMS`) gives the sha256 of the original zips and DBs. Check original copies with `cd $W/data/raw && sha256sum -c --ignore-missing $W/data/dataset_sha256.txt`.
If you build the zips again from samples that you got elsewhere, the zip sha256 will not match (zip headers and member order differ). Then match each member by its hash: the member name is the hash (columns `zip` and `member` of `metadata/manifest/manifest.csv` give the exact member of each unit), and `metadata/labels/labels.csv` lists the `sha256` and `md5` of every unit. `metadata/inputs/SHA256SUMS.pcaps` gives the sha256 of every pcap.
The six `*.meta.db` files are not released. The columns that the code uses are in `metadata/manifest/manifest.csv`; a rebuild needs DBs with the same tables (see `src/full/build.py`).

## 2. F0: data, unit sets, atoms (CPU)

Output in the bundle: `data/build/`, `data/full/`.

1. Build the manifest, features and splits: `python -I src/full/build.py ...` and `python -I src/full/split_v2.py ...` (see `docs/full/p0.md`, `docs/full/stage3_data.md`).
2. Unit sets: `python -I src/full/stage3_set.py --split <split> --fw 14000 --mal 14000 --fw-eval 3000 --mal-eval 3000 --mal-fill --out $W/data/full/set_<name>.json`.
3. Extra lists and the union: `python -I src/full/f0_extra.py extra`; `python -I src/full/f0_extra.py union $W/data/full/set_*.json $W/data/full/extra/*.json`.
4. Bridge: `python -I src/full/study/bridge.py build --dsmall $W/data/full/units_all.json --pair-unpacked --jobs 80`.
5. Atoms: `STUDY_ATOMS=$W/data/full/atoms_full python -I src/full/study/atoms.py build --dsmall $W/data/full/units_all.json --jobs 80 --atoms <atoms of spec_v1>`.
6. H0 check: `STUDY_ATOMS=$W/data/full/atoms_full python -I src/full/h0_sets.py $W/data/full/set_*.json --extra $W/data/full/extra/*.json --jobs 60 --out $W/data/full/h0_sets.json`.
7. Views per unit set: `STUDY_ATOMS=$W/data/full/atoms_full python -I src/full/xv_views.py --spec docs/full/spec_v1.json --dsmall $W/data/full/set_<name>.json --name f-<name>` (run-split views: `src/full/xv_views_runsplit.py`). Output: `runs/*-xv-views-*`.

## 3. F1–F3: training and evaluation (GPU, then CPU)

The exact flags of each run are in `MANIFEST.json` (`runs.<dir>.args`) and in `runs/<dir>/config.json`.

1. Train one model: `CUDA_VISIBLE_DEVICES=<gpu> $PY src/full/train_xv.py --views <views dir> --name <name> --seed <k> --steps 1500 --eval-every 100 --patience 5 [ablation flags]`.
   The queue form is `scripts/xv_pool.sh worker <gpu> <queue file>` with the line `<views>|<name>|<flags, commas for spaces>|full`.
2. Model choice on val: `python -I src/full/xeval.py <run> --no-xfit --eval-on val` (→ `xeval/`).
3. Test pass: `python -I src/full/xeval.py <run> --no-xfit` (→ `xeval-2/`). LOFO runs add `--open-set --left-out <family> --label-sets fam5,fam3`; LOAO runs add `--loao <isa>`; run-split runs add `--no-l3`.
4. Aggregate over seeds: `python -I src/full/xagg.py --name <group> [--clean runs/2026-12-03-1730-study-labelnoise] <runs>`; errors: `python -I src/full/xerr.py --labelnoise <labelnoise run> --models lr,k5 <runs>`; table rows: `python -I src/full/xhead.py <label>=<agg.json> ...`.

Run groups: main `f-srand-jv3`, `f-scamp-jv3` (5 seeds); F2 ablations `f-srand-x0..x8`, `f-srand-{leaky,m1,nh,np}`, `f-srand-drop-*` (spec variants `spec/spec_v1_*.json` = `metadata/spec/` of the dataset; `configs/xv/` of this repository has the leaky spec too); F3 splits `f-stime-jv3`, `f-sunk-jv3`, `f-srunsplit-jv3`, `f-lofo-*-jv3`, `f-loao-*-jv3`, `f-srand-frac*-jv3`.

## 4. F4: baselines (CPU; MalConv on a GPU)

1. Features: `python -I src/full/baselines/static_feats.py --views <views srand> <views scamp> --jobs 40 --bytes 131072 --out static_hc`; `python -I src/full/baselines/net_feats.py --views <views srand> <views scamp> --jobs 24 --out net_flow`. The byte and packet tensors are not in the bundle (raw sample bytes); the feature matrices are in `data/full/baselines/`.
2. Trees: `python -I src/full/baselines/trees.py --views <views> --name f-<split>-trees-notool-s<k> --seed <k> --drop tool` (and `trees-all` without `--drop`).
3. CCA: `python -I src/full/baselines/cca.py --views <views> --name f-<split>-cca-hc-s<k> --source hc --drop tool --seed <k>` or `--source emb:<X0 run>` (frozen jina), then `python -I src/full/xeval.py <cca run>`.
4. CNN: `$PY -I src/full/baselines/cnn.py --views <views> --name f-<split>-malconv-s<k> --model malconv --seed <k> --epochs 6` (GPU); packet CNN: `--model pktcnn --epochs 10 --cpu`. The CNNs need the byte / packet tensors. They hold malware bytes and are not released; make them again from the input zips with `static_feats.py` and `net_feats.py` (step 1).
5. Queues: `src/full/baselines/run_cpu.sh`, `src/full/baselines/run_gpu.sh`; the F8 reruns (same seeds and args, with `scores.npz` and `models/`): `scripts/f8_jobs.sh bl-cpu|bl-gpu|bl-pkt`. Summary: `python -I src/full/baselines/agg.py '<runs glob>'`.
6. The tree runs are deterministic (CPU, fixed seeds): a rerun gives the same metrics. MalConv runs on a GPU and is not bit-identical between two runs (see §8).

## 5. F5: inference and analysis passes

Drivers (run list in `scripts/f5_runs.sh`): `scripts/f5_prep.sh` (xembed prep), `scripts/f5_cpu_embed.sh`, `scripts/f5_cpu_a.sh` (E12–E14, `xeval-3`), `scripts/f5_cpu_b.sh` (E14 after the VT fix, `xeval-4`), `scripts/f5_gpu_jobs.sh` + `scripts/f5_gpu.sh` (E11 pool `xeval-5`, robustness, E16 2021–22, E29), `scripts/f5_attrib_cpu.sh` (E27).
Single tools: `src/full/xembed.py`, `src/full/xcross.py` (E16), `src/full/cluster.py` (E5/E6/E29), `src/full/robust/score.py` and `src/full/robust/agg.py` (E8/E23), `src/full/explain/attrib.py` (E27), `src/full/cost.py` (E28).
Summary: `python -I src/full/f5_agg.py --name <group> <5 runs> --out <json>`.

## 6. Paper tables and figures

The item names in this section (F1–F15, T1–T9) are the internal names of the generators. They are not the Fig. and Tab. numbers of the paper. `REPRODUCE.md` §3 maps each Fig. and Tab. of the paper to its generator. The paper figures (g01–g22 and f13_vtunk) come from `src/full/paper/make_tops.py` (`cd paper && make figs`).

The generators in `src/full/paper/` read only the run dirs and the aggregates (`runs/<F5AGG>`, set in `src/full/paper/common.py`). They do no training. All items (about 10 min, measured at 9 min):

    WORK=$W PAPER_OUT=<out dir> nix-shell nix/paper.nix --run 'python -I src/full/paper/make_all.py'

One item: add `--only <generator>`. The aggregates first (if runs change): `nix-shell nix/cpu.nix --run 'bash scripts/f5_agg_c.sh'` (new `runs/<ts>-f5-agg-c`), then set `F5AGG` in `common.py`.

| item | command |
|---|---|
| F1 system overview | `python -I src/full/paper/make_all.py --only f01_overview` |
| F2 dataset | `python -I src/full/paper/make_all.py --only f02_dataset` |
| F3 Recall@k | `python -I src/full/paper/make_all.py --only f03_recall` |
| F4 UMAP | `python -I src/full/paper/make_all.py --only f04_umap` |
| F5 family confusion | `python -I src/full/paper/make_all.py --only f05_confusion` |
| F6 C2 sharing | `python -I src/full/paper/make_all.py --only f06_c2` |
| F7 early detection, few-shot | `python -I src/full/paper/make_all.py --only f07_early_fewshot` |
| F8 detection, ROC on the pool | `python -I src/full/paper/make_all.py --only f08_detection` |
| F9 ablations | `python -I src/full/paper/make_all.py --only f09_ablation` |
| F10 campaign case study | `python -I src/full/paper/make_all.py --only f10_campaign` |
| F11 time drift | `python -I src/full/paper/make_all.py --only f11_time` |
| F12 scaling | `python -I src/full/paper/make_all.py --only f12_scaling` |
| F13 VT-unknown, in the wild | `python -I src/full/paper/make_all.py --only f13_vtunk` |
| F14 robustness | `python -I src/full/paper/make_all.py --only f14_robust` |
| F15 attribution | `python -I src/full/paper/make_all.py --only f15_attrib` |
| T1 related work (skeleton) | `python -I src/full/paper/make_all.py --only t01_related` |
| T2 dataset | `python -I src/full/paper/make_all.py --only t02_dataset` |
| T3 main results | `python -I src/full/paper/make_all.py --only t03_main` |
| T4 family | `python -I src/full/paper/make_all.py --only t04_family` |
| T5 generalization (E10 source and vendor holdout, E12, E15–E17, E19) | `python -I src/full/paper/make_all.py --only t05_general` |
| T6 ablations | `python -I src/full/paper/make_all.py --only t06_ablation` |
| T7 shortcuts | `python -I src/full/paper/make_all.py --only t07_shortcut` |
| T8 VT-unknown block (E19, with YARA U2(c)) | `python -I src/full/paper/make_all.py --only t08_vtunk` |
| T9 cost | `python -I src/full/paper/make_all.py --only t09_cost` |
| case studies (data of Tab. 5) | `python -I src/full/paper/make_all.py --only extra_cases` |
| code listings | `python -I src/full/paper/make_all.py --only extra_listings` |

Output: `<out dir>/figs/` (PDF, PNG), `<out dir>/tables/` (`.tex`, `.md`), `<out dir>/extra/`, `MISSING.md`, `make_all.json`. The repo copy is in `paper/shared/`.

## 7. F8 additions

1. E19 U2(c) YARA: fetch the rule files of elastic/protections-artifacts at commit `7e5ed1dd70919e609e8a48f579406b1ba9f8fe40` (`yara/rules/Linux_Trojan_{Mirai,Gafgyt,Tsunami}.yar`) into `$W/data/yara/elastic-<commit>/`, then `scripts/f8_jobs.sh yara` (`nix-shell nix/yara.nix --run 'python -I src/full/study/yara_e19.py ...'`). It needs the input zip; it scans the bytes in memory and writes no sample. Output: `runs/*-e19-yara`.
2. E10 vendor holdout: `python -I src/full/xeval.py <S-rand run> --vendor-holdout --pool <its xembed-iotfw_pool dir> --only` (driver: `scripts/f8_jobs.sh vendor`). Output: `xeval-6/` (metrics key `E10-vendor`).
3. LOFO tsunami s0 open set: `scripts/f8_jobs.sh lofo` (`xeval-3` val, `xeval-4` test).

## 8. Checks

1. Recompute every metric from the raw outputs (CPU, no GPU): `nix-shell nix/cpu.nix --run 'WORK=$W python -I src/full/recompute.py run --select all --jobs 10 --min-mem-gb 12 --dir <new dir outside $W>'`. The default selection `main,sample` (every pass of the 10 main runs, one run per other group) takes about 70 CPU-job hours (about 7 h with 10 jobs at once on 96 cores); `all` takes about 3 times longer. Summary: `python -I src/full/recompute.py summary <dir>`. Results in the bundle: `runs/*-f7-recompute/` (on the work dir) and `runs/*-f8-recompute-release/` (on this bundle copy).
   - xeval, cluster, xcross, E27 explain (occlusion and signature parts), E28 cost (cosines) and the baselines with `scores.npz`: identical on the same CPU type (the HDBSCAN values of the `cluster*` passes differ by up to 0.003 on another CPU type).
   - Not reproducible by nature: the E28 timings, `_meta/seconds`, and the GPU training itself.
2. Compare two passes: `python -I src/full/xcmp.py --pair <metrics.json> <metrics.json>`.
3. Rerun of one main model: train as in §3.1 with `--name rerun-f-srand-jv3-s0 --seed 0` on one GPU, then the two xeval passes. Result: `runs/*-xv-rerun-f-srand-jv3-s0`.
   GPU training is not bit-identical (cuBLAS / atomic reductions under fp16 autocast). The F7 rerun differs from the original by at most 0.0035 on the R MRR, 0.0006 on D-ss F1 and up to 0.09 on single family cells with few test units (`docs/full/f7_release.md` §2). These deltas are inside the seed spread. Report the family values as mean ± SD over seeds.
4. Rebuild the bundle: `python -I src/full/release.py build|env|restricted|manifest|scan|sums|tar` (v2 dirs: `release-v2/`, `release_tar_v2/`, `release-v2-restricted/`, `release_tar_restricted/`).
