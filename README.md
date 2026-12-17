# TwinView: one embedding space for IoT malware binaries and their network traffic

This repository holds the code, the nix environments, the paper sources and the figures of the paper:

> ElMouatez Billah Karbab. *Linking IoT Malware Binaries to Their Network Traffic: Leak-Free Contrastive Embeddings for Attribution and Robust Detection.* arXiv:2612.25906, 2026. arXiv: <https://arxiv.org/abs/2612.25906>. Hugging Face paper page: <https://huggingface.co/papers/2612.25906>. PDF: <https://arxiv.org/pdf/2612.25906>. The LaTeX sources are in [`paper/`](paper/).

TwinView writes the static view (ELF binary) and the network view (sandbox pcap) of an IoT malware sample as structured text.
One code language model (`jinaai/jina-code-embeddings-0.5b` with LoRA) embeds both texts into one space.
The repository has all the steps to rebuild every table, figure and headline number of the paper.

## Related repositories

| repository | content |
|---|---|
| Code (this repository): <https://github.com/Mouatez/twinview> | code, nix environments, paper sources, figures, claim lists, release scripts |
| Models: <https://huggingface.co/Mouatez/twinview-lora> | the LoRA adapters of 109 runs and the baseline models |
| Dataset: <https://huggingface.co/datasets/Mouatez/twinview-iot-malware> | figure inputs, hashes, labels, splits, rendered texts, run configurations and raw model outputs |

The dataset holds no binary, no pcap and no raw sample bytes.

## Quick start: rebuild the figures and tables (CPU, about 10 min, measured at 9 min)

0. Get the code: `git clone https://github.com/Mouatez/twinview && cd twinview`.
1. Install nix: <https://nixos.org/download>. All other tools come from nix (`nix/paper.nix`, `nix/tex.nix`). The host needs only `git`, `make` and nix. Steps 3–6 run in `paper/` (step 2 goes there).
2. Check the headline numbers and the 6 tables of the paper against their sources (no download, seconds). The output has 41 claim lines (37 numbers printed in the paper text, 4 numbers with no tex file) and 6 table lines:

       cd paper && make check

3. Download the figure inputs (4.6 GB) and the expected outputs:

       nix-shell ../nix/hf.nix --run \
         "hf download Mouatez/twinview-iot-malware --repo-type dataset --include 'figure-inputs/*' --include 'expected-figures/*' --local-dir $PWD/../hfdata"

4. Rebuild all figures and the reused tables. Use absolute paths and a new, empty output dir:

       make figs FIGDATA=$PWD/../hfdata/figure-inputs OUT=$PWD/../out

5. Compare the rebuild with the expected outputs:

       nix-shell ../nix/paper.nix --run "cd .. && python -I src/full/paper/figdata.py compare --got $PWD/../out \
         --exp-figs $PWD/../hfdata/expected-figures/figs --exp-figs $PWD/../hfdata/expected-figures/shared-figs \
         --exp-tables $PWD/../hfdata/expected-figures/shared-tables --names $(cat repro/items.txt) --out $PWD/../out/compare.md"

   Expected result: all files are identical except the UMAP images (g14 and/or g16), because UMAP layouts depend on the CPU. Two hosts gave 55 of 59 and 58 of 59 identical files; see `REPRODUCE.md` §4.
6. Build the PDF:

       make fig1 && make

   `make` builds `paper/main.pdf` again. The repository tracks this file, so git shows it as modified. That is expected.

`REPRODUCE.md` maps each figure, table and headline number to its generator and its inputs.

## Deeper reproduction

1. Recompute the metrics from the raw model outputs (CPU). Download `experiment-outputs/` and `metadata/` of the dataset, make a work dir with `release/hf_to_work.sh` (with `MODELS=<dir>` it links the model files of the model repository into the run dirs), then run `src/full/recompute.py` (see `REPRODUCE.md` §5).
2. Train again (GPU). The models train again from the released views (dataset group `training-views`) and the base model; see `REPRODUCE.md` §6. You need the original input zips only to rebuild the views and the features, and for the byte and packet tensors of the CNN baselines. Their names and sha256 values are in the dataset (`metadata/inputs/SHA256SUMS`, per-pcap list `metadata/inputs/SHA256SUMS.pcaps`). Get them from the original sources that the paper names (§5 Data and Leak-Free Protocol, and Appendix "Corpus Provenance").
3. Load one adapter and embed a text: see the model card of <https://huggingface.co/Mouatez/twinview-lora>.

## Repository layout

| path | content |
|---|---|
| `src/full/` | full-phase code: views, training (`train_xv.py`), evaluation (`xeval.py`), baselines, robustness, drift (E30), attacks and defences (E31, E32), recompute, release |
| `src/full/paper/` | figure and table generators (`make_tops.py`, `make_all.py`), `check_claims.py`, `figdata.py` |
| `src/feas/` | feasibility-phase code (encoder helpers in `src/feas/model.py`, data helpers) |
| `scripts/` | job drivers and queues of the experiments (they need `WORK`) |
| `docs/` | method notes (`seed.md`), stage reports and aggregates (`docs/full/`), full pipeline (`full_pipeline.md`) |
| `paper/` | paper sources, figures (`figs/`), claim lists (`repro/`), `Makefile` |
| `paper/shared/` | tables, figures and E19 cache of an earlier version of the figures; the paper reuses some of them |
| `nix/`, `flake.nix` | CPU, paper, LaTeX, YARA, Hugging Face download (`hf.nix`) and GPU environments |
| `release/` | release build: sanitizer, packer, leak gate, model staging, `hf_to_work.sh` |

## Safety

Do static analysis only. No step in this repository executes a malware sample.
The released data holds no binary, no pcap and no raw sample bytes.
The original input datasets hold live malware: keep them in an isolated place, and do not execute any file from them.

## License

The code and the data files are MIT (see `LICENSE`). Third-party terms (base model, input datasets, YARA rules) are in `NOTICE`.
The LoRA adapters of the model repository work only with the base model `jinaai/jina-code-embeddings-0.5b`. The base model is CC BY-NC 4.0, so the adapters and their use follow its non-commercial terms (the model repository is marked `cc-by-nc-4.0`).

## Citation

Use `CITATION.cff`, or this BibTeX entry:

```bibtex
@misc{karbab2026twinview,
  author = {Karbab, ElMouatez Billah},
  title  = {Linking {IoT} Malware Binaries to Their Network Traffic: Leak-Free Contrastive Embeddings for Attribution and Robust Detection},
  year   = {2026},
  note   = {arXiv preprint arXiv:2612.25906},
  eprint = {2612.25906},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2612.25906}
}
```
