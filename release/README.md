# Release tools

These scripts made the public folders of the code, the models and the dataset. They upload nothing.
The private sanitize patterns (paths, host names, user names, key values) are in a file outside this repository. Give it with `--patterns`.

| script | use |
|---|---|
| `sanitize.py` | rules engine: rewrites path strings in text and gz files; scans npz, pt, joblib, npy and safetensors files and refuses binaries with private strings; checks magic bytes (ELF, pcap, pcapng) |
| `stage_tree.py` | sanitized copy of a dir or a file |
| `pack_outputs.py` | one `<group>.tar.zst` per experiment group from the run dirs, without the model files (they go to the model repository); writes `runs_index.csv` and `<group>.files.tsv` |
| `stage_models.py` | model repository: adapters and baseline models of each run, `runs_index.csv` |
| `labels_csv.py` | `metadata/labels/labels.csv` from the build manifest |
| `make_sums.py`, `repo_manifest.py` | `SHA256SUMS`, `MANIFEST.json` |
| `leak_gate.py`, `leak_allow.txt` | final check of all files, names, links, modes and tar members; allowed hits with their reason; `--exec-ok <folder>` lets the scripts of the code repository keep their execute bits |
| `build_release.sh` | the order of the steps above |
| `hf_to_work.sh` | the reverse: makes a work dir from the downloaded dataset, and links the model files of the model repository with `MODELS=<dir>` (see `../REPRODUCE.md` §5) |

The code folder came from `git archive` of the development repository. Then:
1. Remove the development notes and the helper scripts that are not needed to reproduce the paper.
2. Put the paper sources in `paper/` and the earlier figures and tables in `paper/shared/`. Fix the paths that use them.
3. Make the default paths relative to the repository (`WORK`, `RAW`, `HF_HOME` from the environment).
4. Run `sanitize.py text` on all text files. Run `cd paper && make check && make` to check the result.
