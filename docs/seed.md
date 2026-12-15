# Paper seed: one embedding space for the static and network views of IoT malware

> This is the planning document of the project, written before the experiments. The final method, data and results are in the paper (`paper/main.pdf`) and in `REPRODUCE.md`. Some plans here changed later (for example, the benign data is the Firmware corpus `iotfw` only).

Working title: *One Space, Two Views: Contrastive Static–Network Embeddings for IoT Malware Fingerprinting and Detection*

## 1. Core idea

An IoT malware sample has two views:

- **Static view**: the ELF binary (header, strings, code).
- **Network view**: the traffic that the binary makes in a sandbox (pcap).

We change each view into text. One encoder, jina-code-embeddings-0.5b (`jinaai/jina-code-embeddings-0.5b`) with LoRA adapters, embeds both views. A view-specific instruction prefix tells the encoder which view it reads. We fine-tune the encoder with a symmetric contrastive loss (InfoNCE, CLIP-style). The positive pair is (binary, pcap of the same binary). The other pairs in the batch are negatives.

The result is one shared embedding space. In this space, a binary finds its traffic (static → network), and traffic finds its binary or family (network → static).

## 2. Research questions

- **RQ1 (features)**: Which static features and which network features give the best alignment? Which text format is best for each view?
- **RQ2 (cross-view retrieval)**: How well does the model match a binary to its traffic, and traffic to its binary?
- **RQ3 (fingerprinting)**: Do samples of one family or one campaign (same C2, same scan pattern) form clusters in the shared space?
- **RQ4 (detection)**: Can the shared space separate malware from benign binaries, when benign samples have no network view?
- **RQ5 (robustness)**: Does the model work on an unseen architecture, an unseen family, packed (UPX) samples, and a time split?

## 3. Data

**Malware** (`iot_malware_pcap_dataset.zip`, the paired malware):

- 10 668 ELF binaries (`files/<md5>`) and 14 972 pcaps (`pcaps/<md5>_<run_id>.pcap`). One binary can have more than one run.
- Metadata: tables `meta` and `pcaps` (sqlite and csv).
- VirusTotal (zip version 2, 2026-12-02; version 1 is kept as `iot_malware_pcap_dataset.v1.zip`): raw reports `vt/<md5>.json`, table `vt` and view `meta_vt`. VirusTotal knows 8 271 of 10 668 binaries (`vt_known`). AVClass2 gives a family for 7 122 of them (gafgyt 4 984, mirai 1 923, tsunami 166, hajime 29, other 20). First submission dates: 2016–2020, mostly 2017 (4 646) and 2018 (3 437). Built by `src/feas/vt_bundle.py`.
- Architectures: mips 4 126, arm 3 038, x86 1 636, powerpc 1 023, x86_64 845.
- Family labels: `family` is NULL for 10 667 of 10 668 rows. A join with `iot_malware.zip` does not help: only 1 pcap-set binary is in its labelled part, and 0 are in its unlabelled part. Label options: AVClass labels from VirusTotal reports, or label transfer from the static-only malware set through the shared space (kNN). We check the transferred labels on a small manually labelled set.

**Static-only malware** (`iot_malware.zip`, at most 20 000 samples):

- Source: the labelled part of `iot_malware.zip` (`cfiles/<sha256>`, 86 496 samples), with family labels in a metadata DB of that dataset. The unlabelled part (`dfiles/`, 137 173 samples) has no labels, so we do not use it.
- Binaries only. There are no pcaps, the same as for benign samples.
- C families: mirai 68 554, gafgyt 1 582, miraia 385, tsunami 97, bash 96, cryxos 44, and some small families. 13 803 samples have an empty family and 742 have "-". VirusTotal scan dates are mostly 2019–2021.
- Selection rules:
  1. Remove samples with an empty or "-" family.
  2. Remove exact duplicates and all sha256s that are in the pcap set.
  3. Keep all samples of the non-mirai families.
  4. Fill the remaining places up to 20 000 with mirai samples, balanced by architecture.
  5. Flag UPX-packed samples and keep them for RQ5.

**Benign** (a collection of benign IoT corpora):

- Several benign corpora of IoT executables. The final work uses only the Firmware corpus (`iotfw`: executables from public firmware images).
- Binaries only. There are no pcaps.

**Pairing and splits**: The pairing unit is (binary, one run). We split by binary hash, never by run. This stops leakage between train and test.

## 4. Candidate features (to investigate)

The best features are not known. Each group below is an ablation unit. The text serialization (order, field names, truncation to the token limit) is also a variable.

| View | Candidate feature groups |
|---|---|
| Static | ELF header and architecture; section table; strings (C2 IPs and domains, user agents, shell commands, credential lists); imports and syscalls; function-level disassembly or decompiled text; byte statistics and entropy; packer flags |
| Network | DNS names; destination IP and port sets; protocol mix; flow statistics; payload snippets (HTTP, telnet brute force, scan patterns); timing and burst patterns |

## 5. Open issue: samples without network data

Benign samples and static-only malware samples have only the static view. The contrastive loss needs pairs. These are the options:

- **A. Static-only path.** Cross-view contrastive training uses the paired malware only. Benign and static-only malware binaries go only through the static encoder. A detection head on the shared space separates benign from malware.
- **B. Static-only samples in the batch.** Benign static embeddings join each batch as negatives with no positive partner. This pushes benign binaries away from all malware traffic. Static-only malware also joins the batch, so the malware side of the space does not depend only on the 10 668 paired binaries.
- **C. Synthetic "null" network view.** A fixed text ("no traffic" or a generic benign profile) is the network partner of each benign binary. Risk: the model learns a shortcut.
- **D. Real traces.** Run benign and static-only malware binaries in the sandbox to record traffic. This is future work.
- **E. Family supervision on the static view.** A supervised contrastive term (SupCon) on the static encoder uses the C family labels: samples of one family are positives. This term adds family structure to the shared space, and the cross-view term moves it to the network view.

Recommendation: use A + B + E as the baseline and C as an ablation.

Important: a static-only malware sample and a benign sample are both "binary without traffic". The model thus cannot use "has no pcap" as a shortcut for "benign".

## 6. System output

The system has two functions:

1. **Fingerprinting**: kNN search and clustering in the shared space. The system links a new binary to known traffic profiles, and links new traffic to known binaries and families.
2. **Classification**: malware vs benign (static view), family classification (either view), and zero-shot cross-view matching. Detection trains on benign binaries, static-only malware, and the static view of paired malware. Family classification uses the C labels.
3. **Label transfer**: for a new pcap, the system finds the nearest labelled static-only malware binaries (network → static kNN) and gives their family to the traffic.

## 7. Experiments and metrics

- Cross-view retrieval: Recall@k, MRR.
- Detection and classification: macro-F1, AUROC, FPR at a fixed TPR.
- Label transfer (network → static): family accuracy on the manually labelled pcap subset.
- Clustering: ARI, NMI.
- Baselines: per-view classifiers on handcrafted features (for example XGBoost); frozen jina-code-embeddings-0.5b without LoRA; single-view contrastive training.

## 8. Other open issues

- How to use more than one run per binary: select one run, average the runs, or use all runs as multiple positives.
- Noise in pcaps: many sandbox runs have no live C2, so the traffic can be short or empty.
- Family labels for the pcap set (see Section 3).
- Mirai dominates the labelled part of `iot_malware.zip`. Other families have few samples (for example tsunami 97).
- The static-only set and the pcap set come from different sources and periods. This gap can affect label transfer.

## 9. Safety

Static analysis only. Do not execute the samples. Pcaps are offline data.
