# Leakage analysis L1–L4 (small-set study, Step 3)

Date: 2026-12-02. Seed 0 (CV seeds 0–4). Data: D-small (`data/study/dsmall.json`, 8 064 binaries, study-train + study-val of S-rand). The S-rand test part stays closed. L1 also uses the full manifest (321 344 binaries).
Code: `src/full/study/{leakutil,overlap,leak,xview,labelleak}.py`. Work dir: `$WORK`.

| step | run dir (`runs/`) | main outputs |
|---|---|---|
| L1 TLSH and sha256 | `2026-12-02-1739-study-overlap` | `overlap.csv`, `split_overlap.csv`, `edge_counts.csv`, `nearest.npz`, `tlsh_all.csv.gz` |
| L1 D-small code and strings | `2026-12-02-1742-study-overlap` | `dsmall_shared.csv.gz`, `metrics.json` |
| L2 probes | `2026-12-02-1805-study-leak` | `results.csv`, `leak_scores.csv`, `oof.npz`, `artifacts.json` |
| L3 string match | `2026-12-02-1759-study-xview` | `ranks.csv.gz`, `tokens.jsonl.gz`, `metrics.json` |
| L4 label tokens | `2026-12-02-1802-study-labelleak` | `hits.csv.gz`, `preds.npz`, `metrics.json` |

The leakage scores are in `data/study/leak_scores.csv`. Older run dirs of the same names are smoke tests or replaced runs (see "Notes").

## Summary

1. **Split overlap.** The P0 group rule protects paired and iotmal (0 cross-part TLSH neighbours). It does not protect iotfw and msrc. 16 % to 32 % of the iotfw parts and 53 % to 67 % of the msrc parts have a TLSH ≤ 30 neighbour in another S-rand part.
2. **Test-only corpora are near-duplicates of train.** 78 % of iotmalx_unpacked have an iotmal neighbour, and 41 % have a paired neighbour. 84 % of mollvm have a neighbour in msrc or iotobf.
3. **Malware and iotfw do not share binaries.** One TLSH edge exists in 321 344 binaries. They share only libc code and libc strings (uClibc error texts, `/etc/resolv.conf`).
4. **Metadata shortcuts.** The link type alone gives detection AUROC 0.947. On the matched subset it gives 0.459. The gap is 0.48. Size, interp, ELF header counts, machine and S7 also have a gap ≥ 0.2.
5. **Source identity.** Every static group identifies the malware corpus (paired, iotmal, msrc) with AUROC ≥ 0.68. S3, S2 and S5 give ≥ 0.95. All static groups are above the threshold 0.15.
6. **Cross-view shortcut.** A string match of IPs, domain names and ports (no learning) solves the retrieval task: MRR 0.55, and 0.69 with a same-ISA gallery. With IPs and names removed, the MRR is 0.15.
7. **Label tokens.** 25 % of paired binaries contain a family alias. The alias tokens alone give family macro-F1 0.21 (majority baseline 0.14). This is a small label leak.
8. **Sandbox artifacts.** The noise DNS names (`debian-<arch>`) give the ISA with AUROC 1.0. The noise filter removes them: 0 of 2 000 kept network JSON contain them. The kept network atoms give no ISA signal (AUROC 0.42–0.63).

## L1 sample overlap

Method: TLSH (py-tlsh on the bytes; iotmalx_unpacked on the `upx -d` output) for all 321 344 binaries. Pairs inside one ISA with distance ≤ 30. A length-code filter skips only pairs with a distance ≥ 36, so the search is exact. Exact overlap uses the sha256 of the analysed bytes.

### Corpus × corpus (number of samples of the row corpus with ≥ 1 TLSH ≤ 30 neighbour in the column corpus)

| corpus | n | iotfw | paired | iotmal | msrc | mollvm | iotobf | iotmalx_unp | iotmalx_pk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paired | 10 668 | 0 | 8 986 | 2 460 | 0 | 0 | 0 | 2 068 | 28 |
| iotmal | 72 777 | 1 | 16 805 | 65 487 | 0 | 0 | 0 | 31 262 | 0 |
| msrc | 1 288 | 0 | 0 | 0 | 1 023 | 350 | 360 | 0 | 0 |
| mollvm | 1 744 | 0 | 0 | 0 | 297 | 1 388 | 1 459 | 0 | 0 |
| iotobf | 18 617 | 0 | 0 | 0 | 853 | 2 647 | 13 984 | 0 | 0 |
| iotmalx_unpacked | 49 522 | 0 | 20 267 | 38 702 | 0 | 0 | 0 | 48 266 | 0 |
| iotmalx_packed | 49 522 | 0 | 273 | 0 | 0 | 0 | 0 | 0 | 20 930 |
| iotfw | 117 206 | 73 611 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |

Exact sha256 overlap between corpora: 0 (P0 already removed 1 iotmal = paired and 795 iotobf = mollvm duplicates).

### S-rand parts (samples with a TLSH ≤ 30 neighbour in another part of train / val / test)

| corpus | train | val | test |
|---|---:|---:|---:|
| paired | 0 / 7 270 | 0 / 1 681 | 0 / 1 717 |
| iotmal | 0 / 42 733 | 0 / 2 746 | 0 / 2 847 |
| msrc | 461 / 868 (53 %) | 131 / 196 (67 %) | 123 / 224 (55 %) |
| iotfw | 2 965 / 19 055 (16 %) | 1 308 / 4 124 (32 %) | 1 073 / 4 286 (25 %) |

The iotmal unseen pool (no part) has 1 087 TLSH edges to iotmal train.

### D-small: shared code and strings with iotfw (3 000 iotfw)

| corpus | n | entry code in iotfw | ≥ 1 function hash in iotfw | strings shared with iotfw (mean) | ≥ 50 % strings shared |
|---|---:|---:|---:|---:|---:|
| paired | 2 000 | 6.4 % | 0.4 % | 27 % | 14 % |
| iotmal | 2 000 | 4.1 % | 2.9 % | 33 % | 22 % |
| msrc | 1 064 | 0 % | 0 % | 30 % | 17 % |

Function hash = sha1 of the normalized S5 instructions (≥ 16 lines). The shared strings are libc texts (`Exec format error`, `/etc/resolv.conf`, `/dev/null`) and common words (`default`, `password`, `telnet`). No busybox-like code is shared.

### Dedupe rules (proposal)

1. Add TLSH ≤ 30 single linkage to the iotfw groups (union with the image group). Then split iotfw again by the new group.
2. Add TLSH ≤ 30 single linkage to the msrc groups (union with the source variant).
3. For each test-only corpus (iotmalx, mollvm, iotobf), tag the samples that have a TLSH ≤ 30 neighbour in S-rand train. Report the results on all samples and on the "novel" samples (no neighbour) apart.
4. For iotmalx, the "novel" subset is small (22 % of iotmalx_unpacked has no iotmal neighbour). Report its size with each result.
5. Keep the iotmal unseen pool out of train (E29 gallery). Remove the pool samples that have a train neighbour from the "unseen" claim, or report them apart.
6. No dedupe between malware and iotfw is necessary.

## L2 source artifacts (D-small)

Probe: hashed bag-of-tokens (binary, l2 norm) + logistic regression (liblinear, C = 1). StratifiedGroupKFold(5) by near-dup group, 5 seeds. AUROC = the mean of the per-fold AUROC, then the mean over the seeds (sd ≤ 0.03).
Tasks: corpus-ID = paired vs iotmal vs msrc (macro one-vs-rest; 5 064 binaries). Detection = malware (paired, iotmal, msrc) vs iotfw (8 064). Matched = 1:1 per stratum ISA × linkage × stripped × size bin (log4); 618 binaries (309 per class).
Leakage score = max(corpus-ID AUROC − 0.5, detection AUROC − matched AUROC). Threshold 0.15.

### Static atoms

| atom | corpus-ID | paired vs iotmal | det all | det matched | gap | score |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 0.918 | 0.819 | 0.995 | 0.932 | 0.063 | 0.42 |
| S2 | 0.968 | 0.927 | 0.999 | 0.986 | 0.013 | 0.47 |
| S3 | 0.987 | 0.979 | 1.000 | 0.993 | 0.007 | 0.49 |
| S3dec | 0.683 | 0.727 | 0.796 | 0.716 | 0.081 | 0.18 |
| S4 | 0.722 | 0.763 | 0.812 | 0.921 | −0.109 | 0.22 |
| S5 | 0.953 | 0.915 | 0.993 | 0.976 | 0.017 | 0.45 |
| S5mode | 0.647 | 0.611 | 0.590 | 0.458 | 0.132 | 0.15 |
| S6 | 0.860 | 0.788 | 0.844 | 0.764 | 0.080 | 0.36 |
| S7 | 0.695 | 0.698 | 0.819 | 0.609 | 0.210 | 0.21 |
| S9 (toolchain) | 0.859 | 0.708 | 0.977 | 0.863 | 0.114 | 0.36 |
| S1.linkage | 0.524 | 0.528 | 0.939 | 0.459 | **0.480** | 0.48 |
| S1.size | 0.579 | 0.573 | 0.769 | 0.426 | 0.343 | 0.34 |
| S1.interp | 0.526 | 0.530 | 0.943 | 0.662 | 0.281 | 0.28 |
| S1.n_phdr | 0.788 | 0.613 | 0.921 | 0.683 | 0.238 | 0.29 |
| S1.n_shdr | 0.645 | 0.673 | 0.854 | 0.604 | 0.250 | 0.25 |
| S1.machine | 0.628 | 0.662 | 0.661 | 0.416 | 0.244 | 0.24 |
| S1.flags | 0.710 | 0.548 | 0.901 | 0.920 | −0.019 | 0.21 |
| S1.entry | 0.702 | 0.595 | 0.825 | 0.727 | 0.098 | 0.20 |
| S1.stripped | 0.627 | 0.609 | 0.623 | 0.460 | 0.164 | 0.16 |
| S1.has_shdr | 0.600 | 0.638 | 0.690 | 0.531 | 0.159 | 0.16 |
| S1.endian / class / type / osabi | 0.50–0.54 | 0.50–0.56 | 0.51–0.54 | 0.49–0.61 | ≤ 0.02 | ≤ 0.05 |
| S3.path | 0.961 | 0.936 | 0.989 | 0.946 | 0.043 | 0.46 |
| S3.other | 0.978 | 0.962 | 0.998 | 0.989 | 0.010 | 0.48 |
| S3.domain | 0.758 | 0.653 | 0.717 | 0.555 | 0.162 | 0.26 |
| S3.shell | 0.748 | 0.851 | 0.919 | 0.855 | 0.064 | 0.25 |
| S3.credential | 0.748 | 0.814 | 0.824 | 0.694 | 0.129 | 0.25 |
| S3.ip | 0.723 | 0.835 | 0.841 | 0.774 | 0.067 | 0.22 |
| S3.url | 0.707 | 0.806 | 0.742 | 0.702 | 0.040 | 0.21 |
| S3.user_agent | 0.689 | 0.774 | 0.777 | 0.713 | 0.064 | 0.19 |

S5 without sh4 (sh4 S5 is always `unsupported`): detection 0.994, matched 0.977. sh4 does not change the S5 result.

Sanity check: S1.linkage alone gives paired-vs-iotfw AUROC 0.947 on D-small. P0 found 0.977 on the full population. D-small balances iotfw by ISA × source × linkage, so it has more static iotfw binaries than the population. The lower value is therefore expected.

Read the scores with care:
1. The detection gap is the direct shortcut measure. The link type, the size bin, interp, the ELF header counts, the machine and S7 are metadata shortcuts (gap ≥ 0.2).
2. The rich groups (S2, S3, S5) keep AUROC ≥ 0.97 on the matched subset. Their detection power does not come from the four matched metadata fields.
3. Corpus-ID ≥ 0.9 for S1, S2, S3, S5. The probe cannot separate a source artifact from a real change of family, ISA and year mix between the corpora. msrc (self-compiled, one toolchain) is the easiest class. The pairwise paired-vs-iotmal AUROC is lower but stays ≥ 0.82 for S1, S2, S3, S5.
4. The corpus-ID part puts all static groups above 0.15. Use the detection gap for the keep/mask decision of the metadata fields. Use the corpus-ID AUROC as a warning for the cross-corpus claims (iotmal as a second malware source, LOAO, S-time).

### Network atoms: ISA from the network view (paired, one run per binary)

| atom | ISA AUROC (1 400 active runs) | ISA AUROC (2 000 runs) |
|---|---:|---:|
| N1 | 0.52 | |
| N2 / N2.raw / N2.masked / N2.scan | 0.43 / 0.42 / 0.43 / 0.50 | |
| N3 | 0.45 | |
| N4 | 0.52 | |
| N5 | 0.49 | |
| N6 (timing) | 0.63 | |
| N7 (behaviour tags) | 0.49 | |
| N8 (first 32 packet sizes and directions) | 0.62 | |
| A.localip | 0.50 | 0.52 |
| A.noisedns | 1.00 | 0.99 |
| A.date | 0.50 | 0.52 |

1. The kept network atoms do not identify the ISA. An AUROC below 0.5 has a cause: one campaign uses one C2 for all its ISA builds. The CV puts the same-ISA near-duplicates in one fold, so the shared C2 points to the other ISAs.
2. N6 and N8 give a weak ISA signal (0.62–0.63). The emulator speed per ISA is a probable cause.
3. Sandbox artifacts: all runs use the local IP 10.0.2.15 (1 913 of 2 000; 6 use 10.0.2.2), and all capture dates are 2019-06. These give no signal. The noise DNS names `debian-<arch>` give the ISA (AUROC 1.0). The noise filter removes them: 0 kept network JSON contain them, and 8 of 2 000 contain the local IP.

## L3 cross-view shortcut (string match, no learning)

Queries: D-small paired binaries with ≥ 1 active run. Score: Jaccard of IP, domain and port tokens (S3 and its decoded copy vs N1, N2.raw, N2.scan and N5, incl. the decoded `out_hex`/`in_hex`). Rank with half ties (as `src/feas/evaluate.py`).

| gallery | variant | MRR full | R@1 full | MRR same ISA | R@1 same ISA | positive score > 0 |
|---|---|---:|---:|---:|---:|---:|
| study-val (471 queries, 475 runs) | raw (ip + domain + port) | 0.550 | 0.342 | 0.694 | 0.582 | 82 % |
| | ip + domain | 0.408 | 0.053 | 0.628 | 0.414 | 78 % |
| | IP → /16, no domain | 0.425 | 0.219 | 0.620 | 0.444 | 82 % |
| | C2 masked (ports only) | 0.154 | 0.059 | 0.271 | 0.119 | 54 % |
| all D-small (1 400 queries, 1 422 runs) | raw | 0.366 | 0.151 | 0.603 | 0.460 | 76 % |
| | C2 masked | 0.089 | 0.026 | 0.191 | 0.099 | 47 % |

Random MRR: 0.014 (study-val) and 0.006 (all).
1. The C2 address in the binary and in the traffic is a strong shortcut. A trivial baseline reaches MRR 0.55. Report this baseline next to each retrieval result.
2. R@1 for "ip + domain" is low (0.05), but the MRR is high (0.41). Many binaries of one campaign share one C2, so the string match finds the campaign, not the binary.
3. The /16 mask removes only a small part of the shortcut (MRR 0.55 → 0.43). Only the full removal of IPs and names (also in the hex payloads) drops it to 0.15.

## L4 label leakage

Regex: family names and aliases (mirai, satori, okiru, masuta, gafgyt, bashlite, lizkebab, qbot, torlus, tsunami, kaiten, hajime, lightaidra, mozi, …; full list in `labelleak.py`). Word boundaries on both sides (so "mozi" does not match "Mozilla").

| corpus | n | any alias | S3 | S3 decoded | S4 | build path | top aliases |
|---|---:|---:|---:|---:|---:|---:|---|
| paired | 2 000 | 24.8 % | 7.8 % | 14.7 % | 6.5 % | 0.8 % | mirai 440, ballpit 24, qbot 18 |
| iotmal | 2 000 | 9.6 % | 7.6 % | 1.6 % | 0.8 % | 1.1 % | mirai 66, hakai 46, miori 40 |
| msrc | 1 064 | 13.9 % | 8.7 % | 5.3 % | 0 % | 2.6 % | mirai 101, beastmode 28 |
| iotfw | 3 000 | 0 % | 0 % | 0 % | 0 % | 0 % | |

Agreement of the alias family with the label (AVClass for paired): paired 69 % (375 binaries with an alias and a label), iotmal 55 %, msrc 100 %. The main error is gafgyt → mirai (81 paired binaries): gafgyt builds name their mirai-like attack or kill list.

Family probe (3 777 labelled malware; gafgyt, mirai, tsunami, hajime, other): alias tokens only macro-F1 0.214 ± 0.002; all S3 tokens 0.493 ± 0.007; majority 0.144.
The alias tokens add only a small part of the family signal. Mask the alias tokens in the family tasks (they are rare and partly wrong). This does not change the main results.

## Mask and dedupe recommendations

| item | action | evidence |
|---|---|---|
| S1.linkage, S1.interp, S1.size, S1.n_phdr, S1.n_shdr, S1.machine | mask in the detection texts, or report detection on the matched subset only | gap 0.24–0.48 |
| S7 | mask in detection | gap 0.21 |
| S5mode | keep out of the texts (P1 review); treat sh4 S5 as "not available" | corpus-ID 0.65, gap 0.13 |
| S9 toolchain | separate atom, mask variant in F1–F3 | det 0.977, gap 0.11, corpus-ID 0.86 |
| S1.stripped, S1.has_shdr | mask variant in F1 | gap 0.16 |
| S1.endian, class, type, osabi | keep | gap ≤ 0.02, corpus-ID ≤ 0.54 |
| S2, S3, S5 | keep; report the matched-subset detection | matched AUROC ≥ 0.97 |
| C2 IPs and names (S3, N1, N2, N5 incl. hex) | report the string-match baseline with every retrieval result; add the full C2 mask as the main robustness variant | MRR 0.55 → 0.15 |
| family aliases | mask in the family tasks | F1 0.21 vs 0.14 |
| noise DNS (`debian-<arch>`) | keep the noise filter | ISA AUROC 1.0 |
| iotfw, msrc splits | dedupe rules 1 and 2 (L1), then run H0 again | 16–67 % cross-part neighbours |
| iotmalx, mollvm, iotobf tests | dedupe rule 3: "novel" subsets | 78 % / 84 % with a neighbour |

## Notes

1. Replaced runs: `2026-12-02-1759-study-leak` used the AUROC of the pooled out-of-fold scores. With big near-dup groups, the pooled scores mix the fold intercepts, and a no-signal atom falls below 0.5. `1805` uses the per-fold AUROC. The static values change by ≤ 0.03. `1800-study-labelleak` matched "mozi" in "Mozilla"; `1802` fixes the regex.
2. Smoke tests: `1738-study-overlap`, `1744`, `1748`, `1755`, `1758-study-leak`.
3. The matched subset is small (618 binaries), because iotfw is mostly dynamic and malware is mostly static. The matched AUROC has a larger variance than the others.
4. The leakage threshold 0.15 is not confirmed. The corpus-ID part is above it for all static groups. A threshold on the detection gap alone (0.15) gives a short mask list: the S1 metadata fields, S7 and S3.domain.

## Commands (GPU server, from `code/`)

    nix-shell nix/cpu.nix --run 'export WORK=$WORK; python -I src/full/study/overlap.py --jobs 80 --skip-dsmall'
    ... python -I src/full/study/overlap.py --only-dsmall --jobs 60
    ... python -I src/full/study/leak.py --jobs 40
    ... python -I src/full/study/xview.py
    ... python -I src/full/study/labelleak.py
