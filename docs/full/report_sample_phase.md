# Report: feature space, leakage and one-encoder contrastive setup (sample phase)

Date: 2026-12-05. Work dir: `$WORK`. Status: closed. Next phase: the full dataset.
Detailed results: `docs/full/contrastive.md`. Feature study: `docs/full/features.md`. Leakage study: `docs/full/leakage.md`. Data: `docs/full/study_set.md`, `docs/full/stage3_data.md`.

## 1. Answer

1. **Detection reaches 99 % F1, leak-free, in all directions.** D-ss 0.999, D-ps+ 0.999, D-ps with a pcap-only threshold (proto-q100) 0.997 (jina v3 and Stage 4, 5 seeds; S-camp 0.992–0.994), AUROC 0.999. D-sp has recall 1.0, but there are no benign pcaps, so its F1 is 2R/(1+R).
2. **Family attribution does not reach 99 %.** Best leak-free values (S-rand v2 test, 5 seeds): recommended jina v3: 2 families 0.91–0.97, 3 families 0.87–0.95; Stage 4 model: 2 families 0.92–0.97, 3 families 0.91–0.95. The label ceiling is about 98 % (tsunami: 44 % of the labels contradicted). 99 % is not reachable for 3 families with these labels.
3. **Matching (R) is low.** MRR 0.24–0.29. The L3 string-match baseline (C2 strings kept) gives 0.72 / 0.64. Report R only next to this baseline.

## 2. Feature space (RQ1)

Spec v1 (`docs/full/spec_v1.json`), JSON text, 1 024 tokens per view:
- Static: S1 header fields; S3 strings (url, shell, credential, user_agent, path, xor); S4 imports; new cross-ISA atoms SB1 (syscall profile), SB2 (network constants), SB3 (attack-table shape).
- Network: N2 raw and masked flow tokens, N3 mix, with the noise filter.
- Masks (leak-free): c2 (IPs, domains, URLs, hex payload), tool (compiler, libc, linkage), family aliases.

## 3. Leakage controls

1. Split by binary hash. Near-duplicate groups: P0 nd_group, iotfw TLSH ≤ 30 linkage (cap 3 000 rows), msrc build target.
2. Campaign-disjoint split S-camp (nd_group ∪ C2 campaign) as the second test.
3. Shortcut probes on every final model: link type alone AUROC 0.96, size alone 0.73, corpus ID from the embedding 0.98–0.99. Detection holds within paired malware only (D-ss paired 0.997) and on ISAs with both classes (0.999).
4. Leaky upper bound (no masks): no family gain; only R rises (0.45 / 0.50). So the masks cost no detection or family F1.
5. Reproducibility: xeval pins 8 BLAS threads; two passes give identical metrics.

## 4. Method: one encoder, mixed contrastive loss

jina-code-embeddings-0.5b + LoRA, view prefixes, trained once, then frozen for all tasks (classifier and kNN, in-view and cross-view).

L = L_sp + α·L_ss + β·L_pp + γ·L_neg + λ·L_fam

| term | pairs | role |
|---|---|---|
| L_sp | (binary, its pcap) | cross-view alignment |
| L_ss | two views of one static unit (paired, iotmal, msrc, iotfw) | static-only samples train the model |
| L_pp | two views of one run | pcap-only and noise runs |
| L_neg | iotfw static vs malware (SupCon) | benign negatives, static only |
| L_fam | same family across views (SupCon) | cross-view family transfer |

False-negative mask: same family or same campaign leaves the InfoNCE denominator.

Recommended model: jina v3 (LoRA rank 16, λ 0.5), with the pcap-only D-ps threshold proto-q100. The Stage 4 model (rank 64, λ ×2, family-balanced batches) gains on S-rand v2 but drops on S-camp (§6). Exact commands: `docs/full/contrastive.md`, section "Final config".

## 5. Ablations (what matters)

| change | effect |
|---|---|
| no L_neg | D-ps 0.984 → 0.909 (D-small) |
| no (s,s) pairs | F-ss paired 0.966 → 0.848 (D-small) |
| frozen jina (X0) | same F-ss, but no transfer: F-sp fam3 0.31, D-ps 0 |
| hashed-token MLP instead of jina | detection same; family −3 to −5 points; D-ps on S-camp 0.87 |
| 4 000 steps, rank 32, λ ×4 | no gain |
| same-ISA hard negatives, static family prototype | no gain beyond 2 × seed SD |
| mixed-view head, cosine prototype, balanced kNN | no gain |
| rank 64 + λ ×2 + balanced batches | F-ps fam3 +4 to +5 points, F-sp fam2 +2 to +4 points (val) |
| D-ps threshold = lowest val pcap score (proto-q100) | D-ps 0.98 → 0.99–0.997, pcap-only |

## 6. Test results (S-rand v2)

jina v3 = 5 seeds and Stage 4 (r64lam2) = 5 seeds on S-rand v2; 3 seeds each on S-camp. Mean over the seeds; best model per mode (clf / knn); 95 % group-bootstrap CI for clf. Clean-label rows are in `contrastive.md`.

| task | jina v3: clf [95 % CI] / knn | Stage 4: clf [95 % CI] / knn | 99 %? |
|---|---|---|---|
| D-ss F1 | 0.999 [0.998, 1.000] / 0.999 | 0.999 [0.998, 1.000] / 1.000 | yes |
| D-sp recall* | 1.000 [1.000, 1.000] / 1.000 | 1.000 [1.000, 1.000] / 1.000 | recall only |
| D-ps F1, pcap-only proto-q100 | 0.997 [0.995, 0.999] | 0.997 [0.992, 0.999] | yes |
| D-ps AUROC (proto) | 0.999 [0.997, 1.000] | 0.999 [0.995, 1.000] | yes |
| D-ps+ F1 | 0.999 [0.997, 0.999] / 0.995 | 0.999 [0.998, 1.000] / 0.998 | yes |
| F-ss fam2 | 0.972 [0.948, 0.980] / 0.957 | 0.971 [0.943, 0.981] / 0.966 | no |
| F-ss fam3 | 0.945 [0.781, 0.976] / 0.932 | 0.954 [0.807, 0.981] / 0.942 | no |
| F-pp fam2 | 0.922 [0.861, 0.962] / 0.910 | 0.932 [0.872, 0.969] / 0.930 | no |
| F-pp fam3 | 0.912 [0.713, 0.962] / 0.910 | 0.912 [0.799, 0.948] / 0.915 | no |
| F-sp fam2 | 0.910 [0.842, 0.952] / 0.910 | 0.922 [0.853, 0.960] / 0.931 | no |
| F-sp fam3 | 0.915 [0.763, 0.954] / 0.913 | 0.919 [0.805, 0.954] / 0.919 | no |
| F-ps fam2 | 0.946 [0.900, 0.961] / 0.913 | 0.949 [0.905, 0.962] / 0.957 | no |
| F-ps fam3 | 0.872 [0.667, 0.935] / 0.887 | 0.930 [0.750, 0.967] / 0.934 | no |
| R MRR s→p / p→s | 0.244 / 0.273 | 0.257 / 0.288 | no (L3 0.72 / 0.64) |

\* No benign pcaps: precision is 1 by construction.

S-camp, campaign-disjoint (3 seeds each):

| task | jina v3: clf [95 % CI] / knn | Stage 4: clf [95 % CI] / knn | 99 %? |
|---|---|---|---|
| D-ss F1 | 0.997 [0.994, 0.999] / 0.998 | 0.997 [0.994, 0.999] / 0.997 | close |
| D-sp recall* | 1.000 [1.000, 1.000] / 1.000 | 1.000 [1.000, 1.000] / 1.000 | recall only |
| D-ps F1, pcap-only proto-q100 | 0.992 [0.986, 0.995] | 0.994 [0.990, 0.997] | close |
| D-ps AUROC (proto) | 0.999 [0.998, 1.000] | 0.997 [0.991, 1.000] | yes |
| D-ps+ F1 | 0.997 [0.994, 0.999] / 0.990 | 0.996 [0.992, 0.998] / 0.986 | close |
| F-ss fam2 | 0.953 [0.937, 0.964] / 0.945 | 0.948 [0.925, 0.962] / 0.943 | no |
| F-ss fam3 | 0.878 [0.793, 0.932] / 0.878 | 0.887 [0.816, 0.933] / 0.881 | no |
| F-pp fam2 | 0.953 [0.895, 0.981] / 0.954 | 0.958 [0.905, 0.984] / 0.949 | no |
| F-pp fam3 | 0.907 [0.728, 0.960] / 0.922 | 0.942 [0.633, 0.978] / 0.875 | no |
| F-sp fam2 | 0.949 [0.882, 0.980] / 0.954 | 0.954 [0.895, 0.982] / 0.956 | no |
| F-sp fam3 | 0.920 [0.634, 0.979] / 0.901 | 0.837 [0.649, 0.970] / 0.824 | no |
| F-ps fam2 | 0.916 [0.881, 0.941] / 0.915 | 0.917 [0.869, 0.947] / 0.917 | no |
| F-ps fam3 | 0.845 [0.760, 0.904] / 0.858 | 0.854 [0.771, 0.909] / 0.856 | no |
| R MRR s→p / p→s | 0.266 / 0.284 | 0.230 / 0.260 | no (L3 0.49 / 0.44) |

On S-camp, the Stage 4 model loses about 8 points on F-sp fam3 (0.920 → 0.837). The S-rand gain on F-ps fam3 (+0.059) does not hold on S-camp (+0.009). The recommended full-phase model is therefore jina v3 with the proto-q100 threshold (`contrastive.md`, "Final config").

## 7. Error analysis

1. Most family errors are mirai predicted as gafgyt. Most of these misses have clean labels, so label noise does not explain them.
2. F-ps (pcap-trained, applied to binaries) misses 96 of 289 test mirai binaries (jina v3). The mirai pcap signal transfers poorly to the static view.
3. Tsunami has 12 test units, so the 3-family CIs are wide (for example [0.78, 0.98]).

## 8. Limits of this phase

1. Benign data is a sample: 10 000 iotfw train units (of 117 206), balanced by ISA, source and image group. iotmal: 10 000 train units.
2. iotfw has no m68k or sh4 units, and the test part has no x86_64. D-ss is also reported on the ISAs that have both classes.
3. No benign pcaps, so D-sp has no false-positive side; D-ss on the same threshold gives it.
4. hajime has no train member; it is open-set only.

## 9. Hand-off to the full-dataset phase

1. Use spec v1, the full mixed loss and jina v3 (rank 16, λ 0.5). Use the proto-q100 D-ps threshold. Do not use the Stage 4 model: on S-camp, F-sp fam3 drops from 0.920 to 0.837. The recipe is in `contrastive.md` "Final config".
2. Grow the benign side to the full iotfw pool (117 206 rows) and iotmal to the full selection (max 20 000). Keep split v2 groups and S-camp. Check H0 again after the views are built.
3. Keep the leakage controls of §3 and the D-ps proto-q100 threshold. Report D-sp with the no-negatives note.
4. Report family with 2 and 3 families, the clean-label rows, and hajime as open-set.
5. Expected cost: the views and xeval scale with the unit count; training cost depends on steps, not on the pool size (about 5–6 h per jina run on one GPU).
6. Open item: the Ghidra code atoms (S8c, S8d) for gafgyt vs mirai were not tested in this phase.
