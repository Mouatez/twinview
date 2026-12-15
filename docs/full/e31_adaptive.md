# E31 white-box adaptive attacker

Date: 2026-12-10. Work dir: `W=$WORK`. Logs: `$W/logs/e31/`.
Question: E23 tests only fixed edits (dummy flows, strip, UPX, OLLVM). E31 tests an attacker who knows the model.
The threat model is in `docs/full/threat_model.md`.

No sample was executed. Every edit is on atoms; the pipeline renders and embeds them again, exactly as in
training (`src/full/adv/score1.py`). The problem-space check edits copies of binaries with `objcopy` (binutils)
and re-extracts the atoms statically. The edited copies stay in a restricted dir and are never public.

## 1. Scorer and verification

`src/full/adv/score1.py` turns atoms into the masked text, the encoder embedding and the D-ss / family /
retrieval score of one run. On unedited texts of the S-rand s0 run it reproduces the stored embeddings
(cosine min 0.99999) and the stored D-ss predictions (agreement 1.000). So the attack scores are the same as the
run's own scores.

## 2. Targets and attacks

Targets: the S-rand v2 main runs, seeds s0..s2. Per seed, the paired test binaries with a fam3 family (344),
stratified by family. The attack uses the first 120 of this list and keeps the binaries that the run detects
(about 120 x the detection rate). All attacks on one run use the same binaries, so the attacks are paired. The
network attack uses 500 active test runs.

Budget: the cost of an attack is the number of TOKENS that it adds to the static text, not the number of items.
An item can be 1 token or 40 tokens, so an item budget is not fair across attacks. ASR is reported against a token
budget of 16, 32, 64, 128 and 256 tokens for every static attack, A0 included. Success is cumulative along the
attack path: a target counts at budget b when the goal is reached at any step that has added b tokens or fewer.
So the curves cannot go down when the budget goes up. Item-count curves are kept as a second view in the
metrics files.

Feasibility of an added item: the static extractor keeps each string once (over all S3 categories) and each
symbol once. An item that is already in the binary does not change a real binary, so the attacks never add it.

| id | view | edit set (feasible) | search |
|---|---|---|---|
| A1 | static | add benign strings (S3.path), symbols (S4.functions), dead imports (SB1.bag) from the iotfw train atoms | greedy, white box: at each step rank the candidates by the input-embedding gradient of the D-ss logit, re-score the top 16 exactly (embed the text with the item), add the item with the largest logit drop per added token |
| A2 | static | A1 + render-budget padding: 24 new benign path strings first, then 1 more per step (crowd the fair-share budget of the S3 group); the padding tokens count in the budget | same |
| A3 | static | A1 + feasible header edits (S1 osabi/flags) + strip (drop S4 symbols) | same |
| A4 | network | add k dummy flows (chosen protocol/port, N2/N3), k = 1..50 | greedy: the flow set that moves the pcap furthest from its own binary and own-family prototype; vs E23 random dummy flows |
| A0 | static | unconstrained token HotFlip: append the vocabulary tokens that most lower the D-ss logit (first order, 8 tokens per gradient pass) | reference, not feasible; same token budget |
| Ar | static | random new benign items from the same pool, same token budget | baseline for the adaptive gain |

Goals: G1 malware scored benign by D-ss (at the calibrated threshold); G2 wrong family (fam3 k-NN); G3 broken
cross-view link (retrieval and F-pp; the network attack A4).

## 3. Results

Aggregate: `docs/full/full/e31.json` (`src/full/adv/agg.py`), T11, F17. Mean ± SD over the 3 seed runs; per seed
about 118 attacked binaries (the detected ones among the first 120 targets).

ASR G1 (the malware is scored benign by D-ss at the calibrated threshold) against the token budget:

| attack | 16 tok | 32 tok | 64 tok | 128 tok | 256 tok | median tokens to G1 |
|---|---:|---:|---:|---:|---:|---:|
| A1 add benign items (greedy) | 0.306±0.058 | 0.430±0.039 | 0.478±0.042 | 0.531±0.013 | 0.559±0.015 | 15±5 |
| A2 = A1 + padding | 0.000 | 0.000 | 0.000 | 0.000 | 0.475±0.022 | 161±31 |
| A3 = A1 + header edits + strip | 0.348±0.029 | 0.458±0.063 | 0.593±0.089 | 0.686±0.082 | 0.739±0.071 | 19±3 |
| Ar random benign items | 0.042±0.031 | 0.124±0.069 | 0.250±0.065 | 0.371±0.032 | 0.453±0.043 | 59±15 |
| A0 token HotFlip (reference) | 0.003±0.005 | 0.025±0.022 | 0.082±0.042 | 0.225±0.023 | 0.331±0.025 | 96±24 |

ASR G2 (wrong fam3 family) at 256 tokens: A1 0.286±0.070, A2 0.216±0.032, A3 0.410±0.009, Ar 0.292±0.021,
A0 0.202±0.040. Network A4 (G2 for F-ps, dummy flows): greedy 0.044 / 0.075 / 0.150 / 0.189 / 0.217 at 1 / 5 /
10 / 20 / 50 flows, random dummy flows (E23 style) 0.032 / 0.039 / 0.069 / 0.107 / 0.123.

Findings:
1. The white-box attacker is strong. With 16 added tokens (about 2 to 4 benign strings or symbols) A1 makes 31 %
   of the detected malware pass D-ss; at 256 tokens 56 %. A3 (also strip the symbols and set benign header values)
   reaches 74 %. These edits keep the binary working: they add data or remove symbols.
2. The adaptive gain over random is large at small budgets. At 16 tokens A1 is 0.31 and Ar is 0.04; at 64 tokens
   0.48 vs 0.25; at 256 tokens 0.56 vs 0.45 (gain 0.106). The greedy needs a median of 15 tokens, random 59.
3. Random benign items are not harmless. Ar reaches 0.45 at 256 tokens: adding benign content alone moves the
   score toward benign. E23 (fixed edits) did not test this.
4. Padding alone is expensive. A2 spends more than 128 tokens on its upfront padding (24 path strings) before
   any targeted item, so it has no success below 128 tokens and does not beat A1 at 256 tokens.
5. A0 is not an upper bound. The token HotFlip appends single vocabulary tokens chosen by a first-order gradient;
   they pass through the fair-share render budget and move the logit less than whole benign items. At every budget
   A0 < Ar < A1. The plan's sanity check "A0 ≥ A1" therefore fails, and the reason is the attack design, not a
   bug: the strongest attack in this study is the feasible A3.
6. The family goal G2 is harder. The greedy optimises the D-ss logit, so its family flip rate (0.29) is not above
   random (0.29); A3 flips 41 %, probably
   because the strip removes the symbols, which carry family information. The network
   attack A4 flips the F-ps family for 22 % of the runs with 50 dummy flows (random flows: 12 %).

## 4. Mitigation

The encoder is trained again on S-rand v2 with benign-item injection and padding on the static malware views
(`xv_views.py --inject 0.5`, 3 seeds, recipe jv3, 1500 steps). Then A1–A3 run again on the mitigated runs.

Clean test metrics (xeval test pass, the downstream model chosen on val as in T03):

| metric | undefended | mitigation |
|---|---:|---:|
| D-ss AUROC | 1.000±0.000 | 1.000±0.000 |
| D-ss F1 | 0.999±0.001 | 0.999±0.000 |
| F-ss (fam3) | 0.939±0.008 | 0.950±0.004 |
| F-ps (fam3) | 0.875±0.021 | 0.829±0.075 |
| F-pp (fam3) | 0.922±0.011 | 0.908±0.021 |
| R s→p MRR | 0.250±0.007 | 0.251±0.005 |
| R p→s MRR | 0.278±0.005 | 0.279±0.003 |

ASR G1 after the mitigation (64 / 256 tokens; undefended in brackets): A1 0.318 / 0.506 (0.478 / 0.559),
A2 0.000 / 0.084 (0.000 / 0.475), A3 0.373 / 0.657 (0.593 / 0.739). Median tokens to G1:
A1 38 (15), A3 50 (19).

The mitigation costs no clean accuracy (all changes are within the seed SD). It removes the padding attack
(A2 0.48 → 0.08), because the training saw padding. Against the targeted item attacks it helps only a little: the
attacker needs about 2.5x more tokens, but at 256 tokens A1 still succeeds on 51 % and A3 on 66 %. Injection of
random benign items does not teach invariance to the items that a white-box attacker selects.

## 5. Transfer and problem space

Transfer (black box): the final adversarial texts (256 tokens) of each seed run are scored by the other two seed
encoders with their own D-ss heads (`src/full/adv/transfer.py`, 6 source/target pairs per attack). Transfer ASR G1:
A1 0.452±0.069 (white box 0.559), A3 0.526±0.124 (white box 0.739). So most of the evasion transfers to an
encoder that the attacker does not know (seed change only; the same recipe and data).

Problem space (`src/full/adv/problem_space.py`, run `adv-problem-v3/` of the s0 run): 200 targets, 89 of them
give a copy and a valid extraction (the same 89 as before). For each binary, 16 benign path strings are added
with `objcopy --add-section` and 16 benign function symbols with `objcopy --add-symbol` to a copy; the static atoms
are extracted again with the normal pipeline (`extract_static`, `bridge`, `atoms.static_atoms`). No sample was
executed.

| check | value |
|---|---:|
| injected strings found again (S3) | 1.000 |
| injected symbols found again (S4.functions) | 0.965 |
| D-ss logit equal (|diff| ≤ 1e-4), atom-level edit vs real edit | 0.820 |
| same D-ss decision (detected or not), atom-level vs real | 1.000 |
| mean / p95 / max |logit diff| | 0.065 / 0.387 / 1.975 |
| logit equal when the atom-level edit also takes SB3.shape and S3.credential from the real extraction | 1.000 |

Two faults of the first check version were found and fixed: (1) it injected S3.other strings, which spec_v1 does
not render, so nothing was found again (found rate 0.0); (2) an added item that is already in the binary is kept
once by the extractor, but the atom-level edit counted it twice. Fault (2) also affected the attacks, so all attack
runs were repeated with the deduplicated edit set (the old outputs are kept as `_failed-dup-adv-v2-*`).

Per atom group: the S3 string and S4 symbol edits are exactly feasible (the re-extracted atoms are equal to the
atom-level edit). Two groups change as a side effect of the added bytes, and the atom-level model does not include
this: SB3.shape (the count profile of the XOR-0x22 decoded strings of the whole file; 49 of 89 binaries cross a
count bin) and S3.credential (26 of 89). With these two groups taken from the real extraction, the score is equal
for all 89 binaries. The side effects never change the detection decision in this check. A1 and A3 edits that
remove symbols (strip) are feasible with `strip`; the header edits of A3 (osabi, flags) are byte edits of the
ELF header that the check does not repeat.

## 6. Defences (E32)

Date: 2026-12-12. Code: `src/full/adv/defend.py`, `scripts/e32_run.sh`, `scripts/e32b_run.sh`,
`scripts/e32_cpu.sh`. The E31 results show two causes of the evasion: (1) D-ss scores one mean-pooled embedding,
so added benign items pull the mean to the benign side; (2) the render step (shared fair-share budget, position
order, token cut) lets added items push real items out of the text. E32 tests defences against these causes. The
attacker knows the defence, its weights and its threshold (white box) and re-scores every candidate exactly
through the defended scorer.

Defences:

| id | idea | detail |
|---|---|---|
| D1 | monotone item detector | Every masked static item of a unit (about 214 per unit, 324 k unique item texts) is embedded alone with the run encoder. An item head (LR) gives an item probability; item labels from the fit units: the class-balanced malware rate of the item. Unit score = logistic with weights ≥ 0 on monotone features (top-1/3/10 mean, log(1 + number of items with p ≥ 0.5 … 0.99)). Adding an item can never lower the score, and no render cut applies. Threshold on cal (max F1). |
| D1g | max over groups | One embedding per atom group (the group rendered alone), one LR head, unit score = max over the groups. Not strictly monotone (an item added to a group changes that group text). |
| D2 | robust rendering | A fixed token cap per group (the mean clean fair share on the train units: S1 60, S3 233, S4 157, SB1 161, SB2 292, SB3 120) and rarity order inside a group (document frequency in the iotfw train units, rare first). Inference only: the texts are rendered again and embedded with the unchanged encoder; the LR and the k-NN galleries are refit on the fit units. |
| D1+D2 | OR | detected when D1 ≥ t1 or D2 ≥ t2; t1 at 1 % FPR on the cal iotfw units (a cheap monotone floor), t2 the D2 cal max-F1 threshold. |
| D-ss ∨ D1 | OR | the same OR with the unchanged D-ss: the normal detector plus a monotone floor. |
| mitigation + D1 | | D1 on the encoders trained with benign-item injection (E31 §4). |

Design steps that failed (kept as traces):
- D1 v0 (`def-d1/` of s0): every item gets the unit label, unit score = mean of the top-m item probabilities.
  Test F1 0.871, iotfw FPR 0.227. Most items of malware (libc symbols, common paths, header values) also occur in
  firmware, so the item labels are very noisy.
- D1 v1: item label 1 only for items never seen in iotfw fit units (10 987 of 323 870 items). FPR 0.030, but
  recall 0.756.
- The first OR combinations chose the combined threshold c by max F1 on cal. c came out at 1.6–2.3, so the D1
  part could never fire alone, and the combination was the base detector with a stricter threshold. The OR now
  uses c = 1 and the 1 %-FPR D1 threshold. No attack ran on the first combinations.

D2 retrain rule (plan): retrain with the D2 text only if the D2 clean D-ss F1 drops by more than 0.005 or F-ss by
more than 0.02. D2 does not lose clean accuracy (below), so there is no retrain.

Results (`docs/full/full/e31.json`, section `defences`; T11, T12, F17). Mean ± SD over the 3 seed runs.

Clean metrics (S-rand v2 test, 4 564 malware vs 3 000 iotfw; F1, recall and FPR at the cal threshold; one
definition for every row, `defend.py`):

| defence | F1 | AUROC | recall | FPR iotfw | TPR@1%FPR | F-ss |
|---|---:|---:|---:|---:|---:|---:|
| none (D-ss) | 0.999±0.001 | 1.000 | 0.998 | 0.001 | 1.000 | 0.919 |
| D1 | 0.835±0.034 | 0.862 | 0.752 | 0.076 | 0.603 | 0.919 |
| D1g | 0.993±0.004 | 0.999 | 0.992 | 0.010 | 0.993 | 0.919 |
| D2 | 0.999±0.000 | 1.000 | 0.999 | 0.002 | 1.000 | 0.942 |
| D1+D2 | 0.997±0.001 | 1.000 | 0.999 | 0.006 | 0.999 | 0.942 |
| D-ss ∨ D1 | 0.998±0.001 | 1.000 | 0.999 | 0.005 | 0.999 | 0.919 |
| mitigation | 0.999±0.001 | 1.000 | 0.998 | 0.001 | 1.000 | 0.946 |
| mitigation + D1 | 0.823±0.009 | 0.872 | 0.735 | 0.080 | 0.624 | 0.946 |

ASR G1 against each defence (the attacker knows the defence; 64 / 256 added tokens; median tokens to G1 in
brackets). The targets are the detected binaries of the first 120 targets; for D1 that is about 76 per seed,
for the other rows about 118–120.

| defence | A1 | A2 | A3 | Ar |
|---|---:|---:|---:|---:|
| none (E31) | 0.478 / 0.559 (15) | 0.000 / 0.475 (161) | 0.593 / 0.739 (19) | 0.250 / 0.453 (59) |
| D1 | 0.000 / 0.000 | 0.000 / 0.000 | 0.025 / 0.025 (0) | 0.000 / 0.000 |
| D1g | 0.009 / 0.020 (101) | 0.000 / 0.014 (176) | 0.020 / 0.057 (83) | 0.000 / 0.000 |
| D2 | 0.558 / 0.633 (11) | 0.000 / 0.542 (131) | 0.758 / 0.844 (16) | 0.336 / 0.486 (41) |
| D1+D2 | 0.436 / 0.439 (7) | 0.000 / 0.436 (129) | 0.494 / 0.503 (8) | 0.328 / 0.419 (37) |
| D-ss ∨ D1 | 0.396 / 0.424 (12) | 0.000 / 0.388 (157) | 0.458 / 0.494 (10) | 0.239 / 0.391 (51) |
| mitigation (E31) | 0.318 / 0.506 (38) | 0.000 / 0.084 (237) | 0.373 / 0.657 (50) | – |
| mitigation + D1 | 0.000 / 0.000 | 0.000 / 0.000 | 0.036 / 0.036 (0) | 0.000 / 0.000 |

G2 (wrong family) at 256 tokens: D1 0.03–0.10, D1g 0.19–0.33, D2 0.15–0.38, D1+D2 0.14–0.29, D-ss ∨ D1 0.22–0.38
(the family path does not change with D1 and D1g; the greedy optimizes G1).

The D1g row uses a D1g-specific candidate filter (`--defence d1gx`): the attacker targets the editable group
(S3, S4 or SB1) with the highest probability and ranks the candidates by the gradient of the D1g group head on
that group text; the exact re-score goes through the max over groups. A first D1g run with the base D-ss gradient
as the filter gave lower ASR (A1 0.006, A3 0.020 at 256 tokens; T11 "D1g (base-gradient filter)"). Search-free
bound (`defend.py d1gbound`): an add-only attacker can change only S3, S4 and SB1; if another group is at or above
the threshold, no search can evade. This bound is 0.096 ± 0.013 of the detected targets for add-only attacks and
0.167 ± 0.047 for A3 (which also edits S1 and strips S4). The observed ASR is far below the bound.

Checks:
1. Monotonicity of D1: 200 units (malware targets and iotfw test units), 32 random benign items added one by one:
   6 400 checks, 0 violations (`def-mono-2/` of s0). By construction (non-negative weights on features that can
   only rise), no add-only attack can lower the D1 score; the attacks confirm it (A1, A2, Ar: ASR 0).
2. A3 removal analysis (`defend.py a3remove`, removal edits alone at 0 added tokens): D1 is evaded by the strip
   for 2.1 % and by the header edits for 0.4 % of the detected targets (both: 2.5 %, the same as the A3 ASR);
   D-ss ∨ D1 by the header edits for 1.7 %; D1+D2 by the header edits for 0.5 %.
3. Problem space (s0, the 89 edited binary copies of `adv-problem-v3`, every defence): the decision of the
   real edited copy equals the atom-level decision for all 89 binaries for D1, D1g, D2, D1+D2 and D-ss ∨ D1. The
   score is equal for 89–99 % of them (D1g 98.9 %); with SB3.shape and S3.credential taken from the real
   extraction, it is equal for all (as in §5).
4. Recompute: ASR, median and mean tokens of all 105 attack dirs (E31 `adv-v2-*` and E32 `adv-e32-*`) computed
   again from the per-target paths: 3 360 values, 0 differences (`$W/runs/2026-12-13-0159-e32-recompute-adv/`).
   D1 fit, clean eval and the OR combinations run a second time give identical outputs.

Findings:
1. D1g is the best defence. It costs 0.006 F1 and 0.009 FPR on clean data, and against an adaptive attacker
   that knows it, the ASR at 256 tokens falls from 0.56 to 0.02 (A1) and from 0.74 to 0.06 (A3). The reason is
   the structure: the max over groups cannot be lowered by items added to one group when another group alone is
   above the threshold, and dilution inside one group is hard. D1g is not strictly monotone; the search-free bound
   (0.10 / 0.17) is the honest worst case for add-only and A3 attacks with these feasible edits.
2. D1 gives the guarantee (add-only ASR 0, A3 ASR 0.025), but its clean cost is high (F1 0.835, FPR 0.076). A
   detector that only uses "malware evidence is present" cannot use benign evidence, and most malware items also
   occur in firmware.
3. D2 alone does not help; it makes the attack easier (A1 0.63, A3 0.84 at 256 tokens). A possible reason: the fixed
   group caps and the new order change the texts that the encoder sees (it was not trained on them), and the
   attacker still chooses which benign items fill the rest of each group cap. We did not test this further.
4. A monotone floor with a cheap OR (D-ss ∨ D1, D1+D2; D1 at 1 % FPR) keeps the clean metrics (F1 0.997–0.998)
   and lowers the ASR by a quarter to a third (A1 0.56 -> 0.42, A3 0.74 -> 0.49). The floor catches only the malware
   that D1 detects at 1 % FPR (TPR about 0.60).
5. The mitigation encoder does not change these conclusions: mitigation + D1 behaves like D1.
6. Retraining with the D2 text is not needed: D2 keeps the clean metrics (rule: F1 drop > 0.005 or F-ss drop >
   0.02).

## 7. Traces

Each attack output is a sub dir of the attacked run (seed runs `*-xv-f-srand-jv3-s{0,1,2}`, mitigation runs
`*-xv-f-srand-mit-jv3-s{0,1,2}`):
- `adv-prep/`: targets, target atoms, the benign-item pool.
- `adv-v2-<attack>/` (reported): `config.json` (args, git commit), `metrics.json`, `log.jsonl.gz` (the full path
  of each target: tokens, items, logit, probability, decision, family at every step), `adv_texts.jsonl.gz` and
  `transfer.json` for A1/A3.
- `adv-A4/`: the network attack.
- `adv-problem-v3/` (reported problem-space check; the restricted binary copies stay on the GPU server).
- E32: `def-items/` (item embeddings), `def-d1*/` (D1 head, aggregator, item probabilities, unit scores, cal,
  metrics), `def-d1g/`, `def-eval*/`, `def-d1d2*/`, `def-dssd1*/`, `def-mono*/`, `def-a3remove-*/`,
  `def-d1gbound/` in the S-rand and mitigation run dirs; the D2 run dirs `*-xv-e32-d2-f-srand-jv3-s{0,1,2}`; the
  attacks `adv-e32-<defence>-<attack>/`; the defended problem-space checks `adv-e32-problem-<defence>/`; the
  shared item table `$W/data/full/e32/`. Kept as traces: `def-d1/` and `def-d1-2/` of s0 (D1 v0, v1),
  `def-d1d2/`, `def-dssd1/` (first combination rule), `_failed-pickle-adv-e32-*` (empty dirs of jobs that failed
  to load the aggregator). Logs in `$W/logs/e32/`.
- Kept as traces only: `adv-A0..Ar/` and `adv-problem/`, `adv-problem-v2/` (first versions: item budget, no exact
  re-score, S3.other injection); `_failed-dup-adv-v2-*` and `_failed-killed-adv-v2-*` (stopped runs before the
  dedup fix or killed duplicates). The public release holds only the 3 `_failed-killed-adv-v2-*` dirs of the s1 and
  s2 mitigation runs (with their truncated logs); the other `_failed*` dirs are not in it.
Recompute: the 6 xeval passes (val, test) of the 3 mitigation runs were computed again from the saved embeddings
(`recompute.py run --select all --name-re ^xv-f-srand-mit-jv3`, `$W/runs/2026-12-11-2133-e31-mit-recompute/`):
6/6 identical, 20 430 values, 0 differences, the same preds files. Logs in `$W/logs/e31/`.
