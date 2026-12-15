# Feature catalogue (study, draft)

Status: F1/F2 done (2026-12-03); Spec v1 in §5.
Code: `src/full/study/atoms.py` (atoms, masks, tokens, text), `src/full/study/probes.py` (F1, F2, decision rule).
Inputs: the P1 feature JSON (`data/build/`), D-small (`data/study/dsmall.json`, study-train + study-val only).

## 1. Atoms

An atom is one ablation unit. Each atom gives:
- a token list for the hashed bag-of-tokens probe (2^18 buckets; the token has the atom name as prefix; numbers are binned to 2 significant digits),
- items (group, key, value) for the jina text (json format, fair-share token budget of `src/feas/serialize.py`).

Group-level ablation uses all atoms of a group. Field-level ablation is done only for S1, S3 and N2.
N9 is one group with alternative variants; the group default is `N9a.k64` (header lines, first 64 kept packets, remote IP /16).

| atom | view | group | source | type | cost per sample | leakage hypothesis |
|---|---|---|---|---|---|---|
| S1.machine | static | S1 | ELF header (pyelftools) | categorical | <1 ms | ISA = corpus mix (iotfw ISA balance differs) |
| S1.endian | static | S1 | ELF header (pyelftools) | categorical | <1 ms | low |
| S1.class | static | S1 | ELF header (pyelftools) | categorical | <1 ms | low |
| S1.type | static | S1 | ELF header (pyelftools) | categorical | <1 ms | low |
| S1.osabi | static | S1 | ELF header (pyelftools) | categorical | <1 ms | toolchain |
| S1.flags | static | S1 | ELF header (pyelftools) | categorical | <1 ms | ABI flags = toolchain |
| S1.entry | static | S1 | ELF header (pyelftools) | categorical | <1 ms | toolchain base address |
| S1.interp | static | S1 | ELF header (pyelftools) | categorical | <1 ms | dynamic loader path = toolchain and firmware build |
| S1.linkage | static | S1 | ELF header (pyelftools) | categorical | <1 ms | P0: link type alone AUROC 0.977 |
| S1.stripped | static | S1 | ELF header (pyelftools) | categorical | <1 ms | build habit per source |
| S1.has_shdr | static | S1 | ELF header (pyelftools) | categorical | <1 ms | low |
| S1.size | static | S1 | ELF header (pyelftools) | numeric bin | <1 ms | size distribution differs per corpus |
| S2.names | static | S2 | section headers | set | <10 ms | toolchain sections (.comment, .note) |
| S2.sizes | static | S2 | section/segment headers | numeric bins | <10 ms | size per corpus |
| S2.entropy | static | S2 | section/segment bytes | numeric bins | <10 ms | packing per corpus |
| S3.ip | static | S3 | printable strings | string set | ~25 ms | C2 IP: cross-view shortcut (L3) |
| S3.domain | static | S3 | printable strings | string set | ~25 ms | C2 domain: cross-view shortcut (L3) |
| S3.url | static | S3 | printable strings | string set | ~25 ms | C2 URL: cross-view shortcut |
| S3.shell | static | S3 | printable strings | string set | ~25 ms | low |
| S3.credential | static | S3 | printable strings | string set | ~25 ms | family dictionaries (label leak L4) |
| S3.user_agent | static | S3 | printable strings | string set | ~25 ms | low |
| S3.path | static | S3 | printable strings | string set | ~25 ms | build paths (source) |
| S3.format | static | S3 | printable strings | string set | ~25 ms | libc printf formats (source) |
| S3.other | static | S3 | printable strings | string set | ~25 ms | family names in banners (L4); libc strings (source) |
| S3.xor | static | S3 | strings after XOR 0x22 | string set | ~25 ms | Mirai-only artefact (L4) |
| S4.functions | static | S4 | symbol table | name set | ~20 ms | family names in symbols (L4) |
| S4.objects | static | S4 | symbol table | name set | ~20 ms | libc objects (source) |
| S4.needed | static | S4 | dynamic section | name set | ~20 ms | libc so name = link type (source) |
| S5.mode | static | S5 | disasm mode (symbols / entry / unsupported) | categorical | <1 ms | source: mode symbols = 68 % iotfw; sh4 always unsupported (ISA proxy) |
| S5.hist | static | S5 | capstone disasm | count bins | ~20 ms | compiler idioms (source) |
| S5.insn | static | S5 | capstone disasm, normalized | token set | ~20 ms | libc code (L1 overlap) |
| S5.ngram | static | S5 | opcode 3-grams | token set | ~20 ms | compiler idioms (source) |
| S6.bytes | static | S6 | byte statistics | numeric bins | ~15 ms | packing per corpus |
| S7.packer | static | S7 | UPX checks | flags | ~5 ms | packing per corpus |
| S8a.decomp | static | S8 | Ghidra pseudo-C, entry + top functions | text | ~30 s | libc code |
| S8b.pcode | static | S8 | Ghidra P-code op histogram | count bins | ~30 s | compiler idioms |
| S8c.callgraph | static | S8 | Ghidra call graph stats + library calls | bins + names | ~30 s | library call names = link type |
| S8d.strrefs | static | S8 | Ghidra string references per function | string set | ~30 s | C2 strings (L3) |
| S9.tool | static | S9 | .comment, GCC/libc version tags, build paths | string set | ~5 ms | toolchain = corpus source (L2); mask 'tool' |
| N1.dns | network | N1 | DNS queries and answers | name set | P1 | C2 domain: cross-view shortcut |
| N2.raw | network | N2 | raw endpoints | ip/port set | P1 | C2 IP: cross-view shortcut (L3) |
| N2.masked | network | N2 | /16 endpoints | net/port set | P1 | C2 net: shortcut (weaker) |
| N2.scan | network | N2 | scan summary | port set | P1 | low |
| N3.mix | network | N3 | protocol and port mix | shares | P1 | low |
| N4.flows | network | N4 | flow counts | numeric bins | P1 | run length (sandbox) |
| N5.http | network | N5 | HTTP requests | string set | P1 | C2 host/URL shortcut |
| N5.telnet | network | N5 | telnet payload | string set | P1 | credentials = S3 credential match |
| N5.c2 | network | N5 | TCP C2 payload | hex/text | P1 | C2 IP + payload shortcut |
| N5.udp | network | N5 | UDP payload | hex/text | P1 | low |
| N6.timing | network | N6 | timing statistics | numeric bins | P1 | sandbox time base (ts mask) |
| N7.tags | network | N7 | behaviour tags (behaviour.py) | flags | P1 | low |
| N8.seq | network | N8 | size and direction of the first 32 kept packets | sequence | row store | low |
| N9a.k16 | network | N9 | packet text N9a.k16 (pkttext.py) | text lines | row store | low |
| N9a.k64 | network | N9 | packet text N9a.k64 (pkttext.py) | text lines | row store | low |
| N9a.k256 | network | N9 | packet text N9a.k256 (pkttext.py) | text lines | row store | low |
| N9a.flow | network | N9 | packet text N9a.flow (pkttext.py) | text lines | row store | low |
| N9b.k64 | network | N9 | packet text N9b.k64 (pkttext.py) | text lines | row store | low |
| N9c.k64 | network | N9 | packet text N9c.k64 (pkttext.py) | text lines | row store | low |
| N9a.k64.ipraw | network | N9 | packet text N9a.k64.ipraw (pkttext.py) | text lines | row store | remote IPs = shortcut (ipraw) |
| N9a.k64.ipdrop | network | N9 | packet text N9a.k64.ipdrop (pkttext.py) | text lines | row store | low |
| SB1.bag | static | SB1 | syscall names at svc/syscall/trap sites + syscall-wrapper imports | name set | ~50 ms | dynamic binaries: imports only (link type) |
| SB1.seq | static | SB1 | order-2 sequence of the resolved syscall sites | bigram set | ~50 ms | static binaries only (link type) |
| SB2.net | static | SB2 | ports and AF/SOCK constants before socket-call sites | token set | ~50 ms | port of a C2 (no IP) |
| SB3.shape | static | SB3 | count/length profile of the XOR 0x22 strings, content masked | count bins | ~20 ms | Mirai-only artefact |
| SB4.pcode | static | SB4 | Ghidra P-code op 3-grams per function (Ghidra subset) | share bins | ~20 s | compiler idioms |
| NB1.seq | network | NB1 | ordered behaviour events of a run + bigrams | event sequence | row store | low |

Notes:
- S3 categories come from `extract_static.categorize`. `format` is a new split of `other` (strings with a printf conversion). Strings that match the toolchain regex go to S9, not to S3.
- S5 `mode` is `symbols`, `entry` or `unsupported`. `symbols` is 68 % iotfw, and sh4 is always `unsupported` (P1 review). So S5.mode is a source and ISA proxy.
- S9 comes from a small extractor (`atoms.py s9`): the `.comment` section (pyelftools) and a regex over all printable strings of the binary. The P1 S3 lists keep only the first 150 `other` strings, so they miss most `.comment` strings. iotmalx unpacked samples use the S3 fallback.
- S8 exists only for the Ghidra subset of D-small (about 3 000 samples). The S8 comparisons use that subset only (`@gh` sets).
- Bridge atoms (`src/full/study/bridge.py`, static analysis only): SB1 finds syscall sites by byte patterns and reads the number register with a capstone backward scan (immediate or pc-relative literal). The number maps to the Linux name of the ISA (strace 6.12 tables, `syscalls.json`) and to a canonical name (stat64 → stat, mmap2 → mmap, socketcall subcalls → socket names). Dynamic binaries add their syscall-wrapper imports (also from PT_DYNAMIC when the section headers are missing). SB2 finds the socket wrappers (symbols, or the nearest call target before a socket syscall site) and reads the immediates of the 16 instructions before each call: well-known ports (raw or htons byte-swapped) and small constants (0–20, 255). Values above 0xffff are dropped, so no IPv4 address enters. UPX-packed samples are decompressed with a static `upx -d`. SB4 comes from a second Ghidra pass (`data/study/ghidra_pc`, `--topn 0`). NB1 lists each behaviour event once, in the order of its first packet (dns, scan-<proto>/<port>, telnet-auth, http-req, c2-syn/est/send/recv, flood-<proto>).
- SB1 coverage (D-small, `bridge.py check`): the resolve share of syscall sites is 0.84–0.97 for static paired and iotmal (sh4 0.24), 0.52–0.69 for msrc. Dynamic iotfw binaries have almost no sites; their SB1 comes from the imports. So SB1 differs in kind between static and dynamic binaries, and the matched-subset detection (detM) is the check.
- In the P1 row store, a payload after the first 384 bytes of a flow direction is `00` only. N9b and N9c show `<cut>` for these packets.

## 2. Masks

| mask | removes |
|---|---|
| c2 | IPv4, domain names and URLs in S3, S8, N1 (names, answers dropped), N2 (IP, /16 net), N5 (text; the payload hex is dropped), N9 |
| ports | port numbers in N2, N3, N5, N9 |
| ts | absolute timestamps: N6 first_packet_s, last_packet_s |
| alias | family names and aliases of `labelleak.py` (L4) → `<fam>` in S3, S4, S8, S9, N1, N5, N9 (the telnet payload of Mirai holds `/bin/busybox MIRAI`-style names) |
| tool | S1 interp and linkage; S2 toolchain sections and the interp/dynamic segments; S3 toolchain strings; S4 interp, needed, libc version symbols; S8 library calls with a toolchain marker; S9 in full |

The masks reuse `src/full/texts.make_filter()` for S1–S4 and N1–N6.

## 3. Probes and decision rule

See the docstring of `src/full/study/probes.py`. Short form:
1. F1: 5 CV seeds x 5 folds on study-train + study-val. Folds are grouped by nd_group; for iotfw and msrc the group is the union of nd_group and TLSH ≤ 30 single linkage between D-small units (`groups.py --scope dsmall`, `data/study/groups_tlsh30_dsmall.csv`). Tasks: famP, famM, detM (matched on ISA x linkage x stripped x size bin), detA, detH (iotfw source holdout), loaoD/loaoP/loaoM (leave one ISA out, m68k + sh4 = one part; lr only), famN, ret (CCA s2n MRR, same-ISA gallery, active runs). Probes: LR and LightGBM on hashed tokens.
   Every set has the base masks (static c2 + tool + alias, network c2 + alias). `@raw` sets have no mask; `:<flags>` sets are mask variants.
2. Gain of a unit = metric(with) - metric(without), with a 95 % cluster-bootstrap CI over nd_group.
3. Leakage score: `data/study/leak_scores.csv` when it exists, else the F1 gap detA - detM of the only-one set. Threshold 0.15.
4. Rule: keep (gain CI > 0, leak below threshold); keep masked (gain, leak above threshold); drop (no gain).
5. F2: frozen jina embeddings (json, budget 512; 1024 also when S8 or N9 is in the set) of the candidate sets, with the same tasks and probes.

## 4. Results

Date: 2026-12-03. Work dir: `$WORK`. Atoms: `data/study/atoms_v2` (with SB1–SB4, NB1).

| step | run dir (`runs/`) | note |
|---|---|---|
| groups | `2026-12-03-*-study-groups` | `groups_tlsh30*.csv`, see "CV groups" |
| Ghidra SB4 pass | `data/study/ghidra_pc` | 3000/3000, 39 analysis timeouts |
| F1 | `2026-12-03-0915-study-f1-v2` | 139 sets, 1119 jobs, 0 failed; iotfw + msrc TLSH groups |
| F1 famM, loaoM | `2026-12-03-0959-study-f1-v2-famM` | 231 jobs; msrc group = build target |
| decide | `2026-12-03-0915-study-f1-v2/decision.json` | `--override` takes famM and loaoM from the run above |
| F2 | `2026-12-03-1032-study-f2-v2` | 8 candidates x 2 views x budgets 512, 1024; GPUs 0–3 |
| final, spec | `2026-12-03-1032-study-f2-v2/{top_sets,spec_v1}.json` | also `data/study/{top_sets,spec_v1}.json` |

Failed or replaced runs: `2026-12-03-0830-study-f1-v2` stopped on the first finished job (`ValueError: Found array with 0 feature(s) (shape=(6538, 0)) while a minimum of 1 is required by LGBMClassifier`, a set that the tool mask empties); commit 643a411 fixes it. `2026-12-02-1832-study-f1-main` and `…-1853-study-f1-s8` stopped after 7 of 587 jobs (not detached).

### CV groups

1. TLSH ≤ 30 single linkage over all iotfw rows (117 206) makes one giant component: 330 → 28 groups, and 2486 of the 3000 D-small iotfw are in one group. This does not allow a 5-fold CV.
2. Linkage only between D-small units: iotfw 279 → 150 groups (129 merged, largest 693). This is the iotfw group of the study.
3. msrc: TLSH linkage puts 1008 of 1064 msrc into one group (36 → 3), and famM breaks. The msrc group is the build target of `msrc.meta.db` (source tree + binary, 46 targets, 38 in D-small; one group over ISA and opt level).
4. Group file of F1 famM/loaoM, F2 and later runs: `data/study/groups_tlsh30_dsmall_msrctarget.csv`. The main F1 run used `groups_tlsh30_dsmall.csv` (msrc in 3 groups) for the other tasks; only famM and loaoM use msrc, so the detection tasks change little.

### F1 (hashed tokens, best probe, mean of 5 seeds)

| set | famP | famM | detM | detA | detH | loaoD | loaoP | loaoM | ret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S.full (base masks) | 0.974 | 0.507 | 0.981 | 0.991 | 0.999 | 0.994 | 0.668 | 0.369 | 0.253 |
| S.full@raw (no mask) | 0.968 | 0.508 | 0.982 | 0.989 | 0.999 | 0.990 | 0.668 | 0.383 | 0.290 |
| S.only-SB (SB1–SB3) | 0.973 | 0.517 | 0.994 | 0.994 | 0.998 | 0.994 | **0.898** | 0.418 | 0.298 |
| S.only-SB1 | 0.897 | 0.509 | 0.994 | 0.992 | 0.992 | 0.989 | 0.702 | 0.428 | 0.262 |
| S.only-S3 | 0.858 | 0.523 | 0.993 | 0.998 | 0.998 | 0.996 | 0.649 | 0.443 | 0.292 |
| S.only-S5 | 0.899 | 0.389 | 0.953 | 0.966 | 0.980 | 0.850 | 0.505 | 0.246 | 0.203 |
| S.-SB (without bridge) | 0.941 | 0.502 | 0.979 | 0.985 | 0.998 | 0.985 | 0.610 | 0.352 | 0.249 |
| S.full@gh | 0.974 | 0.512 | 0.972 | – | 0.997 | 0.989 | 0.658 | 0.403 | – |
| S.full+S8@gh | 0.964 | 0.519 | 0.982 | – | 0.997 | 0.992 | 0.669 | 0.407 | – |
| S.full+SB4@gh | 0.970 | 0.513 | 0.982 | – | 0.997 | 0.987 | 0.657 | 0.415 | – |

| set | famN | ret |
|---|---:|---:|
| N.full (c2 + alias) | 0.974 | 0.253 |
| N.full@raw | 0.977 | 0.290 |
| N.only-N2 | 0.966 | 0.283 |
| N.only-NB1 | 0.662 | 0.095 |

1. The bridge atoms are the main new result. SB1–SB3 alone give the best cross-ISA family value (loaoP 0.898 vs 0.668 for S.full) and the best retrieval of the static sets. Their detection gap detA − detM is 0.000.
2. The base masks (c2, tool, alias) cost nothing within the CI on the static tasks. The C2 mask costs retrieval MRR 0.036 (CI 0.026–0.047): this is the C2 shortcut of L3. The alias mask costs nothing (N.full:alias, without the C2 mask, is 0.035 above N.full).
3. famM stays near 0.5 with any feature set. With leak-safe groups, many iotmal/msrc families have no near relative in the train folds.
4. LOAO: detection transfers across ISAs (loaoD ≥ 0.98). Family does not without the bridge atoms (loaoP 0.67, loaoM 0.37).
5. SB4 (P-code n-grams) adds nothing over S.full on the Ghidra subset; S8 adds detM and loaoP gains (rule 1 for S8c, S8d).

### Decision (`decision.json`; leak = L2 det_gap, else F1 detA − detM; threshold 0.15)

| rule | units |
|---|---|
| 1 keep | S1 (endian, class, type, osabi, flags, entry), S3 (url, shell, credential, user_agent, path, xor), S4, SB1 (bag), SB2, SB3, S8 (callgraph, strrefs), N2 (raw, masked), N3 |
| 2 keep masked | SB1.seq (F1 gap 0.177) |
| 3 drop | S1 machine, interp, linkage, size, stripped, has_shdr (leak 0.16–0.48); S2, S5, S6, S7, S9; S3 ip, domain, format, other; S8a, S8b, SB4; N1, N4–N9, NB1 |

Leak scores of the kept static units: S1 fields ≤ 0.098, S3 fields ≤ 0.129 (credential), S4 −0.109, SB1 −0.002, SB1.bag −0.008, SB2 −0.026, SB3 0.118. The network groups have no L2 leak score (ISA AUROC ≤ 0.63 in L2).
A "drop" means no significant gain over the other atoms. S5 and S2 are strong alone (only-sets) but redundant with S3, S4 and SB.

### F2 (frozen jina, json texts, best probe and budget per task)

| candidate | masks | famP | famM | detM | detA | detH | loaoD | loaoP | loaoM | famN | ret | score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T8-lean+S8 | base | 0.953 | 0.506 | 0.987 | 0.998 | 0.997 | 0.995 | 0.813 | 0.458 | 0.960 | 0.344 | 0.779 |
| **T1-lean** | base | 0.922 | 0.512 | 0.991 | 0.998 | 0.997 | 0.989 | 0.776 | 0.463 | 0.960 | 0.354 | 0.774 |
| T6-bridge | base | 0.927 | 0.515 | 0.990 | 0.998 | 0.997 | 0.990 | 0.733 | 0.458 | 0.969 | 0.356 | 0.771 |
| T2-masked | base | 0.927 | 0.515 | 0.990 | 0.998 | 0.997 | 0.990 | 0.733 | 0.458 | 0.960 | 0.357 | 0.770 |
| T4-ports | base + ports | 0.927 | 0.515 | 0.990 | 0.998 | 0.997 | 0.990 | 0.733 | 0.458 | 0.956 | 0.244 | 0.757 |
| T3-full-raw | none | 0.898 | 0.504 | 0.985 | 0.998 | 0.998 | 0.993 | 0.712 | 0.408 | 0.964 | 0.326 | 0.754 |
| T5-full-masked | base | 0.903 | 0.492 | 0.987 | 0.998 | 0.997 | 0.996 | 0.716 | 0.397 | 0.971 | 0.318 | 0.753 |
| T7-bridge-only | base | 0.934 | 0.500 | 0.988 | 0.998 | 0.998 | 0.996 | 0.668 | 0.402 | 0.940 | 0.208 | 0.737 |

Score = mean of famP, famM, detM, detH, loaoD, loaoP, loaoM, ret and famN (`probes.py final`). base = static c2 + tool + alias, network c2 + alias.
1. The lean masked sets are better than the full unmasked set (T3, the leaky upper bound) on every family and retrieval task. The atom selection removes noise; the masks cost nothing in F2.
2. T8 (with Ghidra S8) is 0.005 above T1. The difference is in famP and loaoP only. S8 needs about 30 s of Ghidra per sample, so Spec v1 uses T1 and lists T8 as an option.
3. Ports in the network text are necessary for retrieval (T4: ret 0.244 vs 0.357). The port is not a C2 identity (IP and names are masked).
4. Leak check of T1: detA − detM = 0.007 (rule: ≤ 0.02).
5. F2 has no bootstrap CI. Differences below 0.01 between candidates are not significant.

## 5. Spec v1

Machine-readable: `docs/full/spec_v1.json` (= `data/study/spec_v1.json` on the GPU server; `probes.py spec --f2 runs/2026-12-03-1032-study-f2-v2`).

| item | value |
|---|---|
| static atoms | S1.endian, S1.class, S1.type, S1.osabi, S1.flags, S1.entry; S3.url, S3.shell, S3.credential, S3.user_agent, S3.path, S3.xor; S4.functions, S4.objects, S4.needed; SB1.bag, SB2.net, SB3.shape |
| network atoms | N2.raw, N2.masked, N3.mix (noise filter on) |
| static masks | c2 (IPs, domains, URLs), tool (link type, interp, size, stripped, shdr, libc/gcc, toolchain sections and symbols, S7, S9), alias (family names) |
| network masks | c2, alias |
| text format | json `{group title: {key: value(s)}}`, compact separators (`atoms.render`), jina view prefix |
| token budget | 1024 per view, fair share per group (`serialize.fair_shares`); 512 is within 0.01 |
| CV groups | `data/study/groups_tlsh30_dsmall_msrctarget.csv` |
| option | T8: the same + S8c.callgraph, S8d.strrefs (Ghidra), F2 score +0.005 |
| leaky upper bound | T3-full-raw (all atoms, no mask), F2 score 0.754 (below the spec, 0.774) |
