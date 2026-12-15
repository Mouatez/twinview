# F2 ablations and RQ1 confirm (S-rand v2, full data)

Date: 2026-12-08. Work dir: `$WORK` (`W`).
Code: `src/full/train_xv.py` (flags), `src/full/xv_views.py` (atom:key filter, `tool2` flag), `src/full/study/atoms.py` (`tool2` mask), spec variants `docs/full/spec_v1_*.json`, `configs/xv/spec_v1_leaky.json`, queue `scripts/xv_pool.sh`, tables `src/full/xhead.py`.
Code commit on the GPU server: `7036478` (all F2 training runs; `code/GIT_COMMIT`, `logs/sync_commits.log`). The F2 views were built with `3986406`; their `config.json` has `"git": "HEAD"`.
Aggregates copied from the GPU server: `docs/full/full/agg_f2-<id>.json`.

Reference: the full jina v3 model `f-srand-jv3` (5 seeds, `f1_main.md`). Every F2 run changes one item. Seeds 0–2 (RQ1 drops and X0: 1 run).

## 1. Commands and variants

All runs: `train_xv.py --views <views> --name f-srand-<id>-s<k> --seed <k> --steps 1500 --eval-every 100 --patience 5 <flags>` with the jina v3 defaults; then `xeval.py --no-xfit --eval-on val`, one test pass `xeval.py --no-xfit`, and `xagg.py --name f2-<id> --clean runs/2026-12-03-1730-study-labelnoise <runs>` (`tmp/agg/agg{1,2}.sh`).

| id | change | flags / views |
|---|---|---|
| X0 | frozen jina (no training; one run, the result does not depend on the seed) | `--frozen` |
| X1 | L_sp only | `--alpha 0 --beta 0 --gamma 0 --lam 0` |
| X2 | no L_neg | `--gamma 0` |
| X3 | no L_fam | `--lam 0` |
| X4a / X4b | no (s,s) / no (p,p) | `--alpha 0` / `--beta 0` |
| X5 | no false-negative mask | `--fn-mask none` |
| X8 | no view prefix | `--prefix-set none` (`model.PREFIXES["none"]` exists: empty prefixes) |
| X7 | hashed-token MLP | `--encoder hashmlp --steps 5000 --eval-every 500 --patience 6` (hash-lr default 1e-3) |
| L | leaky: spec v1 atoms, no masks (no c2, tool, alias) | views `runs/2026-12-05-2204-xv-views-f-srand-leaky` (`configs/xv/spec_v1_leaky.json`) |
| M1 | tool2 mask | views `…-2206-xv-views-f-srand-m1` (`spec_v1_m1.json`) |
| N-h | network header-only | views `…-2210-xv-views-f-srand-nh` (`spec_v1_nh.json`) |
| N-p | network payload-only | views `…-2214-xv-views-f-srand-np` (`spec_v1_np.json`) |
| drop S1 / S3 / S4 / SB | static group left out (SB = SB1.bag, SB2.net, SB3.shape) | views `…-xv-views-f-srand-drop-{s1,s3,s4,sb}` (`spec_v1_drop-*.json`) |
| drop N2 / N3 | network group left out | views `…-xv-views-f-srand-drop-{n2,n3}` |

Views: same command as `f-srand` (`f0_data.md` §1 step 7), only `--spec` changes (`tmp/f2/views.sh`, logs `logs/f2/views-*.log`).

Spec choices:
1. M1 (`tool2` mask = `tool` + more). The `tool` mask already removes S1 interp and linkage, the S4 needed list, the S3 strings with gcc/uclibc/glibc/musl/ld-linux/libc.so, and `GLIBC_`/`__uClibc`/`__libc_` symbols. `tool2` also removes: S1 entry, flags and osabi (toolchain base address and ABI); S3 strings with loader, libc or build paths (`ld.so`, `/lib:`, `/usr/lib`, `.so`, libgcc, crt files, GNU, buildroot, toolchain, staging_dir, x-tools); S4 function and object names that start with `_` (reserved names of libc, libgcc and the compiler) or match the same pattern.
2. N-h / N-p. Spec v1 has no payload atoms (N5 payload strings were not selected in Stage 1, and the F0 cache has N2 and N3 only). The choice uses the parts of N2 and N3. N-h = N2.raw + N2.masked (endpoint, port, packet count, TCP state) + the N3 port shares (`N3.mix:port`). N-p = the N3 protocol shares only (`N3.mix:protocol`: dissector protocol labels such as telnet, http, dns, which come from the payload); no address, port or packet count. N-p is therefore a very small text (median about 11 tokens). It is a lower bound for "payload-only", not a full payload view.

## 2. Runs

Run dirs (`runs/<prefix>-xv-f-srand-<id>-s<k>`; steps / best step):

| id | runs (prefix; steps / best step) | aggregate dir |
|---|---|---|
| x0 | `2026-12-06-0437` (0 / 0); | `2026-12-07-0106-xv-agg-f2-x0` |
| x1 | `2026-12-06-0438` (1500 / 1000); `2026-12-06-1456` (1500 / 1500); `2026-12-07-0127` (1500 / 1200); | `2026-12-07-1740-xv-agg-f2-x1` |
| x2 | `2026-12-06-0439` (1300 / 800); `2026-12-06-1703` (1500 / 1000); `2026-12-07-0137` (1500 / 1100); | `2026-12-07-1751-xv-agg-f2-x2` |
| x3 | `2026-12-06-0442` (1500 / 1000); `2026-12-06-1754` (1500 / 1000); `2026-12-07-0143` (1500 / 1400); | `2026-12-07-1802-xv-agg-f2-x3` |
| x4a | `2026-12-06-0449` (1500 / 1400); `2026-12-06-1800` (1500 / 1400); `2026-12-07-0206` (1500 / 1300); | `2026-12-07-1813-xv-agg-f2-x4a` |
| x4b | `2026-12-06-0449` (1500 / 1100); `2026-12-06-1811` (1500 / 1300); `2026-12-07-0431` (1500 / 1500); | `2026-12-07-1824-xv-agg-f2-x4b` |
| x5 | `2026-12-06-0454` (1500 / 1400); `2026-12-06-1822` (1500 / 1100); `2026-12-07-0503` (1500 / 1500); | `2026-12-07-1835-xv-agg-f2-x5` |
| x8 | `2026-12-06-0740` (1500 / 1500); `2026-12-06-1827` (1500 / 1200); `2026-12-07-0514` (1500 / 1300); | `2026-12-07-1846-xv-agg-f2-x8` |
| x7hm | `2026-12-06-0802` (5000 / 5000); `2026-12-06-2051` (5000 / 4000); `2026-12-07-0625` (5000 / 4500); | `2026-12-07-1857-xv-agg-f2-x7hm` |
| leaky | `2026-12-06-0811` (1000 / 500); `2026-12-06-2105` (1500 / 1300); `2026-12-07-0633` (1500 / 1200); | `2026-12-07-1908-xv-agg-f2-leaky` |
| m1 | `2026-12-06-0818` (1500 / 1100); `2026-12-06-2116` (1500 / 1500); `2026-12-07-0651` (1500 / 1300); | `2026-12-07-1919-xv-agg-f2-m1` |
| nh | `2026-12-06-1011` (1500 / 1000); `2026-12-06-2352` (1500 / 1500); `2026-12-07-0736` (1500 / 1300); | `2026-12-07-1930-xv-agg-f2-nh` |
| np | `2026-12-06-1035` (700 / 200); `2026-12-07-0026` (1300 / 800); `2026-12-07-0837` (1000 / 500); | `2026-12-07-1941-xv-agg-f2-np` |
| drop-s1 | `2026-12-06-1119` (1500 / 1400); | `2026-12-07-0033-xv-agg-f2-drop-s1` |
| drop-s3 | `2026-12-06-1129` (1500 / 1200); | `2026-12-07-0038-xv-agg-f2-drop-s3` |
| drop-s4 | `2026-12-06-1129` (1500 / 1000); | `2026-12-07-0044-xv-agg-f2-drop-s4` |
| drop-sb | `2026-12-06-1252` (1500 / 1500); | `2026-12-07-0049-xv-agg-f2-drop-sb` |
| drop-n2 | `2026-12-06-1348` (1500 / 1500); | `2026-12-07-0055-xv-agg-f2-drop-n2` |
| drop-n3 | `2026-12-06-1414` (1500 / 1500); | `2026-12-07-0101-xv-agg-f2-drop-n3` |

X0 has no training (steps 0). N-p and one leaky run stop early (best step 200–800). The hashed MLP takes about 10 min per run.

## 3. Test results (S-rand v2)

Cell: mean ± SD over the seeds (Δ = mean minus the full jina v3 mean). Best clf model of the mode (lr, mlp, lgbm, cproto; choice on test, optimistic), D-ps = proto-q100 (pcap-only threshold). D-sp recall is 1.000 in all runs except X0 (0.000). CIs: `agg_f2-<id>.json`.

### Ablations X0–X8 and spec variants

| config (seeds) | D-ss F1 | D-ps q100 | D-ps+ F1 | F-ss fam3 | F-sp fam3 | F-ps fam2 | F-ps fam3 | F-pp fam3 | R s→p | R p→s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **full jina v3 (5)** | 0.999 | 0.998 | 0.999 | 0.941 | 0.924 | 0.915 | 0.877 | 0.922 | 0.250 | 0.278 |
| X0 frozen (1) | 0.997 (-0.002) | 0.000 (-0.998) | 0.754 (-0.245) | 0.935 (-0.007) | 0.310 (-0.614) | 0.419 (-0.497) | 0.404 (-0.473) | 0.903 (-0.018) | 0.040 (-0.210) | 0.041 (-0.237) |
| X1 L_sp only (3) | 0.992±0.006 (-0.007) | 0.746±0.001 (-0.252) | 0.883±0.007 (-0.116) | 0.964±0.002 (+0.023) | 0.889±0.041 (-0.036) | 0.671±0.067 (-0.244) | 0.496±0.043 (-0.381) | 0.929±0.004 (+0.007) | 0.225±0.003 (-0.025) | 0.226±0.010 (-0.052) |
| X2 no L_neg (3) | 0.998±0.001 (-0.001) | 0.979±0.005 (-0.019) | 0.990±0.003 (-0.009) | 0.938±0.022 (-0.003) | 0.910±0.017 (-0.014) | 0.925±0.010 (+0.009) | 0.907±0.017 (+0.030) | 0.910±0.005 (-0.012) | 0.199±0.010 (-0.051) | 0.220±0.006 (-0.058) |
| X3 no L_fam (3) | 0.999±0.000 (-0.000) | 0.999±0.001 (+0.000) | 0.998±0.000 (-0.000) | 0.939±0.009 (-0.002) | 0.918±0.024 (-0.006) | 0.852±0.018 (-0.063) | 0.594±0.045 (-0.284) | 0.912±0.017 (-0.010) | 0.253±0.008 (+0.003) | 0.272±0.010 (-0.006) |
| X4a no (s,s) (3) | 0.998±0.000 (-0.001) | 0.998±0.000 (-0.000) | 0.998±0.000 (-0.001) | 0.950±0.026 (+0.009) | 0.939±0.011 (+0.015) | 0.928±0.005 (+0.013) | 0.915±0.030 (+0.038) | 0.935±0.010 (+0.014) | 0.250±0.004 (-0.000) | 0.284±0.006 (+0.007) |
| X4b no (p,p) (3) | 0.999±0.000 (-0.000) | 0.998±0.000 (+0.000) | 0.999±0.001 (-0.000) | 0.941±0.022 (-0.000) | 0.933±0.010 (+0.009) | 0.912±0.010 (-0.003) | 0.882±0.021 (+0.005) | 0.929±0.007 (+0.007) | 0.259±0.004 (+0.009) | 0.283±0.004 (+0.005) |
| X5 no FN mask (3) | 0.999±0.000 (-0.001) | 0.996±0.000 (-0.002) | 0.999±0.000 (-0.000) | 0.946±0.009 (+0.005) | 0.913±0.008 (-0.011) | 0.932±0.004 (+0.017) | 0.890±0.023 (+0.012) | 0.909±0.003 (-0.013) | 0.323±0.008 (+0.073) | 0.353±0.003 (+0.075) |
| X8 no prefix (3) | 0.999±0.000 (-0.000) | 0.998±0.000 (+0.000) | 0.999±0.000 (-0.000) | 0.949±0.012 (+0.007) | 0.926±0.015 (+0.002) | 0.927±0.012 (+0.011) | 0.878±0.013 (+0.001) | 0.898±0.003 (-0.023) | 0.251±0.010 (+0.001) | 0.277±0.002 (-0.001) |
| X7 hashed MLP (3) | 0.999±0.000 (+0.000) | 0.999±0.000 (+0.000) | 0.999±0.000 (+0.001) | 0.912±0.018 (-0.030) | 0.880±0.007 (-0.044) | 0.913±0.002 (-0.002) | 0.805±0.108 (-0.072) | 0.856±0.013 (-0.066) | 0.265±0.003 (+0.015) | 0.307±0.001 (+0.030) |
| L leaky (3) | 0.999±0.001 (-0.000) | 0.997±0.002 (-0.001) | 0.998±0.001 (-0.000) | 0.945±0.007 (+0.004) | 0.929±0.015 (+0.005) | 0.924±0.008 (+0.008) | 0.864±0.014 (-0.013) | 0.937±0.012 (+0.015) | 0.637±0.011 (+0.387) | 0.634±0.011 (+0.356) |
| M1 tool2 mask (3) | 0.998±0.000 (-0.001) | 0.997±0.001 (-0.001) | 0.997±0.001 (-0.002) | 0.930±0.006 (-0.011) | 0.919±0.012 (-0.005) | 0.917±0.007 (+0.002) | 0.852±0.022 (-0.025) | 0.905±0.027 (-0.017) | 0.252±0.010 (+0.002) | 0.270±0.002 (-0.008) |
| N-h header (3) | 0.999±0.000 (-0.000) | 0.998±0.001 (-0.000) | 0.999±0.000 (-0.000) | 0.942±0.010 (+0.001) | 0.930±0.010 (+0.006) | 0.924±0.001 (+0.008) | 0.877±0.039 (+0.000) | 0.904±0.019 (-0.018) | 0.254±0.012 (+0.004) | 0.275±0.019 (-0.003) |
| N-p payload (3) | 0.999±0.001 (-0.000) | 0.996±0.002 (-0.002) | 0.995±0.001 (-0.004) | 0.938±0.014 (-0.003) | 0.645±0.001 (-0.279) | 0.912±0.002 (-0.004) | 0.605±0.083 (-0.272) | 0.647±0.007 (-0.275) | 0.041±0.006 (-0.209) | 0.059±0.001 (-0.218) |

### RQ1 confirm (one seed; drop one atom group)

| config (seeds) | D-ss F1 | D-ps q100 | D-ps+ F1 | F-ss fam3 | F-sp fam3 | F-ps fam2 | F-ps fam3 | F-pp fam3 | R s→p | R p→s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **full jina v3 (5)** | 0.999 | 0.998 | 0.999 | 0.941 | 0.924 | 0.915 | 0.877 | 0.922 | 0.250 | 0.278 |
| drop S1 | 0.999 (-0.000) | 0.998 (-0.001) | 0.999 (-0.000) | 0.934 (-0.008) | 0.936 (+0.012) | 0.913 (-0.003) | 0.865 (-0.012) | 0.921 (-0.001) | 0.260 (+0.010) | 0.278 (+0.001) |
| drop S3 | 0.999 (-0.000) | 0.995 (-0.003) | 0.998 (-0.001) | 0.939 (-0.003) | 0.931 (+0.007) | 0.920 (+0.004) | 0.847 (-0.030) | 0.931 (+0.009) | 0.166 (-0.084) | 0.176 (-0.102) |
| drop S4 | 0.999 (-0.000) | 0.996 (-0.002) | 0.998 (-0.001) | 0.962 (+0.021) | 0.936 (+0.012) | 0.936 (+0.021) | 0.833 (-0.044) | 0.918 (-0.004) | 0.246 (-0.004) | 0.278 (+0.000) |
| drop SB | 0.999 (-0.000) | 0.995 (-0.003) | 0.996 (-0.002) | 0.902 (-0.040) | 0.928 (+0.003) | 0.939 (+0.024) | 0.806 (-0.071) | 0.940 (+0.018) | 0.242 (-0.008) | 0.271 (-0.006) |
| drop N2 | 0.999 (-0.000) | 0.997 (-0.001) | 0.999 (-0.000) | 0.959 (+0.018) | 0.836 (-0.088) | 0.929 (+0.014) | 0.869 (-0.008) | 0.842 (-0.080) | 0.230 (-0.020) | 0.272 (-0.006) |
| drop N3 | 0.999 (+0.000) | 0.998 (-0.001) | 0.999 (+0.001) | 0.943 (+0.002) | 0.903 (-0.021) | 0.928 (+0.012) | 0.913 (+0.036) | 0.905 (-0.017) | 0.245 (-0.005) | 0.274 (-0.004) |

## 4. Findings

1. X0 (frozen jina): no cross-view transfer. D-ps q100 is 0.000, F-sp/F-ps fam3 fall by 0.61 / 0.47, and R is 0.04. Static-only tasks stay high (D-ss 0.997, F-ss fam3 0.935). Training is needed for every cross-view task.
2. X1 (L_sp only): D-ps falls to 0.746 and F-ps fam3 to 0.496. The auxiliary losses carry the one-class transfer and the pcap → static family transfer.
3. X2 (no L_neg): D-ps 0.979 (−0.019) and R −0.05. L_neg is needed for the pcap-only detection threshold.
4. X3 (no L_fam): F-ps fam3 falls by 0.284 (0.594) and F-ps fam2 by 0.063. L_fam carries the pcap → static family transfer, as in Stage 2.
5. X4a (no (s,s)): no loss; family values are a little higher (F-ps fam3 +0.038, within 1–2 SD). X4b (no (p,p)) and X8 (no prefix) do not change the results (|Δ| ≤ 0.023). These items are not needed on the full data.
6. X5 (no false-negative mask): R rises by 0.07 (0.323 / 0.353); the other tasks change by less than 0.02. The mask costs R and does not help the family tasks.
7. X7 (hashed MLP): detection is the same (0.999), family values are lower (F-sp fam3 −0.044, F-pp fam3 −0.066, F-ps fam3 −0.072 with SD 0.108), R is a little higher. jina + LoRA is better for the family tasks.
8. L (leaky, no masks): R rises to 0.637 / 0.634 (+0.39 / +0.36) because the C2 strings match across the views; detection and family do not gain. The masks cost R only. Report R next to this leaky bound and the L3 string match (0.724 / 0.640).
9. M1 (more toolchain masks): detection stays at 0.997–0.998; family values fall by 0.005–0.025. The link-type and libc shortcuts (`f0_data.md` §5) do not carry the detection results.
10. N-h (header-only) gives the same values as spec v1 (|Δ| ≤ 0.018): the spec v1 network view is a header view. N-p (protocol labels only) keeps D-ps (0.996, from the static side and the noise filter) but loses the network family tasks (F-sp/F-ps/F-pp fam3 −0.27 to −0.28) and R (0.04 / 0.06).
11. RQ1 confirm: no single group carries detection (|Δ| ≤ 0.003). S3 (strings) carries R (−0.08 / −0.10). SB (bridge atoms) carries F-ps fam3 (−0.071). S4 helps F-ps fam3 (−0.044). N2 (endpoints) carries F-sp and F-pp fam3 (−0.08 to −0.09). Without N3, F-ps fam3 rises by 0.036. This is one seed; the SD of F-ps fam3 over seeds is 0.015–0.04, so the change is not clear. S1 has no clear effect. Each static group S3, S4, SB and the network group N2 has a use; this confirms the spec v1 selection of the sample phase.

Decision: keep the jina v3 recipe and spec v1 for the paper. X4a and X5 are trade-offs (family +0.01–0.04 and R +0.07), not clear gains over 3 seeds, so the recipe does not change (no new hyper-parameter search, plan rule).
