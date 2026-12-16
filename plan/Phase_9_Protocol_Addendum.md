# Phase 9 pre-observation calibration addendum

This addendum records completed pilot, calibration and planning measurements before the independent cohort opened. The main protocol defines all tests.

## Separate historical operating characteristics

Each row gives approximate power at the most stringent Holm threshold of .05/3. A residual shift applies simultaneously against every comparator. Template shifts are in normalized bilinear units. A checkpoint interaction shift is an absolute difference in proportions.

| Variability cohort | Test | Assumed shift | Simulated power |
| --- | --- | ---: | ---: |
| Phase 7 | interaction | 0.03000 | 0.118 |
| Phase 7 | interaction | 0.05000 | 0.366 |
| Phase 7 | interaction | 0.08000 | 0.827 |
| Phase 7 | interaction | 0.12000 | 0.996 |
| Phase 7 | residual IUT | 0.00250 | 0.044 |
| Phase 7 | residual IUT | 0.00500 | 0.122 |
| Phase 7 | residual IUT | 0.01000 | 0.392 |
| Phase 7 | residual IUT | 0.02000 | 0.932 |
| Phase 7 | template | 0.32112 | 0.555 |
| Phase 7 | template | 0.64223 | 0.983 |
| Phase 7 | template | 1.28446 | 1.000 |
| Phase 8 | interaction | 0.03000 | 0.164 |
| Phase 8 | interaction | 0.05000 | 0.477 |
| Phase 8 | interaction | 0.08000 | 0.923 |
| Phase 8 | interaction | 0.12000 | 1.000 |
| Phase 8 | residual IUT | 0.00250 | 0.033 |
| Phase 8 | residual IUT | 0.00500 | 0.088 |
| Phase 8 | residual IUT | 0.01000 | 0.257 |
| Phase 8 | residual IUT | 0.02000 | 0.780 |
| Phase 8 | template | 0.33277 | 0.413 |
| Phase 8 | template | 0.66553 | 0.958 |
| Phase 8 | template | 1.33106 | 1.000 |

## Measured pilot and matching performance

The disjoint pilots predict 13.19 GPU hours for principal measurement. This extrapolation uses actual family durations for 32- and 64-word panels. It excludes supplemental lanes, model reloads and analyses.

| Checkpoint | Pilot 32-word seconds | Pilot 64-word seconds | Graph cosine discrepancy | Sensitivity tolerance |
| --- | ---: | ---: | ---: | ---: |
| Qwen | 20.0 | 58.7 | 0.000185638 | 0.000742552 |
| Phi | 10.8 | 34.9 | 7.3528e-05 | 0.000929477 |

The original Phase 8 source-substitution dead zone remains 1e-9 in the confirmatory test. The bootstrap and conditioning assumptions appear in the main protocol.

Across matched quartets, median ranges in topical native token count were 13.0, 13.0, 18.0, 18.0 tokens in wording-1 Qwen/Phi and wording-2 Qwen/Phi order. The remaining within-quartet variation is recorded for every group.

The mean chosen matching cost was 0.8254, compared with 1.0712 across all proposed partitions. Families were assigned using only metadata and generated text.
