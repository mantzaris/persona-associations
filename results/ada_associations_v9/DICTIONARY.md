# Phase 9 data dictionary

One family is a pair of topics and two independently generated six-exchange rewrites. It has one assigned source author and a fixed factual question, bookend orientation and neutral suffix. The primary block contains four distinct families. A pool contains two quartets matched jointly before outcome acquisition.

| Record | Meaning and units |
| --- | --- |
| `data/phase9/roster.json`, `families.json`, `matched.json` | Unique topic/sense assignment, original generated dialogue, then actual matched conversation in quartet order. Each wording has two sides of three exchanges. The third item of each side supplies its bookend. |
| `design.json`, `materials.json` | Exact candidate, pilot, full-network, alternate-fit and intervention IDs. Matching objective, feature scales, repetitions and actual token ranges. Use assignment order for all score matrices. |
| `core/{model}/{id}.{json,npz}` | Unconditional complete-word probabilities `p` of shape 4 × 32 × 32 or 4 × 64 × 64. Rows index wording 1 AB, wording 1 BA, wording 2 AB, wording 2 BA. The same cell order applies even when acquisition is randomized. `bins` contains 32 complementary first-token residue classes per cue. |
| `alternate`, `originalends`, `base8`, `lag0`, `lag4`, `lag16`, `repeat0`, `repeat8`, `short8` | The disjoint 32-word vocabulary, original bookends and seven common-menu 16-word exposure/lag conditions. All carry native answer, sequence identity, offsets and GPU provenance. |
| `precision`, `quality`, `tables/review_*` | Distinct eight-family pilot calibration and unblinded-to-text, outcome-blind automated ratings with positive/negative controls. |
| `planning.json`, `secondary_power.json`, `fixtures.json` | Whole-group historical power scenarios, separately powered secondary tests, planted and null operating checks. |
| `freeze.json`, `opening.json` | Pre-observation input hashes, registration commit, UTC time and live remote equality. |
| `observers/*.npz`, `modes/*.npz`, `semantic.npz` | Frozen Phase 6 predictive parameters and loadings, and an independent lexical representation. Direction sign is canonicalized at its largest absolute loading except where a matched pair of SVD directions imposes a common sign. |
| `scores/*`, `predictions_{7,8,9}.json`, `decisions_{7,8,9}.json` | Complete quartet IDs and signed matrices, M0–M6 and conventional competitors, exact primary and independent secondary scoring. The first two cohorts are historical. Rates are proportions unless labeled points or percent. |
| `controls_*`, `decomposition/*`, `identification_*`, `interpretation_*` | Threshold, covariate, endpoint and projection sensitivities, additive signed cosine components, retrieval measures, loading interpretation and pooled uncertainty. |
| `interval_verification.json` | Recomputed correct/substituted credits and all 17 means and confidence intervals using explicit bootstrap frequency vectors and sorted order statistics. |
| `group_influence.json` | Post-confirmatory single-group deletion ranges, quartiles, sign counts and the largest share of absolute scores for the sparse source advantage and adjusted four-word mean. |
| `mode_training.json`, `mode_evaluation_*`, `tables/mode_*` | Training and held spectra, entropy, participation, inverse participation, principal angles and multiple-test-corrected directional reliability. |
| `template_scores/*`, `templates_*`, `tables/template_links_*` | Normalized four-distinct-word template and 24 selected coordinates per checkpoint under raw and joint adjustment. Statistical units are groups. Holm-96 is separate from the three registered secondary tests. |
| `network_matrices/*`, `networks_*`, `networks/*.gexf.gz` | Training and independent layer values, graph diagnostics and display-only signed Gephi exports. For higher-order IDs use integer division and remainder by 64 to recover the directed word pair. `signed_value` is the trained value and `held_value` is measured independently. |
| `susceptibility/*`, `response_curves.json`, `extensions.json`, `examples.json` | Same-family finite manipulation differences, transfer experiments, exact dialogue, native probabilities, named sparse routes and collective/residual contributions. |
| `inventory.json`, `checkpoint_identity.json` | Complete measurement accounting and a separate byte-level verification of the two pinned subject checkpoints. |
| `pdf_verification.json`, `visual_review.json` | Rendered page and figure checks. The numerical audit reads estimates from the SVG coordinate system, compares PDF and SVG renderings, and checks printed case probabilities against native files. |
| `registration_reconstruction.json`, `reconstruction.json`, `checksums.sha256` | Clean builds of the zero-candidate opening and the complete scientific release, plus the final manifest. |

Raw square-root changes carry square-root probability units. Signed cosine and the binary hit contrast are separate, dimensionless outcomes. A zero-norm prediction receives zero cosine and half order credit. Near-boundary classification uses the frozen 1e-9 dead zone in the direct replication. Energy fractions, graph coefficients and normalized covariance weights have their own scales. The report and figures label those units explicitly.
