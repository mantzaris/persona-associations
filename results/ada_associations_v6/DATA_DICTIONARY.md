# Phase 6 scientific archive

One row of an association matrix means one independent cue prompt after the specified history. One inferential observation means one topic family. Conditions have order W1 AB, W1 BA, W2 AB, W2 BA. Within-order controls substitute within0/within1. Temporal archives name the actual lag in every metadata row.

| Location | Interpretation |
| --- | --- |
| instrument.json, pilots/ | Common 64 cue/response labels and 16 additional response words. Size pilots retain measured full 64, 128 and 256 squares and the Phase 5 reference under the same new prompt. |
| reference/ | Four neutral matrices per architecture. Absolute probabilities and projected states use the same word order as the historical matrices. |
| features/ | Pinned MiniLM embeddings, privileged order-difference text features, literal and semantic cue controls, local-reviewer diagnostics and book frequency counts. |
| core/, within/, lags/ | Each NPZ holds one family in a measurement lane. The accompanying JSON records cell order, exact answer tokens, history digests, conserved token offsets, duration, numerical checks and physical device. |
| precision/, sampling/ | Alternate branch packing, independent full-sequence teacher forcing, and unrestricted temperature-one complete-token samples for assigned held and development cases. |
| calibration/ | Train/validation sizes, numerical tie floor and gain for each method, selected keys, reference matrix, per-partition operators, genuine communities, 24 weighted null networks and power simulations. |
| freeze.json, heldout_open.json | SHA-256 register and independent local/remote main opening receipt. The registration commit is the remote main revision named in the opening. |
| primary.json, tables/*_primary.csv | Four prospective tests, paired effects, Holm adjustment, 95% family-bootstrap intervals and all methods' family results, including supplied-anchor sensitivity. |
| independent_audit.json, theory.json, observer_fixtures.json | Independent empirical replay, synthetic nested-projector and sign fixtures, directionality, target poisoning, single-query interface and constrained-null checks. |
| coverage.json, integrity.json | Additional named and residual-bin score contributions, bounds over unobserved completions, acquisition conservation and eligibility checks for all lanes. |
| structure.json, mesoscale.json, tables/*_structure.csv | Orthogonal cross-wording contributions, weighted and nonself variants, directed roles, community controls and family-wise recurrences. |
| robustness.json, temporal.json | Node/edge/whole-community deletion curves, source-cue budgets, measured lag trajectories, eligibility and held-family forecast error. |
| finite.json, controls.json, covariates.json | Empirical and smoothed finite-budget reconstruction, single-network assignment, independent text controls, projected transformer features, covariate-adjusted roles and transfer. |
| networks/ | Compressed directed GEXFs, measured edge tables with self-loops, aligned display coordinates, descriptive case ledger and native Gephi import checks. |
| reconstruction.json, checksums.sha256 | Clean-archive replay of derived targets and the file integrity manifest for this phase. |

## Dimensions and units

The primary array **p** is history × 64 cue rows × 80 words. The first 64 columns form the named directed square, including its diagonal. The remaining columns have no corresponding cue measurement in this instrument. **bins** is history × 64 × 32 and groups every unmeasured response by native first-token ID modulo 32. For each row, named probabilities plus bin masses sum to one up to audited double-precision roundoff. No row is normalized before archiving. Four conventional native surface forms followed immediately by the assistant terminator define each word event.

The selected state archives have **cue**, **anchor** and **shared** arrays. Four layer sketches have 32 projected coordinates each. The shared positions are the boundary of the first exchange, end of topical material and end of the common suffix. Neutral matrices contain comparable sketches. Full activations and model weights are excluded.

The orientation score is the mean signed product per withheld square-root probability coordinate over the two wording directions and eight partition orientations. Positive values favor the true correspondence, negative values favor reversal. The tie floor applies in those same units. Reported errors are mean squared differences of signed square-root changes. A community matrix of summed probabilities has different units from the per-pair mean and the fraction of captured outgoing flow.

In every interval record, **n** counts families, **mean** is its central estimate, **lo** and **hi** are the 2.5th and 97.5th percentiles of whole-family bootstrap means, and **loo** covers all leave-one-family-out means. Fractional accuracy can represent numerical ties, averages over independent simulated samples or several single-history questions from the same family. A zero-families record carries null estimates. Raw directions, partitions, links and draws are dependent within a family.

The export_verification.json receipt compares both compressed edge tables and all twenty GEXF files with the original neutral and historical probabilities. It also independently computes the displayed withheld forecasts and triple coordinates from the labeled source changes and registered operators. The native_imports file separately records Gephi's interpretation and common print frame.

Within integrity.json, edge_sign_precision reports the N000-derived per-cell packing floors, N032 repeat agreement, and held directional accuracy among AB-minus-BA changes above those floors. Its intervals resample complete topic families. The unfiltered direction accuracy and preregistered decisions are in primary.json.

In controls.json, within.matched retains the family IDs exact in both the blocked and within-topic order contrasts. Its paired estimates compare recovery and mean cue-wise total variation of the 80 named events plus their common complement. Both contrasts displace each interior exchange by two positions. The representation tables use one-based block outputs 7, 14, 21 and 28 on Qwen, and 8, 16, 24 and 32 on Phi.

The person-facing reports use rounded presentations. The compact numerical objects retain their original scale and precision.

In each GEXF, **community** is the shared display partition. **reference_community** and participation refer to the model-specific neutral network. **residual** is the mass outside the named square. For the neutral reference and four illustrated histories, the directed edge tables retain the square (including its diagonal) and the external edge tables retain the 64 × 16 response-only extension. Together they reproduce the named 64 × 80 rectangle. The family bundles retain the same rectangle throughout the study.

In primary.json, matched_graphs compares each of the eight propagation rules with its own strength-null and label-shuffled versions in the validation-selected coordinate system. These paired intervals are descriptive. The initial 68-combination calibration panel is retained in development_initial_menu.json. The final 80 combinations include a graph-prior ridge and its matched supervised controls. In structure.json the three additive_detail terms sum to the complete-square node margin. Grand change is common to every cell, the centered source term varies by cue, and the centered destination term varies by response word.

In mesoscale.json, dimension_adjustment reports the ranks of the additive, incremental community and remaining edge spaces and their mean signed agreement per dimension. The paired intervals resample the same families. This descriptive adjustment was added after examining the component totals. In networks/cases.json, named_leaders gives the number of the 64 square cues retaining their leading named word across orders within each wording. It also gives the leading word and its absolute probability at the illustrative cue key in all four conditions.

The four rows in tables/confirmatory_decisions.csv give the unadjusted and Holm-adjusted tests and practical gates. The six rows in tables/confirmatory_effects.csv give the graph recovery fraction for H1 and the two component paired gains for H2, with family-level confidence intervals and favorable, unfavorable and tied counts. Multiply fractions by 100 for percent recovery or percentage-point gains. The H2 decision uses the larger of the two unadjusted component probabilities before the four-hypothesis Holm correction.

For N032, displayed_paths in the case ledger identifies one correct and one reversed target change and the strongest individual source term for each forecast. The weights, source values, held values and two complete-event probabilities from each wording are checked directly against the original family archive. The selected paths and the single largest absolute triple answer different questions. Each case_edges plate shows the same six target edges in its two measured wordings. Its color and width encode the AB-minus-BA difference in absolute percentage points, while its accompanying table evaluates predictions in signed square-root coordinates.
