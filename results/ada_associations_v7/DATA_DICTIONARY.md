# Phase 7 measurements and estimates

The unit of inference is the topic family. An edge is a measured event probability for a particular cue and history. Incoming and outgoing roles of a word can differ. All study computations run on the fingerprinted external Ada.

## Study boundary

| File or directory | Contents |
|---|---|
| `../../configs/phase7.json` | Planning effects, gates, decision family and numerical simulation counts |
| `../../data/phase7/` | Topic roster, source cards, actual independent rewrites, versioned external-source receipts, primary literature records and WordNet license |
| `instrument.json`, `design.json` | Ordered 64-word vocabulary, eight external words, independent pilot and fixed evaluation IDs, power scenarios and pilot costs |
| `freeze.json`, `opening.json` | SHA-256 of each registered operand and live GitHub/local equality recorded at zero held measurements |
| `provenance.json`, `quality/`, `tables/review_*.csv` | Exact historical-overlap checks, nearest earlier topic labels from the independent encoder, two local judges' votes and positive/negative control performance |
| `pilot_checks.json` | Independently packed pilot scores, homogeneous tie thresholds and quantity of target-block coverage in every split |

## Compact subject observations

The lanes are `core/{qwen,phi}/`, `within/{qwen,phi}/` and `extension/{qwen,phi}/`. Each family has a JSON and an NPZ. `p` holds four histories in wording-1 AB, wording-1 BA, wording-2 AB, wording-2 BA order. The within-topic lane uses its two matched orders at the same positions. The square has 64 cues by 64 named responses, or eight by eight in the extension. Each double stores the model's absolute probability of a registered spelling followed by the native assistant terminator. `bins` contains the 32 complementary first-token masses for each history and cue. The two arrays together sum to one along each row. The historical Phase 6 rectangular support includes another 16 named responses. Only the common square enters Phase 7's word-disjoint forecasts.

JSON records store the natural factual answer and native tokens, exact eligibility, packed computation order, fingerprint of the full input, multiset fingerprints, offsets, row conservation, elapsed time, physical-device receipt and peak memory. `precision/` contains independent packing of U000 and U004 and direct separate teacher-forcing checks for selected complete words. No evaluated family substitutes for another.

## Statistical models

| Output | Interpretation |
|---|---|
| `phase6_audit.json` | Historical positive-scale sensitivity, original degeneration, separately classified null draws and mean operators |
| `population.json`, `population/*.npz` | All resolutions and fit scores. Keys ending in `_u` and `_v` give cue and response memberships; `_b` gives a row-stochastic interaction map and `_e` its response emission law |
| `structure.json`, `structure/*.npz` | Held-archive network statistics, coverage, concentration and spectrum curves, independently measured numeric floor and nested size pilots |
| `observers.json`, `observers/*.npz` | Validation choices, learned scales and archival floors, source and target partitions, independent neutral scales, trained operators, per-family archival candidates and strata |
| `primary.json`, `tables/confirmatory_*.csv` | Four preregistered decisions, raw and adjusted tests, paired effect intervals and all compact family-by-method directional decisions |
| `independent.json`, `integrity.json`, `mathematics.json` | Matrix-contraction/statistical replay, whole-cohort read-back and finite-model identities |
| `tables/observer_support.csv`, `mathematics.json` | Source rank, target role pairs and edges lacking a source interaction, enumerated role pairs and support codes for each registered 16-role partition direction. Codes 0, 1, 2 and 3 mean absent, source only, target only and shared |
| `semantics.json`, `tables/semantic_controls.csv` | Structural and semantic similarity, role dictionaries, category enrichment, held-neutral controls and licensed external human comparisons |
| `mechanisms_{archive,fresh}.json` | History-dependent factor fits, independent rewriting forecasts, role changes and exact averaged five-factor allocation plus edge residual |
| `compression_{archive,fresh}.json`, `svd_cost_*.json`, `efficiency_*.json` | Dynamic size, shared storage, alternative projection and per-history SVD costs, same-cue and disjoint-cue recovery, paired noninferiority and information bounds, training-size curves |
| `bitmatched_*.json`, `tables/bitmatched_*.csv` | One fitted word coordinate per cue compared with eight directed roles at identical learned storage, 64 dynamic coordinates and matched probe count. Includes paired family-level intervals |
| `storage.json`, `encoding_timings.npz` | Packed learned dictionary sizes and dynamic scalar allocations, plus repeated physical Ada encoding timings per measured history |
| `observer_sensitivities_*.json` | Residualized, nonself, strength-adjusted and distant views, separately scored randomizations, capacity-balanced ensembles and within-topic controls |
| `transfer_*.json`, `vocabulary_*.json`, `temporal.json` | Cross-checkpoint mappings, independently assigned new-word squares and archived rolling forecasts through eight visible-context lags |
| `tables/transfer_diagnostics_{archive,fresh}.csv` | Separates fitted global amplitude gains inside target-trained operators from the extra unit scale used by the transfer scorer. Includes the actually observed checkpoint, energy, ties, conditional and unconditional accuracy, and mean squared error for every transfer method |
| `historical_N133.json`, `tables/historical_N133.csv` | Retrospective calibration of the selected historical case against its original cohort, crossing absolute versus square-root changes with old and new roles and block weighting |
| `networks/`, `figure_coordinates.json` | Lossless compressed GEXF, directed edge tables, node assignments, fixed coordinates, native import checks, complete conversation cases and plot coordinates |

The suffix `archive` refers to independent historical panels used for method development and benchmarking. The suffix `fresh` denotes secondary estimates on the prospective cohort. The four confirmatory decisions are exclusively in `primary.json`. Unconditional directional accuracy gives a numerical tie half credit. Conditional accuracy excludes ties and is null when the predictor supplies no directions. An exact zero-energy predictor has a score of zero by convention. The fields named `angle` and `angular_gain` store a cosine and a difference in cosines, both dimensionless.

Matched nulls average independently refitted operators before scoring the unknown orientation. Separate-draw tables first score each realization. Numeric IDs for words and roles use zero-based indexing in scientific files. Published word labels are authoritative. The atlas prints role numbers starting at one. Squared Hellinger includes the half factor. Cosine and binary recovery are dimensionless. Methods label absolute probabilities, square-root probability changes, signed cross-wording products and bits explicitly.

`pdf_verification.json`, `reconstruction.json` and `checksums.sha256` record figure and printed-number checks, the clean no-weights reconstruction and the final release manifest. Procedures and resource acquisition appear in the [build guide](../../report/phase7/BUILD.md).
