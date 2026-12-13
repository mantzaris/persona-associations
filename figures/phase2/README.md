# Phase 2 figure sources

Each plate is available as a vector PDF and SVG. Open the atlas for the conversation excerpts, denominators, case selection and interpretation. The full unfiltered graphs and fixed coordinates are in `results/ada_associations_v2/networks/`.

| Figure stems | Measured source and interpretation |
|---|---|
| `reference_C03`, `reference_C01`, `reference_C04`, `reference_C02` | Historical Qwen primary-panel shares in `results/ada_associations_v1/network_edges.csv.gz`. The two contexts and their signed B-minus-A map share a union of five neighbors per cue. |
| `case_E08`, `case_E09`, `case_E10`, `case_E11`, `case_stable`, `case_extreme` | First registered anchor, Qwen, 32-concept submatrix. The A and B maps average the two rewrites separately. The adjacent signed change always subtracts A from B. `atlas_cases.json` identifies the cue, setting and selection rule. |
| `ego_*` | Same unrounded per-case matrices. Filled dots show outgoing conditional share, hollow dots show the reverse link. |
| `complete_32`, `complete_64`, `complete_128`, `complete_256` | Equally weighted pool of available Qwen families, both rewrites and both relationship conditions at the first anchor. The 32-word view shows all 992 directed links. Larger views display five outgoing neighbors per cue and list the three strongest full-panel responses to each of the original cues foot, chicken and key. |
| `density10`, `paired_edit_changes` | Qwen E08. The denser graph uses the union of the top ten in either condition. The edit comparison uses the same original roster for both subtractions. See `E08_edit_changes.csv.gz` for all 992 signed changes in share units. |
| `backbone`, `community_overlap`, `multilayer` | Across-family median minimum and absolute change in `backbone_edges.csv.gz`, E08 overlap of measured community memberships, and the E08 before/after layers with node identities aligned. Identity links encode concept correspondence. |
| `temporal_networks`, `trajectory_forecasts` | The first shows five fixed-coordinate snapshots from `time/ordinary04/`. Prospective forecast panels use `temporal_forecasts.csv.gz`, with observed coordinates on each family's independently defined topic axis. |
| `geometry_network`, `transfer_layers` | E08 cue distances and opposite-wording network changes, then across-family layer correspondence and simultaneous intervals from `layer_comparisons.csv`. |
| `paired_effects` | Held-out order and relationship products for each family, with means and family-resampled intervals. See `family_estimates.csv` and `findings.json`. |
| `layout_sensitivity`, `gephi_C03` | Two host graphical layouts of the same pooled historical weights, then a native Gephi Toolkit render of C03 using the released coordinates. |

Network widths and opacity increase with edge strength or signed-change magnitude. Node area increases with pooled incoming strength. Colors indicate pooled community labels. A share is the fraction of the non-self candidate panel's probability assigned to a response in a specified condition. The primary statistical analysis uses residualized log probabilities and every directed non-self pair. It never filters by display density.
