# Persona Associations | Phase 2 execution instructions

**Working directory** `/home/meow/Documents/repos/persona-associations`  
**Remote** `https://github.com/mantzaris/persona-associations`  
**Branch** `main` only  
**Principal visual reference** `/home/meow/Documents/repos/persona-associations/plan/Concept_Association_Networks.pdf`

## 1. Assignment and order of work

Run the study through verified results, two compiled internal PDFs and a reproducible release. No conference manuscript, submission package or venue selection. Keep the data from Phase 1 intact. Paths below are relative to the working directory. Use the user's latest instructions for Phase 2. Earlier plans explain the original design and remain the reference for reproducing Phase 1.

The central question is whether the relationships in a conversation leave a reproducible association pattern after an identical factual answer, beyond what the vocabulary and presentation order explain. Test separately whether the pattern predicts new behavior and evolves with the history. Treat a continuous persona as a hypothesis. Describe a measured condition by its conversation topic or relational manipulation. A label such as "empathetic" requires independent validation. The analogy to human associative psychology motivates the tests. All direct evidence here comes from models unless a separate validated human dataset is explicitly analyzed.

| Step | Action | Evidence required to advance |
|---|---|---|
| 1 | Inspect the checkout, read the inputs, verify the GPU and archive | Recorded revision, working tree, source checks and device identity |
| 2 | Reconstruct the four reference cases and render a dense 32-concept comparison | Verified edge values, measured plot inputs, readable A, B and difference graphs |
| 3 | Review the literature, design the new study and pilot it on development material | Written design, pilot reliability, timing, memory, storage and sample budget |
| 4 | Lock the protocol before evaluating new held-out material | Commit hash for the protocol, manifests, thresholds, splits and analysis definitions |
| 5 | Execute the primary controls and network measurements | Matched denominators, effects, uncertainty, ablations and raw-to-figure traceability |
| 6 | Run the behavioral, layer, temporal and replication studies | Held-out comparisons and explicit status of every hypothesis, including skipped interventions |
| 7 | Build the Gephi exports, atlas, internal report and release | Rebuilt files, visual inspection, unchanged Phase 1 archive, verified remote main |

Proceed autonomously between steps. A null result is a completed test. A broken instrument requires diagnosis. When one task is blocked, continue all independent work. Keep a concise status table in `plan/Phase_2_Protocol.md` or a separate Phase 2 log with completed steps, remaining work, decisions and exact resume commands. Preserve the frozen protocol by recording later changes separately.

## 2. Inputs and operating rules

Read these files in full before modifying the project.

1. `plan/Mech_Interp_of_Persona_Vectors.pdf`
2. `plan/Persona_Associations_Research_Plan.md`
3. `plan/Persona_Associations_Codex_Implementation_Plan.md`
4. `README.md`, `RESEARCH_LOG.md` and `results/DATA_DICTIONARY.md`
5. `report/Persona_Associations_Experimental_Report.pdf`, including the graphs and limitations
6. `plan/Concept_Association_Networks.pdf`, all eight pages rendered visually
7. The existing measurement, scoring, forecasting, device, graph, release and plotting code under `src/persona_associations/`, the study entry points, configurations and tests

Inspect `results/ada_associations_v1/`, especially `protocol.json`, `manifest.json`, `claims.json`, `checksums.sha256`, `pair_effects.csv`, `paired_controls.csv` and `intervention_gate.json`. The Phase 1 release reviewed for this handoff was `64eaee3`. Check newer commits and preserve them. From the repository root, verify the Phase 1 checksums and record any existing mismatches before changes. Check configured defaults before running old commands to avoid writing to Phase 1 paths.

- Verify the existing checkout, main branch and intended remote. Keep unrelated local changes intact. Never create another branch, rewrite history, force-push or stage unrelated files. Commit and push coherent milestones to main. Respect a non-fast-forward rejection and preserve local work.
- Use the Thunderbolt-connected NVIDIA RTX 5000 Ada Generation with 32 GB. Identify it by full physical UUID at runtime before CUDA initialization. Verify the isolated device, GPU residency of model parameters, activations and caches, and a synchronized test. Exclude the internal Quadro T2000. Use BF16 where supported. No CPU offload, CPU comparison, cloud GPUs or external inference services.
- Keep all study LLM generation, local experimental agents, judging, embeddings, numerical association and graph analysis, fitting, statistical tests, simulations and resampling on that GPU. Host operations include file handling, tokenization, validation, orchestration, Gephi layout, rendering, LaTeX and PDF inspection. Keep the layout separate from the scientific measurements. If GPU identity cannot be established, continue permissible host work and report the missing requirement.
- Reuse working dependencies and pinned local model files. Measure time, free disk, peak GPU memory and output sizes before scaling. Stream reductions and checkpoint by independent family. Keep bulky reproducible outputs under ignored project-local paths. Log revisions, seeds, prompts, commands and recovery instructions.

## 3. First deliverable | Reproduce the visual examples

The eight-page reference PDF alternates a four-node close-up with a 32-node map of leading responses. It illustrates **selected Phase 1 observations**. Use it to check direction, weighting and visual clarity. The new dense diagrams should reveal the surrounding network beyond the strongest response.

Use `network_edges.csv.gz`, `nodes.csv`, `anchor_examples.csv` and `screened_materials.json` in `results/ada_associations_v1/`. The edge archive contains four example pairs for the natural 7B primary panel and triangle anchor 0. It does not contain all 55 complete networks. Verify 32 concepts, 992 unique directed non-self edges per pair and four histories per edge. An arrow runs from `cue` to `target`. Compare row sums with one within numerical tolerance.

For each pair, average `P_A1` and `P_A2` for history A and likewise for B. Rank all 31 candidate responses before choosing links to display. A leading-response switch repeats when both rewrites of A have the same winner, both rewrites of B have the same winner and the two winners differ. Report ties explicitly. Use full precision before rounding. Check the following values in PDF order.

| Pages | ID | History A / history B | Cue | Top response in A | Top response in B | Unchanged leaders out of 32 | Switches repeated in both wordings |
|---|---|---|---|---|---|---:|---:|
| 1-2 | C03 | Limestone porosity / cattle brands | foot | shoe 71.3% | hand 74.4% | 28 | 2 |
| 3-4 | C01 | Jurisdictional boundaries / botanical seed dormancy | chicken | hen 46.3% | egg 73.4% | 28 | 1 |
| 5-6 | C04 | Migratory goose counts / polar magnetic drift | chicken | egg 90.2% | feather 61.3% | 26 | 2 |
| 7-8 | C02 | Aurora colors / currency decimalization | key | piano 81.9% | shoe 56.9% | 26 | 1 |

In C03, foot to shoe falls from 71.3% to 10.8% and foot to hand rises from 17.8% to 74.4%. Shoe to foot stays above 99.9%. These are shares within the candidate panel. The four-node reference view keeps an edge if its mean share reaches 10% in either history. Keep the original 31-target denominator when drawing a subset. Preserve the raw scores and do not apply the display threshold to the primary analysis.

Save a machine-readable comparison of expected and observed values. If a discrepancy arises, inspect release version, orientation, eligibility filters, row normalization, averaging and rounding. Use the verified data and document unresolved discrepancies. Never alter an observation to match an illustration. Render C03 as the first dense comparison, then reproduce the others. No new model inference is necessary for these four examples.

## 4. Development, calibration and prospective protocol

Review recent original publications on human semantic and thematic associations, lexical priming, LLM persona research, representation geometry, dynamic networks and state identification. Verify the bibliography. For each proposed contribution state the closest precedent, what is added, the competing explanation and an outcome that would weaken the claim.

Create `plan/Phase_2_Protocol.md`. Divide fresh stimulus families into development and untouched evaluation sets. Keep related paraphrases, entities, templates and near duplicates together. Preserve held-out concepts for behavioral transfer. Label Phase 1 as prior evidence. Use local GPU reviewers blind to outcome and condition where feasible. Audit review disagreements, including sensitivity to the identity of the judge.

Calibrate multiple factual anchors across Qwen2.5-7B-Instruct and a feasible model from an independent family. Select anchors using only development material. Include arithmetic, geometry and simple object questions. Freeze the matching rule, model revisions and tokenizer templates. Match complete naturally generated answers through termination and their token positions within each model. Require equivalent visible answers across models, allowing differences in tokenizers. Record output probabilities, confidence differences, exclusions and retention rates. Report supplied-answer sensitivity measurements separately.

Pilot 32, 64 and 128 concepts. Estimate costs for 256 from actual throughput before scaling. Use nested panels spanning concrete and abstract domains, with unrelated probes and balanced types of relationship. Preserve enough independent families to power the primary comparison before spending the budget on graph size or optional interventions. Document a smaller feasible design if necessary.

Before opening held-out results, freeze the primary statistic, smallest effect worth detecting, planned uncertainty calculation, acceptable reliability, model comparisons, sample size, multiplicity rules and intervention criteria. Justify them using development data and a power or precision calculation. If the target exceeds available resources, state the detectable effect and mark insufficiently precise comparisons. Commit and push this freeze before evaluation. Subsequent exploratory changes require a dated amendment and new evaluation material for any fresh confirmatory claim.

## 5. Primary experiment | Do relations matter beyond vocabulary?

Construct coherent paired histories in which the same entities and word counts express different relationships. Use independently phrased versions of the same design. A minimal illustration is "The otter guides the heron. The raven guides the seal." versus "The otter guides the seal. The raven guides the heron." Extend this to natural conversations. Counterbalance entity assignments, syntactic frames, mention order and which condition appears first across families. Exclude tested cue words from the histories for the distant-probe analysis. Record any residual token, length, position and semantic imbalances.

For every independent family, include a relationship change and an order-only change that preserves relationships. Match how many entities move and the extent of repositioning where possible. Include ordinary topic contrasts, common neutral endings, different words expressing the same relations, word lists, shuffled words and exact resets as diagnostic controls. A single identical word bag gives a shared baseline for two matched histories. It cannot independently separate relationship and order effects.

Score whole responses and their registered termination variants. Use the Phase 1 adjustment for cue and target main effects on off-diagonal log probabilities. Let R denote the adjusted matrix, m the concept count, and d_r the vector of the off-diagonal differences between conditions in writing pass r. Use an identical direction convention across passes and families.

    T = dot(d_1, d_2) / [m (m - 1)]
    D_family = T_relationship_change - T_order_only
    Primary estimate = equally weighted mean of D_family over independent held-out families

Use the matched natural-answer population. Average repeated anchors within families according to the frozen rule. Also report retention by condition and the supplied-answer sensitivity. Estimate uncertainty by resampling whole families and use a paired randomization test only when justified by the experimental assignment. Report the effect in squared log-probability units with a 95% interval and the prespecified practical threshold. A positive T alone cannot distinguish lexical exposure from relational structure. If the interval for D includes zero, report unresolved incremental evidence. A narrow interval below the practical threshold and a wide interval demand different conclusions.

Store four distinct quantities for interpretation.

- Absolute complete-word probability and the total probability captured by the panel.
- Conditional share among non-self candidate responses, used for intuitive arrows.
- Adjusted association matrices R and their signed differences, used for the primary test.
- Unrestricted generated associations on a prespecified subset, including words outside the panel, response validity and agreement with scored rankings.

Compare directed neighborhood overlap, rank displacement, entropy, useful centrality measures, community stability and spectral changes against matched controls. A row-normalized matrix has constant outgoing strength, so use raw mass or a different statistic for that question. Define any conversion from strength to distance, any symmetrization and the treatment of negative values. Check sensitivity to panel size, normalization, network density and community algorithm seeds. Use family-level uncertainty and correct for multiple edge or layer comparisons. Repeated edges and model calls are measurements within families.

## 6. Secondary experiments | What generalizes?

### A. Behavioral transfer

Phase 1 assigned the proposed network predictor zero weight during development. Option reversal changed about a third of choices. Develop at least two independent behavioral measures, including a task without an option-order dependency. Compare open association, grouping, analogy or ranking tasks with complete-sequence scoring of balanced alternatives. Repeat prompts, swap orders and estimate test-retest and order sensitivity on development data. Use an independently defined scoring rubric. Freeze inclusion criteria and retain the failure counts.

Predict behavior on different vocabulary and unseen families from the network measured on the opposite rewrite. Branch each probe from the same completed conversation. Keep sibling probes independent. Compare no change, lexical and recency features, hidden representations, network features and combined forecasts. Include the original signed score and a separate unconstrained model trained with grouped development folds. Report actual coefficients and compare losses on identical held-out cases. Include uncertainty for improvement over both the strongest prespecified baseline and the zero-change forecast. Identical forecasts establish no gain for that fitted model. If reliability is inadequate, label the test inconclusive.

### B. Internal representations

Compare early, middle and late transformer layers, including the Phase 1 layer-21 comparison where applicable. Sample the final context position, answer, termination and cue positions. Separate shifts of the representation centroid from changes in pairwise geometry. Examine normalized distances, centered kernel alignment or representational similarity, and predictive transfer to unseen families. Account for shared cues, token position and layer selection. Report how much variation a low-dimensional drawing preserves. Topic retrieval and network prediction are different outcomes.

### C. Time and persistence

Use new controlled and ordinary conversations with abrupt switches, gradual mixtures, reversals, alternating topics, repetition, neutral washout and different histories ending in identical exchanges. Pilot 16 and 32 exchanges where feasible. Collect measurements at fixed checkpoints from fresh branches. Define reference states on independent material. Establish that endpoints can be distinguished before interpreting the path between them.

Compare a last-turn model, last-k model, equal history, exponential retention, a discrete switching model and a suitable state-space model. For a continuous baseline use z_t = alpha z_(t-1) + (1-alpha) u_t + error_t. Estimate parameters on development material. Compare prospective one-step and full-schedule errors using the same available information. Test the exploratory Phase 1 equal-history result on new ordinary topics. Examine individual changes, conditional variance, timing and hysteresis. Include the Phase 1 construction in which a switching process has the same mean as a gradual process. If the observations cannot distinguish them, report that limit directly.

### D. Replication and intervention

Repeat the primary contrast and the most reliable behavioral task on an independently developed model family that fits the local device. Use shared eligible families for direct model comparisons and separately report each model's coverage. Document constraints if a second family cannot be run. Conduct causal patching only after a repeatable, directionally defined network effect and independent behavioral transfer pass their prespecified controls. Include identity, random-direction and unrelated-position controls. Record unmet criteria as a skipped experiment.

## 7. Mandatory Gephi network atlas

Prioritize human-readable graphs of actual named concepts. Produce both dense overviews and enlarged neighborhoods. Each diagram must be reconstructible from released compact data. Use Gephi or Gephi Toolkit when available and verify the available version and export capabilities. If direct rendering fails, document the reason, use a reproducible force-directed alternative and deliver validated Gephi-compatible files. Identify the renderer used.

1. Build a neutral or equally weighted pooled reference graph for each panel. Use ForceAtlas2 or a documented equivalent. Save coordinates, reference community IDs, seed where supported, algorithm parameters and node identifiers. Use the same positions, zoom, node-size scale, edge scales and community colors for A, B, signed changes and every time point in that comparison. Do not infer movement from independently optimized layouts.
2. Show real directed edges. Use curved arrows for reciprocal links, transparent fine lines in dense views, stronger lines for high weights, legible contrast and selectively labeled overview nodes. Make all concept names available in a zoomable vector view and the graph files. Use meaningful community colors and node sizes. Specify what every encoding represents.
3. Show more than one neighbor per cue in the dense view. Pilot a union of the strongest 5 to 10 outgoing edges per cue across conditions and a denser sensitivity view. Keep the same displayed edge set for matched panels and state the retained density. Supply the full measured weighted graph for selected examples. Keep thresholds out of the primary statistic.
4. Show A and B, then a change map. Label the sign, such as A minus B. Keep changes in conditional share separate from adjusted log-score differences. For software requiring nonnegative display weights store magnitude as weight and retain sign and original values as attributes. Distinguish replicated direction from single-pass anomalies. Provide uncertainty only when justified by independent observations.
5. Produce eight to twelve illustrated cases spanning the four historical examples, new prospectively selected cases, representative stable examples and clearly marked exploratory extremes. For each show brief actual conversation excerpts, the common question and answer, the network, numeric edges for both wordings, and a plausible alternative explanation. If a planned contrast is absent, show the observed result.
6. Include a dense full-network overview, a matched A/B/difference spread, community stability, an enlarged cue neighborhood, stable versus variable links, a temporal sequence with fixed positions and a comparison with representation geometry. Show a multilayer graph only where corresponding nodes and edges have a defensible meaning.

Export selected networks to GEXF and compact node and edge CSV files. Include GraphML or a small Gephi project when useful. Keep node IDs, labels, coordinates, community identities, source, target, condition, model, anchor, pass, weight, units and difference sign available. Round-trip the files and check direction, IDs, counts and numeric values. Inspect in Gephi if available. Deliver vector PDF and SVG for final graphics and PNG previews where useful.

## 8. Output locations and completion

| Path | Required content |
|---|---|
| `plan/Phase_2_Protocol.md` | Design, literature, hypotheses, pilot decisions and frozen tests |
| `RESEARCH_LOG.md` | Append dated Phase 2 milestones, deviations, failures and reproducible commands |
| `results/ada_associations_v2/` | Protocol snapshot, cohort flow, aggregate and family estimates, controls, uncertainty, device and resource receipts, figure sources, checksums and data dictionary |
| `results/ada_associations_v2/networks/` | Selected complete weights, Gephi files, layouts and export checks |
| `figures/phase2/` | All final network and statistical figures, with documented input files and units |
| `report/phase2/Phase_2_Experimental_Report.pdf` | Compiled internal research report |
| `report/phase2/Phase_2_Network_Atlas.pdf` | Compiled network atlas with full-page graphs and case studies |
| `report/phase2/` | All LaTeX sources, bibliography, generated tables and build instructions for both PDFs |

Explain the science intuitively before the equations. Compare the new estimates with Phase 1 on comparable populations. Report the nearest prior work, evidence for and against each claim, potential confounds, unanswered questions and the strongest defensible contribution. Make it clear when earlier text was still accessible to the model. Avoid any claim of memory after context removal without a direct test.

Run implementation tests, verify independent reconstruction of key estimates, regenerate final graphics and both PDFs from released compact data in an isolated build location, and inspect every rendered page. Resolve unreadable labels, clipped arrows, incorrect signs, ambiguous denominators, broken references and layout problems. Recheck Phase 1 checksums. Keep all final TeX, bibliography, figure files, PDFs and key results in Git. Exclude model weights, large tensors, redundant exports, caches, build debris and credentials. Document how to recover omitted inputs.

Review staged files and sizes. Commit at coherent milestones and push only to main. Verify the remote commit against the intended local HEAD. If a push is blocked, report the exact reason and unpushed commits. Finish with the evidence for each hypothesis, effect sizes and intervals, failed or skipped stages, paths to both PDFs and the Gephi exports, verified checks and a publication-readiness assessment. Do not begin writing the conference paper.
