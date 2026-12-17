# Persona Associations

This experimental study asks whether two conversations that end in exactly the same answer leave reproducible differences in a language model's concept relationships, and whether those differences predict a later decision. Phase 1 used Qwen2.5-7B-Instruct as its primary model and Qwen2.5-1.5B-Instruct for the locked replication. Phase 2 introduced controlled rosters and visible-history forecasts. Phase 3 tests organically elicited vocabularies, implicit decision priorities and longer histories on three architectures. The original proposal and the two amended research plans are in [plan/](plan/). The [research log](RESEARCH_LOG.md) records calibration, instrument changes and failures.

## Phase 9

Can the right conversation improve a prediction about entirely different words even when every conversation ends in the same factual answer? Phase 9 assigned 1,152 new families to 288 matched quartets, including 192 families with a full 64 × 64 association network. For each eligible quartet, the frozen Phase 8 sparse observer made four correct-source and twelve substituted-source predictions. Eight separate families served as numerical pilots. [Protocol](plan/Phase_9_Protocol.md) · [Pre-observation registration](https://github.com/mantzaris/persona-associations/commit/274ae96928726ba366d3a393ae1ff7f9731d9136) · [Checkpoint-name correction](plan/Phase_9_Checkpoint_Corrigendum.md)

| Checkpoint | Complete quartets | Correct source | Matched substitute | Difference, percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Phi-4-mini-instruct | 266 | 58.36% | 50.47% | +7.89 (+4.48 to +11.31) |
| Qwen2.5-7B-Instruct | 288 | 53.47% | 51.13% | +2.34 (−0.75 to +5.44) |

Phi independently reproduced the roughly eight-point advantage (exact one-sided p = 0.00000273). On the same 266 complete quartets the direct Phi-minus-Qwen difference was +5.83 points (+1.28 to +10.40, Holm p = 0.0274). A Phi covariance pattern joining two directed associations with four distinct words also replicated (Holm p = 0.0115). None of 96 individually nominated link tests passed familywise correction. Adding sparse residual connections to the global-plus-low-rank forecast gave +0.0015 cosine (−0.0009 to +0.0039), and the residual graph failed its registered comparison against all three competitors (Holm p = 0.592). [Independent decisions](results/ada_associations_v9/decisions_9.json) · [Prediction estimates](results/ada_associations_v9/predictions_9.json) · [Four-word results](results/ada_associations_v9/templates_9.json)

Phi’s advantage was +8.27 points (+4.92 to +11.56) after removing the shared order direction from both wordings. Removing a broader 67-dimensional source basis for cue strengths, response strengths and concentration reduced the estimate to −1.00 points (−4.26 to +2.13). Excluding words semantically related to the quartet’s topics retained 58.9% of target coordinates and gave +1.75 points (−1.79 to +5.29). These controls locate much of the frozen observer’s signal in broad, family-varying response patterns. [Adjustment estimates](results/ada_associations_v9/controls_9.json) · [Group influence](results/ada_associations_v9/group_influence.json)

The independent vocabulary contained 32 new words. Across six complete held Phi quartets, the historically fitted modes gave a signed prediction cosine of +0.050 (+0.034 to +0.068). A map fitted on the new vocabulary gave +0.023 (−0.067 to +0.125). In the controlled-delay experiment both checkpoints showed smaller mean association changes with more intervening neutral turns. None of the twelve eight-mode slope forecasts had an interval wholly above zero for squared-error improvement over a zero-change forecast. [Vocabulary and intervention results](results/ada_associations_v9/extensions.json)

The experimental report answers all 24 scientific questions. The atlas includes ordinary word graphs, networks whose nodes are directed associations, and six measured conversation examples with native probabilities and forecasts. [Experimental report](report/phase9/Phase_9_Experimental_Report.pdf) · [Network atlas](report/phase9/Phase_9_Network_Atlas.pdf) · [Vector figures](figures/phase9/) · [Gephi graphs](results/ada_associations_v9/networks/) · [Reproduction guide](results/ada_associations_v9/REPRODUCE.md)

## Phase 8

Phase 8 asks whether directed word associations change together when the same conversation is reordered, and whether those changes identify a particular conversation across independent rewrites. Each of 384 new families was assigned to one of 96 matched quartets. The observer saw only off-diagonal changes among 32 words and predicted changes among 32 entirely different words. The two models used the same frozen procedure. [Protocol](plan/Phase_8_Protocol.md) · [Pre-acquisition registration](https://github.com/mantzaris/persona-associations/commit/d067ac676e87b1e56ab53982478e8aec81e11344)

| Checkpoint | Four-way family matching, 95% interval | Graph minus rewired cosine, 95% interval | Graph minus global cosine, 95% interval |
| --- | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 24.74% [20.83, 28.65] | +0.097 [+0.062, +0.133] | −0.053 [−0.090, −0.015] |
| Phi-4-mini-instruct | 24.72% [20.51, 28.93] | +0.129 [+0.102, +0.155] | −0.151 [−0.184, −0.118] |

Chance identification was 25% and the preregistered practical threshold was 30%. Qwen contributed 96 complete matching quartets and Phi contributed 89. The topology test required improvement over both comparators. The independently reconstructed analysis returned Holm-adjusted p = 1 for all four registered decisions. [Primary results](results/ada_associations_v8/primary.json) · [Independent replay](results/ada_associations_v8/independent.json)

A signed pattern linking pairs of associations with four distinct words replicated across the two historical cohorts on both checkpoints, including after adjustment for output concentration, marginal effects, self-association and text. On 32 fresh families, the corresponding adjusted aggregate test passed on Phi (Holm p = 0.0352). Qwen’s adjusted p was 0.0618. None of 96 individual link-by-adjustment tests passed in the fresh analysis. On the same 32 families, 16 cells selected before measurement recovered order on 87.5% of Qwen families and 90.6% of Phi families. [Exploratory template test](results/ada_associations_v8/template_fresh.json) · [Probe budgets](results/ada_associations_v8/synthesis.json)

The internal experimental report answers all twenty scientific questions. The network atlas traces measured word probabilities through the signed network to actual withheld predictions and anonymous conversation matches. The release includes the native Gephi graphs, compact probability records and offline build instructions. [Experimental report](report/phase8/Phase_8_Experimental_Report.pdf) · [Network atlas](report/phase8/Phase_8_Network_Atlas.pdf) · [Vector plates](figures/phase8/) · [Gephi files](results/ada_associations_v8/networks/) · [Reproduction guide](results/ada_associations_v8/REPRODUCE.md)

## Phase 7

Phase 7 asks whether conversation order can be recovered from association changes among entirely different words. Each observer sees one rewriting and 32 cue and response words. It forecasts changes measured in a second rewriting on the other 32 words. Four alternative word splits, both directions of prediction and both wordings contribute one score per topic family. The prospective registration assigned 260 fresh families to each checkpoint. The masked predictors, block assignments, competitors, tests, practical thresholds and numerical tolerances were published before acquisition. [Registration](https://github.com/mantzaris/persona-associations/commit/f0858875dbc1f3c77c23c5035ba02ada7f334fcc) · [Opening receipt](results/ada_associations_v7/opening.json) · [Protocol](plan/Phase_7_Protocol.md)

| Model | Eligible | Population recovery, 95% family interval | Strength-matched random | Word ridge | Holm p for recovery | Holm p for superiority |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 260/260 | 158/260, 60.8% [54.6, 66.5] | 76.9% | 78.1% | 0.000930 | 1.0 |
| Phi-4-mini-instruct | 240/260 | 159/240, 66.25% [60.0, 72.1] | 82.5% | 84.2% | 0.00000107 | 1.0 |

Both registered population predictors recovered order above chance across independent wordings with no shared concepts. All four registered paired comparisons favored a competitor on the continuous endpoint. The randomized comparator averages 24 separately fitted maps. The population predictor’s mean cosine fell below the randomized and word-space predictors by 0.131 and 0.116 on Qwen, and by 0.110 and 0.098 on Phi. All four paired 95% intervals excluded zero. A separate matrix contraction from the compact measurements reproduced every family direction and all four registered decisions. [Primary results](results/ada_associations_v7/primary.json) · [Four decisions](results/ada_associations_v7/tables/confirmatory_decisions.csv) · [Independent verification](results/ada_associations_v7/independent.json)

Compressing each measured 64 × 64 network to 64 directed population coordinates retained same-word order recovery of 73.8% on Qwen and 73.3% on Phi. The full square reached 91.9% and 88.8%. PCA at the same dynamic dimension reached 90.8% and 87.1%, with a larger shared basis. An exploratory word selector used the same 48-byte learned dictionary, 512 bytes per history and 64 cue probes as the eight-role code. It recovered 88.5% and 83.8%, improving accuracy by 14.6 [8.5, 20.8] and 10.4 [4.2, 16.7] percentage points in paired comparisons. The eight-role code missed its five-point noninferiority margin on both models. When the registered endpoint-disjoint predictor was applied with self-associations masked, it recovered 46.5% on Qwen and 61.7% on Phi. On the 240 jointly eligible families, raw cross-model transfer reached 50.8% in either direction. A word-level map trained on paired historical examples reached 84.2% from Qwen to Phi and 90.8% in reverse. [Compression](results/ada_associations_v7/compression_fresh.json) · [Equal-storage comparison](results/ada_associations_v7/bitmatched_fresh.json) · [Sensitivity analyses](results/ada_associations_v7/observer_sensitivities_fresh.json) · [Transfer](results/ada_associations_v7/transfer_fresh.json)

The [experimental report](report/phase7/Phase_7_Experimental_Report.pdf) and [network atlas](report/phase7/Phase_7_Network_Atlas.pdf) provide the full mathematical results, directed network maps, conversational examples and 17 scientific assessments. The compact release includes [numerical tables](results/ada_associations_v7/tables/), [native Gephi graphs and edge files](results/ada_associations_v7/networks/), a [data dictionary](results/ada_associations_v7/DATA_DICTIONARY.md) and [reconstruction instructions](report/phase7/BUILD.md).

A replay of the Phase 6 secondary forward one-hop comparison found that Qwen’s fitted strength-null multiplier was zero. All 158 naturally eligible families tied. With a common positive multiplier, genuine topology recovered 64.6% and the averaged strength-null operator recovered 64.9%. The paired difference was −0.3 percentage points, with a 95% family interval of −7.3 to +6.6. These estimates concern the secondary comparison. The original Phase 6 registered decisions appear below. [Calibration audit](results/ada_associations_v7/phase6_audit.json)

The archived 64-word squares captured 39.0% of Qwen’s and 36.4% of Phi’s probability mass. The five strongest named responses accounted for 98.8% and 99.4% of that captured mass. Separate cue and destination roles partly reproduced the eight semantic themes used to construct the vocabulary. Static edge ranks correlated with the Edinburgh Association Thesaurus at 0.320 and 0.353 across 63 overlapping cues. [Research plan and literature](plan/Phase_7_Research_Plan.md) · [Network theory](plan/Phase_7_Network_Theory.md) · [Structural results](results/ada_associations_v7/structure.json) · [Semantic and human comparisons](results/ada_associations_v7/semantics.json)

## Phase 6

Phase 6 measured a directed 64-concept association network and 16 additional response-only words in 160 new topic families per model. A labeled wording supplied changes on 32 cues. A frozen observer used those changes to distinguish AB from BA on 32 different cues in an independent rewrite. Each family contributed one decision. Four neutral histories supplied the reference for each checkpoint. [Research plan](plan/Phase_6_Research_Plan.md) · [Network theory](plan/Phase_6_Network_Theory.md) · [Prospective protocol](plan/Phase_6_Protocol.md) · [368-input registration](https://github.com/mantzaris/persona-associations/commit/1a6bb459c64fc6cdf957fce61b47a36433b123bc)

| Model | Graph recovery, 95% family interval | Non-network | Strength-matched null | Holm p, above chance | Holm p, superior to both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 101/158, 63.9% [56.3, 71.5] | 62.7% | 62.7% | 0.000870 | 0.754 |
| Phi-4-mini-instruct | 103/148, 69.6% [62.2, 77.0] | 68.2% | 67.6% | 0.00000419 | 0.754 |

Both checkpoints recovered order above chance after exact factual matching and Holm correction. The genuine graph improved accuracy by 1.3 percentage points over each Qwen control and by 1.4 and 2.0 points over the Phi controls. Every paired interval included zero, and each observed gain fell below the registered three-point threshold. These findings establish transferable order information on the measured words. The data leave a smaller or imprecisely estimated benefit of genuine connectivity unresolved. [Primary results](results/ada_associations_v6/primary.json) · [Independent test replay](results/ada_associations_v6/independent_audit.json)

Exact disjoint-cue forecasts got individual edge directions right 51.9% of the time on Qwen and 52.3% on Phi. With a single anonymous history, graph-based identification reached 52.4% and 52.5%. A vector observer given the same cue identities in the labeled and anonymous histories reached 61.7% and 58.3%. In the separate finite-observation study, 256 simulated words per cue and history yielded paired graph recovery of 58.4% and 56.9% using raw counts. Adding neighbor smoothing to a neutral prior gave no resolved accuracy gain. [Exact paired estimates](results/ada_associations_v6/tables/confirmatory_effects.csv) · [Finite-observation results](results/ada_associations_v6/finite.json)

After 64 identical intervening exchanges, mean total variation between orderings fell to 1.59% on Qwen and 1.10% on Phi among complete trajectories. At that lag the graph recovered 4/8 and 7/8 eligible families. The small temporal cohorts leave the population recovery rate and functional form of decay uncertain. [Temporal results](results/ada_associations_v6/temporal.json)

The experimental report gives the four registered decisions, mathematical derivations and answers to the fourteen scientific questions. The network atlas pairs the measured networks with the exact conversations, including strong forecasts and reversals. [Experimental report](report/phase6/Phase_6_Experimental_Report.pdf) · [Network atlas](report/phase6/Phase_6_Network_Atlas.pdf) · [Worked Qwen forecast](figures/phase6/prediction_qwen.pdf) · [Model and control comparison](figures/phase6/competing_methods.pdf) · [Gephi networks and compressed edge tables](results/ada_associations_v6/networks/) · [Data dictionary](results/ada_associations_v6/DATA_DICTIONARY.md) · [Offline reproduction](report/phase6/BUILD.md) · [Verified clean rebuild](results/ada_associations_v6/reconstruction.json) · [Release checksums](results/ada_associations_v6/checksums.sha256)

## Phase 5

Phase 5 tests whether the order of earlier conversational turns can be identified from subsequent association probabilities after independent rewriting and an identical factual ending. A separate test asks whether four-condition distance geometry is more reproducible within its own topic family than in other families with the same schedule. The prospective release fixed 160 new evaluation families, the two FP32 primary checkpoints, two hypotheses per checkpoint, and a 279-input hash register before any evaluation response. [Research plan](plan/Phase_5_Research_Plan.md) · [Measurement theory](plan/Phase_5_Measurement_Theory.md) · [Statistical protocol](plan/Phase_5_Protocol.md) · [Prospective registration](https://github.com/mantzaris/persona-associations/commit/c7513f5f121dada7a4eb81ceecbfb8106d764411)

After eight identical common exchanges, six probe distributions identified the correct order across independent rewrites in 131/160 naturally eligible Qwen families (81.9%) and 134/149 Phi families (89.9%). For the same topic pair, four-order distance correlations exceeded those of schedule-matched other pairs by 0.060 on Qwen and 0.068 on Phi. All four registered model-by-hypothesis tests passed Holm correction. Eleven Phi families missed the exact factual-answer gate. Including their supplied-answer observations gave 145/160 correct. The two FP32 models’ matching margins correlated 0.334 across mutually eligible pairs. [Primary results](results/ada_associations_v5/primary.json) · [Independent arithmetic check](results/ada_associations_v5/independent_audit.json) · [Exploratory cross-architecture comparison](results/ada_associations_v5/architecture_geometry.json)

The leading named associate stayed the same in 96.8% of Qwen and 98.4% of Phi cue-by-wording comparisons. Smaller probability shifts across several cues still supported accurate pairing. The estimated lower bounds on information about the binary assignment were 0.317 and 0.529 bits with the labeled references supplied. With four histories, matching from distances alone identified 38.1% of individual orders on each model, against 25% chance. Joint matching on named distributions recovered 23.8% and 32.9% of full four-order permutations. Neither checkpoint recovered a complete eight-order assignment. The results concern controlled orders under visible context. [Secondary results](results/ada_associations_v5/secondary.json) · [Conditional information bounds](results/ada_associations_v5/tables/registered_binary_information.json)

The report and atlas contain the temporal, cue-selection, recency and attention experiments, calibrated probability ledgers and dense Gephi exports. [Experimental report (PDF)](report/phase5/Phase_5_Experimental_Report.pdf) · [Network atlas (PDF)](report/phase5/Phase_5_Network_Atlas.pdf) · [Vector figures](figures/phase5/) · [Data dictionary](results/ada_associations_v5/DATA_DICTIONARY.md) · [Reproduction guide](report/phase5/BUILD.md) · [Clean rebuild receipt](results/ada_associations_v5/reconstruction.json) · [Release checksums](results/ada_associations_v5/checksums.sha256)

## Phase 4

Two fixed ends of the same conversation can surround very different earlier turn orderings. Phase 4 scores the later association network after eight identical neutral exchanges and a matched factual answer. Qwen2.5-7B and Phi-4-mini were evaluated in FP32 with TF32 disabled on 32 new topic families each. An eight-family BF16 NeMo cohort provides a descriptive comparison. The protocol and its 114 checksummed inputs were on GitHub before the first held-out response. [Frozen registration](https://github.com/mantzaris/persona-associations/commit/c67c5515103e0ffeb08e03b75d60e433b14a6717) · [Research plan](plan/Phase_4_Research_Plan.md) · [Protocol](plan/Phase_4_Protocol.md)

After eight common exchanges, mean blocked-order total variation on the measured response partition was 3.09 percentage points on Qwen and 2.63 on Phi. Within-topic rearrangements of the same displacement gave 2.58 and 2.36 points. Cross-wording matching recovered order in 22 of 32 and 20 of 28 eligible families. None of the six registered tests passed Holm correction. A validation-selected damped update reduced one-step forecast error in both primary models. The joint persistence and forecasting hypothesis failed. Independent implementations recovered the six statistical decisions. [Results](results/ada_associations_v4/findings.json) · [Independent verification](results/ada_associations_v4/independent_hypotheses.json) · [Measurement theory](plan/Phase_4_Measurement_Theory.md)

An independently batched NeMo dictionary measurement assigned 100.27% total probability to 1,614 words for the cue *key*. Reusing a single conditional distribution at every token prefix gave 98.85% for the same words and context. The original and corrected measurements are available together. [Dictionary method comparison](results/ada_associations_v4/dictionary_method_audit.csv)

The internal report and atlas include empirical missing-mass bounds, exact and unrestricted responses, shared-layout directed networks, temporal trajectories, controlled interventions and natural-versus-supplied factual cohorts. [Experimental report (PDF)](report/phase4/Phase_4_Experimental_Report.pdf) · [Network atlas (PDF)](report/phase4/Phase_4_Network_Atlas.pdf) · [Data dictionary](results/ada_associations_v4/DATA_DICTIONARY.md) · [Reproduction guide](report/phase4/BUILD.md)

## Phase 3

Phase 3 examines how much of a free-association response distribution can be recovered, which apparent leading words survive vocabulary expansion, and whether implicit conversational decisions generalize to other topics. Qwen2.5-7B, Phi-4-mini and Mistral NeMo 12B were measured on the external RTX 5000 Ada. The primary word dictionary, statistical tests, decision thresholds, frozen fits and evaluation families were published before held-out acquisition. [Prospective protocol](plan/Phase_3_Protocol.md) · [Registration commit](https://github.com/mantzaris/persona-associations/commit/9107919ecd1a6bac60c7e7929f28247add7ec26e)

The original organic dictionary covers 89.8%, 89.6% and 75.5% of independent greedy responses on 144 seed cues for Qwen, Phi and NeMo. On the 18 repeatedly probed cues, its 1,614 complete word events capture 83.3%, 79.9% and 59.2% of unconditional response probability. The corresponding original 32 words capture 5.5%, 2.8% and 2.5%. The fixed 120-word panel, the full dictionary and the separate 2,183-word growth study have different scopes. [Full-dictionary measurements](results/ada_associations_v3/dictionary_mass_summary.json) · [Expansion and independent validation](results/ada_associations_v3/frontier_summary.json)

All 480 priority histories produced the same exact terminated factual answer. Across the 16 held-out topics, none of the six primary model–priority combinations passed the registered perspective-direction test. The strongest named associate stayed unchanged across opposing decisions in 96.6% of Qwen, 99.2% of Phi and 97.8% of NeMo comparisons. The development rank-four representation increased opposite-wording prediction error by 38.1%, 24.7% and 25.4% relative to predicting zero change. No independent behavioral instrument passed the reliability gates.

On eight new ordinary-topic families, the last-turn minus equal-history forecast MSE was −0.030 [−0.090, 0.022] on Qwen and 0.008 [−0.027, 0.044] on Phi. Both primary models oriented five of eight independently worded ordinary endpoints. NeMo oriented four of four and its forecast gain also spanned zero. The matched-length experiment did not reproduce Phase 2’s equal-history advantage or identify a unique memory kernel. Longer explanations elicited 96.9–100% direct priority recognition on the primary models. The independent behavioral transfer gates remained unmet. [Temporal family estimates](results/ada_associations_v3/time_families.csv)

Earlier order still changed what the models associated. After eight identical neutral exchanges, reversing two equal-count earlier blocks produced mean BF16 lower bounds on total variation of 4.43, 2.70 and 4.12 percentage points on ordinary Qwen, Phi and NeMo histories. A post hoc FP32 check on the first ordinary family used two cues and four named responses. Its lower bounds were 2.06 points on Qwen and 2.05 on Phi, down from 5.58 and 4.07 on the same BF16 support. Identical-input repeats agreed exactly. [Per-family order effects and FP32 check](results/ada_associations_v3/order_effects.json)

A forecast using the last measured two-coordinate state improved on persistence and scheduled-input forecasts for both content types on both primary models. Transferring Qwen’s fit to NeMo lost to persistence. During numerical verification, one Qwen square-network row exceeded unit probability. A coherent prefix-tree remeasurement in BF16 and FP32 recovered valid probabilities. The original rows and their four full-matrix hashes are archived. [Forecasts](results/ada_associations_v3/bivariate_forecasts.csv.gz) · [Numerical audit](results/ada_associations_v3/score_implementation_audit.json)

The [experimental report](report/phase3/Phase_3_Experimental_Report.pdf) and [network atlas](report/phase3/Phase_3_Network_Atlas.pdf) document the mathematical guarantees, failed behavioral instruments, matched-anchor comparisons and time-resolved forecasts. The release includes [principal results](results/ada_associations_v3/findings.json), [whole-topic estimates](results/ada_associations_v3/family_estimates.csv), [secondary measurements](results/ada_associations_v3/secondary_findings.json), [vector figures](figures/phase3/) and [Gephi files](results/ada_associations_v3/networks/). [Data dictionary](results/ada_associations_v3/DATA_DICTIONARY.md) · [Offline reproduction](report/phase3/BUILD.md)

## Phase 1 experimental findings

All 55 held-out topic pairs produced the same correct natural answer across four histories, at both anchors, on 7B. The full-word association contrast repeated across two writing passes, with mean T = 0.6541 and topic-bootstrap 95% interval [0.5906, 0.7209]. The prespecified relation score received zero weight in the development-fitted choice forecast. Held-out mean squared error was 0.04782 with or without this score, compared with 0.04582 for predicting zero change. Word lists reproduced a substantial portion of the network result. The 1.5B checkpoint gave the wrong answer to every calendar anchor, leaving zero complete natural two-anchor replication pairs.

Development selected zero retention for the association forecast. Across 12 held-out scenario families it tied the last-turn model. Its whole-schedule MSE advantage over exchange count was 0.00221 [−0.00472, 0.00906]. All four prerequisites for the answer-site intervention failed, so no patching effect was measured.

Read the [internal experimental report](report/Persona_Associations_Experimental_Report.pdf) for hypothesis status, individual trajectories, controls and limitations. The [association maps](figures/03_association_networks.pdf), [behavioral forecasts](figures/05_behavioral_transfer.pdf), [reversal and washout curves](figures/06c_forecast_traces.pdf) and [full schedule atlas](figures/06d_schedule_atlas.pdf) are standalone vector PDFs. The [data dictionary](results/DATA_DICTIONARY.md) identifies the rows, units, inputs and uncertainty for each result. The [release manifest](results/ada_associations_v1/manifest.json) records the realized study population and device.

## Environment

Use Python 3.10, a CUDA 12.8-compatible NVIDIA driver and the external RTX 5000 Ada Generation with 32 GB. The worker masks the single matching device by its full physical UUID before importing PyTorch. The original Phase 1 subject models and both automated reviewers use unquantized BF16 weights. The primary evaluations in Phases 4 through 7 use FP32 with TF32 disabled. All model calls, neural embedding reads, numerical theory checks, fitting and resampling run on the external card. Tokenization, plotting, storage and LaTeX compilation use the host.

~~~sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock
python scripts/prepare.py models
python scripts/study.py preflight
python -m unittest discover -s tests -v
python scripts/study.py validate-inputs --model 7B
python scripts/study.py test --model 1.5B
python scripts/study.py test --model 7B
python scripts/study.py theory
~~~

Allow about 42 GB for the four model weight sets plus space for reduced checkpoints. Model preparation retrieves pinned revisions from the model authors and checks reviewer shard hashes. The subject reader verifies the revision of every local shard against the Hub download metadata. TeX Live with latexmk, BibTeX, lmodern and the standard LaTeX extra packages supports the offline report.

## Regenerate the measurement

Use a fresh filesystem copy for a numerical rerun so that locally measured times and memory do not overwrite the archived receipts. The public results directory supplies the committed protocol, registered stimuli and automated ratings. Each base block has a local SHA-256 checkpoint tied to the exact history and code. The separate literal-suffix and spelling measurements resume at block boundaries.

~~~sh
for model in 1.5B 7B; do
  python scripts/study.py pilot --model "$model"
  python scripts/study.py develop --model "$model"
  python scripts/study.py alternates --model "$model" --training-only
  python scripts/study.py words --model "$model" --training-only
done
python scripts/study.py calibrate-words
python scripts/study.py evaluate --model 7B
python scripts/study.py replicate --model 1.5B
python scripts/study.py second --model 7B
python scripts/study.py controls --model 7B
for model in 7B 1.5B; do
  python scripts/study.py alternates --model "$model"
  python scripts/study.py words --model "$model"
done
python scripts/study.py analyze
python scripts/study.py intervene
python scripts/study.py robustness
python scripts/study.py audit-choices
python scripts/study.py dynamics --model 7B
python scripts/study.py trajectory-diagnostics
python scripts/study.py source-sensitivity
~~~

The four gated base stages require the local registration to match the one committed in Git. Calibration estimates are recomputed from pilot and development units. Prospective coefficient tuning uses development topics. All held-out items, histories and layer choices come from the registration. The first eight locked pairs also receive a second vocabulary and prompt-format checks. The restricted causal study depends on the four registered controlled contrasts. Timing fields, allocator usage and small floating-point discrepancies can vary with hardware and library kernels.

## Regenerate the automated material review

Two separate local models rate the material. A fresh local adjudication pass resolves disputes, and an independent local parser audit checks complete response texts. The model-based ratings and stimulus sets are already released. To regenerate the material audit, run the following stages in the shown order, after pilot and development measurement. Each role uses the blinded prompts in the source code. The original arbitrary-label adjudication remains archived alongside the final explicit verbal verdicts.

~~~sh
for role in qwen phi adjudicate; do
  python scripts/study.py review --role "$role"
done
python scripts/study.py reconcile
for action in write-qwen write-phi screen-qwen screen-phi resolve; do
  python scripts/study.py material --action "$action"
done
python scripts/study.py calibrate-words
python scripts/study.py assemble
python scripts/study.py domains
~~~

At original registration, the calibrated source and screened materials were committed on main, then the freeze command wrote a prospective protocol that was committed before evaluation. The committed lock is retained on a reproduction. Caches, weights, full token responses and local reduced tensors are excluded from Git. The acquisition script and the commands above recreate them.

## Rebuild the report offline

The compact public tables suffice to reconstruct the figures and internal report. Use the pinned host plotting packages and TeX Live. A GPU and model weights are unnecessary for this path.

~~~sh
python scripts/study.py plot
python scripts/study.py report
python scripts/study.py verify-release
~~~

## Phase 2 study

Phase 2 tests whether changing the partners in a conversation leaves a repeatable association change beyond an equally large order-only edit. The two models receive identical visible factual answers before independent association and behavioral probes. The largest selected graph has 256 named concepts and 65,280 directed non-self links.

For the registered 32-concept panel, the mean repeatable change attributable to swapping partners beyond the order control was 0.000245 [−0.000646, 0.001295] in Qwen and −0.000223 [−0.000863, 0.000519] in Phi, in squared log-probability units. Both family-bootstrap intervals lie within the prespecified ±0.01 band. Both models could identify partners when asked directly. The separate behavioral and representation tests did not establish predictive transfer. Across eight fresh ordinary topic pairs, equal weighting of the visible history forecast later network states better than either the last exchange or a short recent window.

- The [prospective protocol](plan/Phase_2_Protocol.md) records the development decisions and the [frozen coefficients](results/ada_associations_v2/freeze.json). The registration commit is [247fff7](https://github.com/mantzaris/persona-associations/commit/247fff718bbd8a2625f1bb2a4733f8bb4663e9ff).
- The [experimental report](report/phase2/Phase_2_Experimental_Report.pdf) covers the primary contrast, behavioral reliability, internal geometry, time and independent replication. The [network atlas](report/phase2/Phase_2_Network_Atlas.pdf) gives matched maps, numerical anecdotes, communities and fixed-coordinate trajectories.
- The [data dictionary](results/ada_associations_v2/DATA_DICTIONARY.md), [network exports](results/ada_associations_v2/networks/), [vector figures](figures/phase2/) and [rebuild guide](report/phase2/BUILD.md) connect the release to its measurements.
