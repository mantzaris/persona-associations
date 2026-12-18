# Persona Associations

**Collective reorganization of concept association networks in large language models under conversational perturbations**

Imagine one conversation about Brazilian weather and another about cybersecurity. Both end with "Is a banana a fruit?" and the model replies "Yes" to both. Now give each conversation the cue *piano*. How likely is the complete reply *music*? Could the change in that probability tell us anything about a different pair of words? The banana question illustrates the idea. The final experiment isolated order by presenting the same exchanges in two sequences. The factual answer was a single digit, 3 or 4, and probes measured other response probabilities after that answer. [Original proposal][proposal] / [Phase 9 protocol][p9]

The starting point in behavioral psychology was the observation that a cue can bring different associations to mind in different contexts. The experiments translate this into an observable property of language models by measuring the probability of a particular reply under a specified conversation and probe. Over nine phases the question shifted from whether a "persona" predicts later choices to which changes repeat across rewrites, reach other words and carry information about the particular conversation. The measurements concern model behavior under visible context. [Research plan][p1] / [Research log](RESEARCH_LOG.md)

## Executive summary

**On Phi-4-mini-instruct, the right conversation helped predict the effect of reordering a separately written conversation about the same topics.** A predictor frozen before Phase 9 observed associations among 32 source words. It forecast the direction of change among 32 different target words. One score used the correct source family. The Phase 9 comparison substituted each of three other families matched on the schedule, factual anchor and literal bookends. The difference is in percentage points (pp) of correct order recovery. [Design][p9] / [Prediction estimates][pred9]

| Cohort scored with the same sparse predictor | Qwen2.5-7B-Instruct | Phi-4-mini-instruct | Role in the evidence |
| --- | ---: | ---: | --- |
| Phase 7 | -5.60 pp | +8.19 pp | Historical, secondary analysis in Phase 8 |
| Phase 8 | -2.60 pp | +8.15 pp | Historical by the time Phase 9 was designed |
| Phase 9 | +2.34 pp | **+7.89 pp** | Independent, preregistered confirmation on Phi |

The first two rows motivated the third. Phase 9 assigned **1,152 new conversation families** to 288 matched quartets. Phi had 266 complete eligible quartets. Correct-source recovery was **58.36%**, compared with **50.47%** for matched substitutes. The advantage was **+7.89 pp** (95% whole-quartet interval **+4.48 to +11.31**, exact one-sided *p* = 2.73e-6). The interval includes the historical eight-point effect and extends below the five-point practical benchmark. Qwen had 288 eligible quartets and recovered order on 53.47% versus 51.13% (+2.34 pp, 95% interval -0.75 to +5.44). On the 266 quartets eligible for both checkpoints, the directly paired Phi-minus-Qwen difference was **+5.83 pp** (+1.28 to +10.40, two-sided Holm-adjusted *p* = 0.0274). [Phase 7 source table][hist7] / [Phase 8 source table][hist8] / [Phase 9 estimates][pred9] / [Independent decisions][dec9]

An adjusted Phi network pattern relating pairs of associations with four different words also reproduced (Holm *p* = 0.0115). The evidence is for the aggregate pattern. None of 96 individual link-by-adjustment tests survived correction, and adding sparse residual connections failed the registered joint test against strong alternatives. When the ordering was hidden, four-way identification from the changes stayed close to its 25% chance level. Broad, conversation-dependent changes in response probabilities are the best-supported interpretation. [Aggregate test][tmpl9] / [Individual tests][links9] / [Residual comparisons][pred9] / [Identification][id9]

[![Correct-source advantage in order recovery and cosine across the Phase 7, 8 and 9 cohorts](figures/phase9/replication.svg)](figures/phase9/replication.pdf)

*Phi's binary advantage repeated on new families. The adjacent panel retains the size and sign of each forecast's alignment in cosine units.* [Phase 9 report][r9]

## Working manuscripts

Two research drafts draw on the sealed nine-phase experimental release.

| Draft | Research question | Manuscript files |
| --- | --- | --- |
| Conference | How reliably can association probabilities reveal conversational order across independent rewrites and withheld cues? | [Source and figures](papers/conference/) · [Read the conference PDF](papers/conference/main.pdf) |
| Journal | Which collective changes repeat, and how much does the correct conversation improve prediction over matched substitutes? | [Source and figures](papers/journal/) · [Read the journal PDF](papers/journal/main.pdf) |

The conference algorithms cover complete-response scoring, same-cue matching and held-cue prediction. The journal algorithms cover collective modes, sparse forecasts, exact quartet inference, cross-fitted residuals and four-word covariance.

Each directory contains a standalone LaTeX source, bibliography and local figures. Run `latexmk -pdf main.tex` inside either directory to rebuild its PDF.

## Start Here

1. Read the [Phase 9 experimental report][r9] for the independent test, then the [Phase 9 network atlas][a9] for measured examples and paired network maps.
2. Follow one claim from the [registered protocol][p9] and [opening receipt][open9] to the [prediction estimates][pred9], [independent decisions][dec9], [four-word test][tmpl9] and [sensitivity table][sens9]. The [data dictionary][d9] explains the units and eligibility.
3. Read the [Phase 8 report][r8] and [atlas][a8] for the historical substitution finding and the two levels of network. The [Phase 7 report][r7] explains the disjoint-word test and semantic compression. The [Phase 6 report][r6] introduces the trained cross-concept observer.
4. For the measurement itself, read the [Phase 4 measurement theory][theory4] and [Phase 5 cross-wording report][r5]. The [original proposal][proposal], [initial implementation plan](plan/Persona_Associations_Codex_Implementation_Plan.md) and [research log](RESEARCH_LOG.md) trace the questions that led there.

**Contents**

[Executive summary](#executive-summary) / [Working manuscripts](#working-manuscripts) / [Start Here](#start-here) / [Research progression](#research-progression) / [Mathematical framework](#mathematical-framework) / [Network science](#network-science) / [Results assessment](#what-worked-and-what-did-not) / [Interpreting Phase 9](#interpreting-phase-9) / [Repository guide](#repository-guide) / [Reproduction](#reproduction) / [Limitations and future research](#limitations-and-future-research)

## Research progression

A *family* contains related conversations with the same topic pair. AB and BA place the same material in different orders. An independently written version of a family tests whether the response survives changes in wording. Each row gives the question the next experiment inherited.

| Phase | Scientific question | Experimental approach | Principal result | Limitation and next step | Documentation | Numerical evidence | Figures and atlas |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Can identical factual answers conceal different associations or later choices? | Two anchors, two writing passes, natural histories, word lists and a smaller checkpoint. | The full-word alignment statistic on 55 held 7B topic pairs was 0.654 (95% interval 0.591 to 0.721). | Word lists explained much of the signal. The graph added no choice-forecast gain, and 1.5B had zero complete two-anchor pairs. Phase 2 isolated relational content. | [Plan][p1], [report][r1] | [Claims][n1], [choice forecasts](results/ada_associations_v1/forecasts.csv) | [Association maps][a1], [schedule atlas](figures/06d_schedule_atlas.pdf) |
| 2 | Do the relations among named entities matter beyond changing their order? | Swap partners while holding names fixed. Compare an equally displaced order-only edit. | Excess repeatable change on the 32-concept panel was +0.000245 on Qwen and -0.000223 on Phi (squared log-probability units). Both intervals fit inside the registered +/-0.01 band. | Direct partner questions worked, but behavioral transfer remained unestablished. Equal-history weighting looked promising on eight ordinary topic pairs. Phase 3 broadened vocabulary and matched history lengths. | [Protocol][p2], [report][r2] | [Estimates][n2], [independent checks](results/ada_associations_v2/independent_checks.json) | [Figures][f2], [atlas][a2] |
| 3 | How much of the response distribution is measured? Do implicit priorities transfer? | Elicit a vocabulary from free responses, compare decision probes and time courses, audit word probabilities. | Expanding 32 to 1,614 words raised mean named mass on 18 cues from 5.5% to 83.3% on Qwen and 2.8% to 79.9% on Phi. | None of six primary model-by-priority tests passed. The equal-history advantage did not replicate with matched lengths. A row above unit mass prompted coherent prefix scoring and a precision study. | [Protocol][p3], [report][r3] | [Coverage](results/ada_associations_v3/dictionary_mass_summary.json), [decisions][n3], [row audit](results/ada_associations_v3/score_implementation_audit.json) | [Figures][f3], [atlas][a3] |
| 4 | Does reordering the same exchanges leave a measurable trace after a common ending? | Hold literal bookends fixed, insert neutral turns, validate FP32 probabilities and selectively block attention to earlier context. | Order matching was positive in 22/32 Qwen and 20/28 Phi families. Blocking access at both the suffix and probe removed the measured order difference on the tested subset. | None of six registered tests passed Holm correction. Phase 5 enlarged the cohort and tested independent rewrites directly. | [Protocol][p4], [report][r4] | [Estimates][n4], [joint decisions](results/ada_associations_v4/independent_hypotheses.json), [attention controls][access4] | [Figures][f4], [atlas][a4] |
| 5 | Does order recovery survive a rewrite and eight neutral exchanges? | Match independent rewrites on a fixed six-cue panel and compare four orderings against schedule-matched families. | Order recovered in 131/160 Qwen and 134/149 Phi families. All four registered tests passed Holm correction. | Both rewrites were probed with the same cues. Phase 6 withheld the target cues. | [Protocol][p5], [report][r5] | [Primary results][n5], [independent scoring](results/ada_associations_v5/independent_audit.json) | [Figures][f5], [atlas][a5] |
| 6 | Can changes at some cues forecast those at other cues? | Fit directed graph observers and compare held-cue predictions with randomized and conventional forecasts. | Graph order recovery reached 101/158 on Qwen and 103/148 on Phi. | Topology superiority missed the registered test. Response words could overlap. Phase 7 separated both endpoints and audited the scale of a randomized control. | [Protocol][p6], [report][r6] | [Primary results][n6], [later control audit][audit6] | [Figures][f6], [atlas][a6] |
| 7 | Does order transfer when source and target share no words? | Predict a second rewrite across disjoint 32-word sets. Compress directed pairs into semantic roles. | Population forecasts recovered order above chance (158/260 Qwen, 159/240 Phi). Strength-matched random and word-space ridge maps did better. | Semantic roles retained some information but lost fine variation. Phase 8 examined coordinated change between individual associations. | [Protocol][p7], [report][r7] | [Primary results][n7], [matched-budget compression][compress7] | [Figures][f7], [atlas][a7] |
| 8 | Which associations change together, and does the correct family matter? | Train a sparse map on co-change, compare rewired and global maps, test four-way matching and swap sources within quartets. | The graph beat rewiring on prediction cosine, but a global forecast beat the graph. The secondary sparse substitution analysis suggested an eight-point Phi advantage on two cohorts. | All four registered decisions failed. Anonymous matching was near chance. Phase 9 froze the substitution test and a four-word pattern before independent acquisition. | [Protocol][p8], [report][r8] | [Primary results][n8], [historical][hist7] and [then-fresh][hist8] substitutions | [Figures][f8], [atlas][a8] |
| 9 | Which findings replicate, and where does family information reside? | Freeze predictors, collect matched new families, test the checkpoint difference, four-word template and residual forecasts. | The Phi source advantage and adjusted four-word aggregate replicated. The paired checkpoint difference passed its registered test. | The residual comparison failed. Broad marginal and topic adjustments attenuated source recovery. Independent checkpoints, vocabularies and conversation populations remain open. | [Protocol][p9], [report][r9] | [Independent decisions][dec9], [intervals][pred9], [controls][sens9] | [Figures][f9], [atlas][a9] |

## Mathematical framework

**Measure a response.** For a fixed history $h$, cue word $i$ and named reply $j$, an ordinary network edge has weight

$$
P_h(i,j)=\Pr(\text{complete response }j\mid\text{cue }i,\text{ history }h).
$$

An edge points from cue to response. The reverse cue is a separate measurement. In the later studies, the instrument sums the probabilities of distinct allowed native token sequences for the word, including case and leading-space variants and the model's end token. Each sequence probability is the product of next-token probabilities on its own prefixes. Reading one conditional distribution per shared prefix keeps the events mutually consistent. An early BF16 square had a row above probability one. The [numerical audit](results/ada_associations_v3/score_implementation_audit.json) documents the repaired Qwen row. A separate NeMo check on the cue *key* reduced the named mass from 100.27% to 98.85% when each prefix used a single conditional distribution. [Dictionary recheck](results/ada_associations_v4/dictionary_method_audit.csv)

**Account for unobserved words.** A row generally sums to less than one. For two histories let $p_j,q_j$ be their named probabilities, $r=1-\sum_j p_j$, $s=1-\sum_j q_j$, and $A=\sum_j\lvert p_j-q_j\rvert$. The full response laws obey

$$
\frac{A+\lvert r-s\rvert}{2}\ \leq\ \operatorname{TV}(P,Q)\ \leq\ \frac{A+r+s}{2}.
$$

The lower bound allows as much overlap as possible between unmeasured replies. The upper bound allows their mass to fall on different replies. Phase 9 also retains the complement in 32 bins. Replacing the single tail difference by the sum of absolute bin differences can tighten the lower bound. Renormalizing the named words instead measures the conditional distribution *given* a named reply. [Measurement theory and sharp bounds][theory4] / [Observed bounds](results/ada_associations_v4/cue_distribution_bounds.csv.gz)

**Measure change and repeatability.** For family $f$ and one wording, reorder the same exchanges and form the signed, elementwise difference

$$
D_f=\sqrt{P_{f,AB}}-\sqrt{P_{f,BA}}.
$$

A positive entry means that AB makes that reply more probable than BA. The square root gives a probability-scale geometry related to Hellinger distance. Vectorize these matrices for independent wordings 1 and 2. With centered family vectors as rows of $A_1,A_2$, their symmetric cross-wording covariance is

$$
C=\frac{A_1^\top A_2+A_2^\top A_1}{2(n-1)}.
$$

An entry of $C$ measures whether two directed associations change together across rewrites. Its eigenvectors give collective directions of change. Ordinary principal components summarize variance within wordings. A high-variance direction can have little cross-wording repeatability. The tests use held families and, where specified, center within matched groups and adjust for training-estimated covariates. [Network theory][theory9] / [Frozen mode fits](results/ada_associations_v9/mode_training.json)

[![Measured Qwen example linking an observed change for tree and seed to a forecast for chef and kitchen](figures/phase8/C_two_levels_fresh.svg)](figures/phase8/C_two_levels_fresh.pdf)

*In the sports-equipment and morgue family V008, wording 1 supplied `tree -> seed`. The fitted map combined incoming links to forecast `chef -> kitchen` in wording 2. Its forecast had the wrong sign in this family. Each dot in the lower panels is a measured family.* [Phase 8 atlas][a8]

**Substitute the source conversation.** In a group of $m$ families, let $x_i$ be the normalized forecast from family $i$'s source words and $y_j$ the normalized observed change on family $j$'s target words. A zero vector maps to zero. The inner product is their signed cosine. The mean correct-source score minus the mean substituted-source score is

$$
\Delta_{\cos}=
\frac{1}{m}\sum_i \langle x_i,y_i\rangle
-\frac{1}{m(m-1)}\sum_{i\ne j}\langle x_i,y_j\rangle.
$$

Equivalently, with bars denoting group means,

$$
\Delta_{\cos}=
\frac{1}{m-1}\sum_i\langle x_i-\bar{x}, y_i-\bar{y}\rangle.
$$

This is the trace of the within-group sample cross-covariance. On the normalized scale a component identical across the group cancels. The contrast asks whether the forecast follows *which family changed*, beyond a tendency shared by every family. For a quartet there are four correct and twelve substituted pairings. **Binary order recovery** scores each cosine above $10^{-9}$ as one, below $-10^{-9}$ as zero, and inside the tolerance as one half. Applying the same matched comparison to these credits gives the percentage-point advantage. The covariance identity applies to continuous cosine. Phi's Phase 9 continuous advantage was +0.0339 (95% interval +0.0173 to +0.0504). [Derivation and normalization conditions][theory9] / [Scoring code](src/phase9/observation.py) / [Estimates][pred9]

Probability bounds, covariance, eigendecomposition, ridge regression and permutation tests are established methods. The project combines them in a matched, disjoint-word experiment. Its sparse predictor routes changes along selected association-to-association links. A global predictor uses broad features such as cue and response strengths. Low-rank prediction uses a few shared directions. The residual test adds sparse links to a global-plus-low-rank baseline by fitting its out-of-fold historical errors. The target family's outcomes never enter its forecast. [Phase 8 theory][theory8] / [Frozen predictors](src/phase9/predictors.py) / [Registered comparison][p9]

## Network science

**Words are the nodes in the first network.** A neutral 64-word square describes which replies a checkpoint tends to give to each cue. Semantic communities group words with related response profiles. A large neutral probability and a large change under reordering are different quantities. [Phase 7 semantic roles](results/ada_associations_v7/semantics.json) / [Phase 9 atlas][a9]

[![Neutral Phi network with word nodes and directed native response probabilities](figures/phase9/map_phi_ordinary.svg)](figures/phase9/map_phi_ordinary.pdf)

*The display selects the 220 largest neutral entries, including self-associations. Arrowheads mark the strongest non-self entries. The underlying square retains both directions.* [Ordinary Gephi graph](results/ada_associations_v9/networks/phi_ordinary.gexf.gz)

**Directed associations are the nodes in the second network.** Consider `banana -> fruit` and `piano -> music`. One can ask whether reordering raises both probabilities in the same families, including when the dialogue is rewritten. Requiring four distinct words eliminates a shared cue, a shared response and a reversed pair. A signed connection describes statistical coordination. Common topic, output concentration or other shared influences can produce it. Causal propagation along the drawn connection would require a separate intervention. [Network theory][theory9] / [Adjusted template test][tmpl9]

[![Phi higher-order network in which each line joins two directed associations with four different words](figures/phase9/map_phi_four_words.svg)](figures/phase9/map_phi_four_words.pdf)

*The 900 displayed connections were selected on discovery data. Their colors and widths encode held-out co-change. The registered statistic uses all 18,150 eligible pairs among 256 selected associations, after within-group centering and adjustment for marginal strengths, self-association and text and output covariates. A visible line is an illustration of the measurement.* [Four-word Gephi graph](results/ada_associations_v9/networks/phi_four_words.gexf.gz) / [Individual tests][links9]

**Semantic communities and co-change communities answer different questions.** One groups words by their neutral associations. The other groups directed associations by how they move across families. In Phase 9, agreement between cross-wording co-change communities and ordered pairs of neutral word roles was low (adjusted Rand index 0.026 on Qwen and 0.015 on Phi). Pooling into semantic roles can average away opposite-signed changes. In Phase 7, 64 role-pair coordinates retained same-word order recovery of 73.8% and 73.3%. A matched-budget selection of word coordinates reached 88.5% and 83.8%, respectively. [Held network statistics][net9] / [Compression comparison][compress7]

[![Heatmaps crossing contextual modules with the neutral semantic roles of source and destination](figures/phase8/D_module_crossings.svg)](figures/phase8/D_module_crossings.pdf)

*The Phase 8 heatmaps distribute each contextual module across neutral role pairs. A module occupying several columns crosses the semantic partition.* [Community analysis][a8]

**Collective modes repeat more readily than individual links.** Of 24 frozen cross-wording directions per checkpoint, 15 on Qwen and 18 on Phi passed the exploratory multiplicity correction in the fresh Phase 9 cohort. Only one per checkpoint cleared the correction in all three held cohorts. These are directions in a chosen probability representation. They can capture broad response shifts shared by many associations. [Held mode tests][modes9] / [Phase 9 report][r9]

[![Cross-wording repeatability spectrum against a permutation envelope for the discovery data](figures/phase9/repeatability_scree.svg)](figures/phase9/repeatability_scree.pdf)

*The shaded range reassigns intact second wordings within schedules on Phase 6. Directions chosen there were subsequently evaluated on new families.* [Training spectrum](results/ada_associations_v9/mode_training.json) / [Independent evaluation][modes9]

**Predictive sparsity depends on the comparator.** In Phase 8 the sparse map beat strength-matched rewiring in mean cosine by +0.097 on Qwen and +0.129 on Phi. It fell below the global forecast by 0.053 and 0.151. In Phase 9 the additional Phi residual graph gained +0.0015 cosine over the global-plus-low-rank baseline (95% interval -0.0009 to +0.0039). Its registered test required an advantage over that baseline, ridge and rewiring together (Holm *p* = 0.592). The aggregate four-word result and the performance of a sparse forecasting rule are separate empirical questions. [Phase 8 comparisons][n8] / [Phase 9 residual contrasts][pred9] / [Independent decisions][dec9]

[![Held-out improvements from adding sparse residual connections against competing predictive models](figures/phase9/residual_benchmarks.svg)](figures/phase9/residual_benchmarks.pdf)

*Values above zero favor the residual graph. The pale band marks the exploratory +/-0.01 cosine range.* [Phase 9 report][r9]

## What worked and what did not

"Independently confirmed" denotes a frozen test on newly assigned families. "Supported" is conditional on the stated instrument and cohort. An inconclusive interval can accommodate effects on either side of zero. In the paired entries below, Qwen precedes Phi unless the checkpoint is named.

| Research question | Assessment | Evidence and boundary |
| --- | --- | --- |
| 1. Can identical answers accompany different association distributions? | Supported | All 55 held Qwen 7B topic pairs had the exact natural answers at both anchors. Full-word changes aligned across writing passes. Later phases measured the probabilities of complete native replies directly. [Phase 1 claims][n1], [Phase 4 bounds][theory4] |
| 2. Can earlier conversational order be recovered? | Supported | After eight neutral exchanges the six-cue Phase 5 assay recovered the earlier order in 81.9% and 89.9% of eligible families. [Phase 5 primary results][n5] |
| 3. Does recovery generalize across independently authored rewrites? | Supported | In Phase 5 the four-order geometry aligned better within families than across schedule-matched families on both checkpoints. This controls for learning only a shared ordering schedule. [Geometry and tests][n5] |
| 4. Does recovery generalize across disjoint concepts? | Supported | In Phase 7 the frozen semantic-population forecast recovered order on 60.8% and 66.25% of families with no shared cue or response word between panels. [Primary results][n7], [independent scoring](results/ada_associations_v7/independent.json) |
| 5. Are semantic populations effective representations of change? | Supported for compression, unsupported for superiority | The 64 role-pair coordinates retained substantial same-word recovery. Selected word coordinates beat them at the same storage and probe budget. [Matched-budget comparison][compress7] |
| 6. Do genuine graphs consistently outperform randomized alternatives? | Revised by stronger controls | A zero fitted scale made all 158 Qwen secondary one-hop null predictions tie in Phase 6. With a common positive scale both versions recovered about 65%. Phase 8 found a rewiring advantage under its different design. [Phase 6 audit][audit6], [Phase 8 comparisons][n8] |
| 7. Are collective modes reproducible? | Exploratory evidence | Many prespecified directions repeated in Phase 9. Only one per checkpoint cleared the exploratory multiplicity gates on all three held cohorts. [Held mode tests][modes9], [cross-cohort account][r9] |
| 8. Does Phi carry conversation-specific association information? | Independently confirmed | The frozen predictor gained +7.89 pp with the correct family on 266 eligible quartets, exact one-sided *p* = 2.73e-6. [Estimates][pred9], [decision][dec9] |
| 9. Does Qwen show the same advantage? | Inconclusive | The fresh estimate was +2.34 pp (-0.75 to +5.44), after negative historical estimates. The interval allows a modest positive effect. [Historical replay](results/ada_associations_v9/tables/archival_substitution.csv), [fresh estimates][pred9] |
| 10. Do the tested checkpoints differ? | Supported in the preregistered paired test | The direct difference was +5.83 pp on the shared eligible quartets (Holm *p* = 0.0274). Training history, weights and readout all vary across checkpoints. [Paired estimates][pred9], [independent test][dec9] |
| 11. Do associations sharing no words show reproducible coordination? | Independently confirmed in aggregate on Phi | The frozen adjusted four-word template scored +1.596 across 48 matched groups (Holm *p* = 0.0115). [Template][tmpl9], [group influence][inf9] |
| 12. Can specific higher-order connections be independently confirmed? | Unsupported for the nominated links | Zero of 96 link-by-adjustment tests survived familywise correction. The aggregate can pool many individually weak contributions. [All nominated tests][links9] |
| 13. Does residual topology improve strong conventional forecasts? | Superiority unsupported | The Phi global-plus-low-rank contrast was +0.0015 cosine. The joint comparison with that baseline, ridge and a rewired residual gave Holm *p* = 0.592. [Paired contrasts][pred9], [decision][dec9] |
| 14. Can anonymous conversations be uniquely identified? | Unsupported | With order hidden, four-way absolute-cosine identification in Phase 9 was 26.82% and 26.60% (chance 25%). A separate observer given one anonymous history per side reached 28.73% and 30.73%. Neither task yielded reliable individual identification. [Identification tasks][id9] |
| 15. Do the experiments establish persistent internal memory? | Unsupported | Blocking access to the earlier text at both suffix processing and probing removed the measured order effect in the tested attention intervention. The experiments support dependence on accessible context. [Attention controls][access4], [report][r4] |
| 16. Do the experiments establish stable psychological personas? | Unsupported | The Phase 1 choice forecast assigned zero weight to its relation score. Phase 3's six primary priority tests also failed their criteria. [Choice and relation results][n1], [priority tests][n3] |
| 17. Do the results generalize to arbitrary vocabularies and architectures? | Inconclusive | A historical mode forecast on 32 new words had Phi cosine +0.050 (interval +0.034 to +0.068) on only six complete held quartets. The new-vocabulary fit had an interval spanning zero. [Vocabulary extension][ext9] |

## Interpreting Phase 9

What did the sparse predictor use? Each row below changes the scoring of the same eligible Phi quartets. The first row gives the registered primary interval. The others are sensitivity analyses with their own whole-quartet bootstrap. The intervals describe individual adjustments and carry no joint coverage guarantee. [Primary estimates][pred9] / [All adjustments and both checkpoints][sens9] / [Mask coverage and definitions][ctrl9]

| Phi score or adjustment | Advantage (pp) | 95% interval (pp) | Interpretation |
| --- | ---: | ---: | --- |
| Registered sparse predictor | +7.89 | +4.48 to +11.31 | Correct versus matched substitute on off-diagonal word pairs. |
| Remove the generic order direction on both sides | +8.27 | +4.92 to +11.56 | A direction shared across conversations is insufficient to explain family matching. |
| Remove the broader 67-dimensional source marginal basis | -1.00 | -4.26 to +2.13 | Removing broad cue strength, response strength and concentration directions leaves little detectable advantage. |
| Remove eight target collective directions | +6.99 | +3.48 to +10.46 | Removing these selected target modes still permits recovery from the remaining coordinates. |
| Adjust for history and output covariates | +6.20 | +2.88 to +9.43 | A positive difference remains after adjustment for measured text and output summaries. |
| Mask words mentioned literally in the dialogue | +3.29 | +0.13 to +6.42 | 79.8% of target coordinates remain. The interval narrowly excludes zero. |
| Mask topic-related words by semantic similarity | +1.75 | -1.79 to +5.29 | 58.9% of target coordinates remain. Removing this larger set attenuates the estimate. |
| Apply both lexical masks | +1.66 | -1.63 to +4.92 | The remaining advantage is uncertain under the combined restriction. |

Pages 12 and 28 of the [Phase 9 report][r9] describe the generic-direction interval as the only positive one. That reading holds for the comparison with the broader source-basis removal. Other Phi intervals exclude zero after dropping flagged quartets, removing four or eight collective directions, or removing one or four target variance directions. The joint and individual covariate controls, literal mask, unit scales and equal unsigned layer weights also have positive intervals. Intervals include zero after deeper target projections (12 or 20 collective directions, eight or 16 variance directions), semantic or combined masking, and substitution of the other checkpoint's operator. The adjustments remove different coordinates or components. Their effects can overlap. [Complete sensitivity table][sens9]

[![Phi and Qwen source advantages after direction removal, covariate adjustments and lexical masks](figures/phase9/sensitivity.svg)](figures/phase9/sensitivity.pdf)

*The figure shows selected controls. Removing one mean direction preserves the Phi advantage. Projecting out a broader family-varying source basis changes it materially.* [Control definitions and estimates][ctrl9]

**How much does an influential group matter?** The four-word test used the full-network subset. Of 192 assigned Phi families, 188 passed the factual gate across 48 groups. The adjusted template gave +1.596 (95% interval +0.168 to +3.668) in normalized template units. Of 48 group scores, 29 were positive and 19 negative. One group contributed 27.85% of the sum of absolute scores. Omitting one group at a time gave means from +0.813 to +1.740. The sign survived every single deletion, but the magnitude was sensitive to which groups contributed. The deletion range describes influence. [Adjusted test][tmpl9] / [Group diagnostics][inf9]

Together the experiments locate conversation-dependent information in broad patterns of association probabilities. A frozen observer can recover some of it on one checkpoint and a specific set of words. A distinct psychological identity, a particular causal pathway or a stable list of links would each require evidence beyond these tests. [Independent decisions][dec9] / [Checkpoint interpretation](results/ada_associations_v9/interpretation_9.json)

[![Measured order contrasts for four named word associations over increasing numbers of intervening neutral exchanges](figures/phase9/response_curves.svg)](figures/phase9/response_curves.pdf)

*Inserting 0, 4, 8 or 16 neutral exchanges gives an actual response curve for `banana -> fruit`, `piano -> music`, `river -> water` and `memory -> recall`. The point estimates describe finite changes under this intervention. None of the twelve exploratory eight-mode slope forecasts had a strictly positive interval for squared-error improvement over zero change.* [Named curves](results/ada_associations_v9/response_curves.json) / [Intervention results][ext9]

## Repository guide

[Plans and protocols](plan/) define the design. [Stimuli and wording records](data/), [instrument configurations](configs/), [scientific source code](src/), [command-line entry points](scripts/) and [tests](tests/) connect a conversation to a scored result. [Results](results/) contain observations and decisions. [Figures](figures/) contains standalone plates, and [report](report/) contains the PDFs and their LaTeX sources. The [research log](RESEARCH_LOG.md) records design changes, numerical repairs and unsuccessful tests. For statistical precedents and the project's application of those methods, see the [methods review](data/phase9/REVIEW.md).

| Phase | Data and registration | Decisions or checks | Networks and figures | Report source, rebuild and checksums |
| --- | --- | --- | --- | --- |
| 1 | [Dictionary](results/DATA_DICTIONARY.md), [lock](results/ada_associations_v1/protocol.json) | [Claim decisions](results/ada_associations_v1/claims.json) | [Edge list](results/ada_associations_v1/network_edges.csv.gz), [maps][a1] | [LaTeX](report/main.tex), [Build steps](#original-phase-1-workflow), [SHA-256](results/ada_associations_v1/checksums.sha256) |
| 2 | [Dictionary](results/ada_associations_v2/DATA_DICTIONARY.md), [lock](results/ada_associations_v2/freeze.json) | [Independent scoring](results/ada_associations_v2/independent_checks.json) | [Gephi](results/ada_associations_v2/networks/), [plates][f2] | [LaTeX](report/phase2/Phase_2_Experimental_Report.tex), [Build][b2], [SHA-256](results/ada_associations_v2/checksums.sha256) |
| 3 | [Dictionary](results/ada_associations_v3/DATA_DICTIONARY.md), [lock](results/ada_associations_v3/freeze_receipt.json) | [Independent scoring](results/ada_associations_v3/independent_verification.json) | [Gephi](results/ada_associations_v3/networks/), [plates][f3] | [LaTeX](report/phase3/Phase_3_Experimental_Report.tex), [Build][b3], [SHA-256](results/ada_associations_v3/checksums.sha256) |
| 4 | [Dictionary](results/ada_associations_v4/DATA_DICTIONARY.md), [lock](results/ada_associations_v4/freeze.json) | [Independent scoring](results/ada_associations_v4/independent_hypotheses.json) | [Gephi](results/ada_associations_v4/networks/), [plates][f4] | [LaTeX](report/phase4/Phase_4_Experimental_Report.tex), [Build][b4], [SHA-256](results/ada_associations_v4/checksums.sha256) |
| 5 | [Dictionary](results/ada_associations_v5/DATA_DICTIONARY.md), [lock](results/ada_associations_v5/freeze.json) | [Independent scoring](results/ada_associations_v5/independent_audit.json) | [Gephi](results/ada_associations_v5/networks/), [plates][f5] | [LaTeX](report/phase5/Phase_5_Experimental_Report.tex), [Build][b5], [SHA-256](results/ada_associations_v5/checksums.sha256) |
| 6 | [Dictionary](results/ada_associations_v6/DATA_DICTIONARY.md), [lock](results/ada_associations_v6/freeze.json) | [Independent scoring](results/ada_associations_v6/independent_audit.json) | [Gephi](results/ada_associations_v6/networks/), [plates][f6] | [LaTeX](report/phase6/Phase_6_Experimental_Report.tex), [Build][b6], [SHA-256](results/ada_associations_v6/checksums.sha256) |
| 7 | [Dictionary](results/ada_associations_v7/DATA_DICTIONARY.md), [opening](results/ada_associations_v7/opening.json) | [Independent scoring](results/ada_associations_v7/independent.json) | [Gephi](results/ada_associations_v7/networks/), [plates][f7] | [LaTeX](report/phase7/Phase_7_Experimental_Report.tex), [Build][b7], [SHA-256](results/ada_associations_v7/checksums.sha256) |
| 8 | [Dictionary](results/ada_associations_v8/DICTIONARY.md), [opening](results/ada_associations_v8/opening.json) | [Independent scoring](results/ada_associations_v8/independent.json) | [Gephi](results/ada_associations_v8/networks/), [plates][f8] | [LaTeX](report/phase8/Phase_8_Experimental_Report.tex), [Build][b8], [SHA-256](results/ada_associations_v8/checksums.sha256) |
| 9 | [Dictionary](results/ada_associations_v9/DICTIONARY.md), [opening](results/ada_associations_v9/opening.json) | [Independent scoring](results/ada_associations_v9/decisions_9.json) | [Gephi](results/ada_associations_v9/networks/), [plates][f9] | [LaTeX](report/phase9/Phase_9_Experimental_Report.tex), [Build][b9], [SHA-256](results/ada_associations_v9/checksums.sha256) |

For a Phase 9 audit, start with the [assignment](results/ada_associations_v9/design.json), [matched dialogues](data/phase9/matched.json) and [compact native observations](results/ada_associations_v9/core/). Trace them into the [per-observer table](results/ada_associations_v9/tables/observers_9.csv), [independent decisions][dec9] and [independently checked intervals](results/ada_associations_v9/interval_verification.json). Use the [network index](results/ada_associations_v9/networks/index.json) to locate signed GEXF files and node and edge tables. The [atlas LaTeX source](report/phase9/Phase_9_Network_Atlas.tex) identifies the plates used in the PDF.

## Reproduction

### Inspect the release and verify its checksums

The Phase 9 scientific release is commit `2be71140b64242aab741012735a3fd38617b76a1`. Run these commands at the root of a Git checkout of `main` with its history. The first displays the retained decisions. The verifier checks frozen inputs, the Phase 9 inventory and all eight preceding releases. Both steps work without a GPU or weights. [Release verifier](scripts/phase9_seal.py) / [Reproduction guide][b9]

```bash
python3 -m json.tool results/ada_associations_v9/decisions_9.json
python3 scripts/phase9_seal.py verify
```

**Eligibility, registration and independent scoring.** In Phase 9 each of two independently written versions of a family was shown in both orders. All four unconstrained factual responses had to match the expected digit through its native terminator. A primary quartet needed four eligible families. The full-network aggregate used eligible families in groups with at least two. Eight numerical pilots were separate from the new cohort. The published opening recorded zero candidate observations and matching local and remote registration commits (`274ae96928726ba366d3a393ae1ff7f9731d9136`). The frozen inputs include the observer, endpoints, matching, thresholds and model revisions. [Protocol][p9] / [Addendum](plan/Phase_9_Protocol_Addendum.md) / [Opening receipt][open9] / [Operand hashes](results/ada_associations_v9/freeze.json) / [Eligibility inventory](results/ada_associations_v9/inventory.json)

The primary randomization test permutes intact target families within each quartet. Combining the 24 assignments per quartet gives an exact one-sided tail under conditional exchangeability. The 95% intervals resample whole quartets 8,192 times. The checkpoint comparison uses paired quartets and a two-sided studentized wild bootstrap. Holm correction covers the three registered secondary hypotheses. Independent code reconstructed the scores by direct coefficient multiplication, enumerated the matched comparisons and checked the template and decisions. Words and network links do not count as independent conversation replicates. [Statistical code](src/phase9/stats.py) / [Independent scorer](src/phase9/audit.py) / [Decision record][dec9]

### Reconstruct the environment and obtain weights

The numerical runs used an external **NVIDIA RTX 5000 Ada Generation, 32 GB**, Python 3.10, CUDA 12.8, NVIDIA driver 590.48.01, PyTorch 2.8.0+cu128 and Transformers 4.57.1. Phase 1 used unquantized BF16. The final subject runs used FP32 with TF32 disabled and FP64 downstream statistics. The released GPU entry point checks the original physical device identity and PCI address. Running on different hardware requires adapting that guard in a separate reproduction and checking numerical tolerance. [Package lock](requirements.lock) / [Device receipt](results/ada_associations_v9/preflight.json) / [GPU entry point](scripts/phase9.py)

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock
python -m unittest discover -s tests -v
```

The two principal checkpoints are `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c702b33eeacc393d103063234e8bc28`) and `microsoft/Phi-4-mini-instruct` (`cfbefacb99257ffa30c83adab238a50856ac3083`). The original Phase 9 protocol used the name "Phi-3.5-mini-instruct" alongside the correct revision. The dated correction and publisher file digests identify the Phi-4-mini weights used throughout the historical and fresh substitution comparisons. [Checkpoint correction](plan/Phase_9_Checkpoint_Corrigendum.md) / [Publisher digests](configs/phase9_checkpoint_files.json) / [Verified local snapshots](results/ada_associations_v9/checkpoint_identity.json)

Git excludes model weights, the virtual environment, large intermediate neural tensors and per-turn restart caches. The release retains the compact response arrays, natural completions, fits, stimuli and scores used in the reports. For subject inference or the full refit, prepare the pinned assets in a separate working copy. The first command below downloads the Qwen 1.5B and 7B subjects and the Qwen3-8B and Phi reviewer snapshots to `.local/models`. Phase 9 also uses the Phi snapshot as a subject. The second command verifies the two subjects' file bytes against the registered publisher digests. [Downloader](scripts/prepare.py) / [Model configuration](configs/phase4.json)

```bash
python scripts/prepare.py models
python3 scripts/phase9_checkpoint_identity.py
```

For the independent lexical refit, acquire `sentence-transformers/all-MiniLM-L6-v2` at revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` in the standard Hugging Face cache. Repeating original stimulus authoring also uses `mistralai/Mistral-Nemo-Instruct-2407` at `04d8a90549d23fc6bd7f642064003592df51e9b3` in `.local/models/nemo`. The [pinned download guide][b3] specifies `huggingface_hub.snapshot_download`, directories and native metadata. The [external resource guide][b7] identifies the WordNet archive and Gephi Toolkit 0.10.1 JAR with their hashes. The [rendering environment][b8] specifies Java 21, Inkscape, TeX Live, fonts, Poppler and the local Python import path used for byte-identical figures.

### Rebuild figures, reports or the numerical analysis

To regenerate the Phase 9 plates, Gephi imports, reports and page checks from retained summaries, use the rendering environment above in a separate working copy. No subject generation enters this command. [Rendering pipeline](scripts/phase9_postprocess.py)

```bash
.venv/bin/python scripts/phase9_postprocess.py --render
```

For the full numerical reconstruction, the following command starts from a clean Git archive under the local cache, reads the retained native observations, refits historical models on the pinned GPU, restores the registered operands for scoring and compares the downstream files. It also rebuilds the PDFs. The [archived comparison receipt](results/ada_associations_v9/reconstruction.json) records the outcome of the release rebuild. [Full procedure][b9]

```bash
python3 scripts/phase9_reconstruct.py
```

### Repeat subject inference

To measure the conversations again, use a separate, full Git checkout on `main` with the registration history, frozen pilot files and a fresh observation cache. The worker resumes existing bundles. In the reproduction copy, the first four assigned IDs are `W0008`, `W0010`, `W0011` and `W0015`. First move those families' archived `.json` and `.npz` bundles from `results/ada_associations_v9/core/{phi,qwen}/` to a comparison directory, retaining the originals. The following commands then remeasure the first four assigned families on both subjects. Use the assignment list and lane ranges in the released scheduler for the entire cohort. That original scheduler also commits and pushes acquisition milestones. The individual worker commands below only perform local measurement. [Assignments](results/ada_associations_v9/design.json) / [Measurement worker](src/phase9/acquire.py) / [Full acquisition schedule](scripts/phase9_lanes.py)

```bash
.venv/bin/python scripts/phase9.py acquire evaluation phi core 0 4
.venv/bin/python scripts/phase9.py acquire evaluation qwen core 0 4
```

Repeating identical histories checks measurement reproducibility. An independent scientific confirmation requires fresh families and a new pre-observation registration. The released [offline reconstruction][b9] and [historical registration reconstruction](results/ada_associations_v9/registration_reconstruction.json) document these distinct stages.

### Original Phase 1 workflow

<details>
<summary>Environment checks, acquisition, automated review and offline report commands</summary>

The original [implementation plan](plan/Persona_Associations_Codex_Implementation_Plan.md), [registered protocol](results/ada_associations_v1/protocol.json) and [study runner](scripts/study.py) define the ordering and gates. Run acquisition in a separate copy with the pinned environment. Pilot and development data determine coefficients and spelling calibration. The released stimuli, automated adjudications and frozen lock supply the original inputs. The [behavioral forecasts](figures/05_behavioral_transfer.pdf) and [schedule trajectories](figures/06c_forecast_traces.pdf) show the original decision and time-course tests.

```bash
python scripts/study.py preflight
python scripts/study.py validate-inputs --model 7B
python scripts/study.py test --model 1.5B
python scripts/study.py test --model 7B
python scripts/study.py theory
```

To replay the recorded Phase 1 measurements with the released materials, use the following stages.

```bash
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
```

To regenerate the automated material review itself, run these stages after pilot and development acquisition, before held-out evaluation. Two local reviewers and a separate adjudication pass wrote the retained judgments. [Automated ratings](results/ada_associations_v1/review_decisions.csv) / [Parser audit](results/ada_associations_v1/parser_audit.csv)

```bash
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
```

The compact public tables suffice to regenerate the Phase 1 figures and report offline with the plotting tools and TeX installation.

```bash
python scripts/study.py plot
python scripts/study.py report
python scripts/study.py verify-release
```

</details>

## Limitations and future research

- **Population and measurement.** The confirmatory comparison covers two specific checkpoints, a restricted set of cue and response words, model-authored conversations and families that passed exact factual-answer conditioning. Missing probability mass limits claims about other replies. Producing exact native probabilities requires access to token conditionals and precise arithmetic. A sampled response or a closed word menu measures something different. [Data dictionary][d9] / [Measurement theory][theory4]
- **Automated review.** Outcome-blind LLM reviewers assessed the material. Both qualified on the fidelity controls. Qwen's relation-screen specificity was 0.50 and missed its calibration threshold. The review scores are descriptive. Eligibility was determined by the factual criterion. [Qwen calibration](results/ada_associations_v9/quality/qwen.json) / [Phi calibration](results/ada_associations_v9/quality/phi.json)
- **Mechanism and scope.** The paired checkpoint difference cannot isolate architecture from training or readout. The influential-group analysis limits precision about the four-word effect's magnitude, and the individual links await independent confirmation. Neither co-change nor prediction establishes causal propagation, a lasting internal memory or a human psychological trait. [Group influence][inf9] / [Nominated links][links9] / [Attention intervention][access4]
- **Future tests.** Independent checkpoints from controlled training series could separate architecture and training effects. Larger external vocabularies, independently sourced conversations, alternative probe grammars and additional matched groups could test semantic dependence and the stability of named links. Targeted interventions could test causal explanations for particular collective changes. [Phase 9 discussion][r9]

Phase 9 concludes the current experimental investigation. The frozen measurements, independent decisions, reports and atlases form the basis for subsequent scientific manuscript preparation.

[proposal]: plan/Concept_Association_Networks.pdf
[p1]: plan/Persona_Associations_Research_Plan.md
[r1]: report/Persona_Associations_Experimental_Report.pdf
[a1]: figures/03_association_networks.pdf
[theory4]: plan/Phase_4_Measurement_Theory.md
[theory8]: plan/Phase_8_Network_Theory.md
[theory9]: plan/Phase_9_Network_Theory.md
[access4]: results/ada_associations_v4/access_estimates.csv
[audit6]: results/ada_associations_v7/phase6_audit.json
[compress7]: results/ada_associations_v7/bitmatched_fresh.json
[hist7]: results/ada_associations_v8/tables/substitution_historical.csv
[hist8]: results/ada_associations_v8/tables/substitution_fresh.csv
[n1]: results/ada_associations_v1/claims.json
[n2]: results/ada_associations_v2/findings.json
[n3]: results/ada_associations_v3/findings.json
[n4]: results/ada_associations_v4/findings.json
[n5]: results/ada_associations_v5/primary.json
[n6]: results/ada_associations_v6/primary.json
[n7]: results/ada_associations_v7/primary.json
[n8]: results/ada_associations_v8/primary.json
[p2]: plan/Phase_2_Protocol.md
[r2]: report/phase2/Phase_2_Experimental_Report.pdf
[a2]: report/phase2/Phase_2_Network_Atlas.pdf
[f2]: figures/phase2/
[b2]: report/phase2/BUILD.md
[p3]: plan/Phase_3_Protocol.md
[r3]: report/phase3/Phase_3_Experimental_Report.pdf
[a3]: report/phase3/Phase_3_Network_Atlas.pdf
[f3]: figures/phase3/
[b3]: report/phase3/BUILD.md
[p4]: plan/Phase_4_Protocol.md
[r4]: report/phase4/Phase_4_Experimental_Report.pdf
[a4]: report/phase4/Phase_4_Network_Atlas.pdf
[f4]: figures/phase4/
[b4]: report/phase4/BUILD.md
[p5]: plan/Phase_5_Protocol.md
[r5]: report/phase5/Phase_5_Experimental_Report.pdf
[a5]: report/phase5/Phase_5_Network_Atlas.pdf
[f5]: figures/phase5/
[b5]: report/phase5/BUILD.md
[p6]: plan/Phase_6_Protocol.md
[r6]: report/phase6/Phase_6_Experimental_Report.pdf
[a6]: report/phase6/Phase_6_Network_Atlas.pdf
[f6]: figures/phase6/
[b6]: report/phase6/BUILD.md
[p7]: plan/Phase_7_Protocol.md
[r7]: report/phase7/Phase_7_Experimental_Report.pdf
[a7]: report/phase7/Phase_7_Network_Atlas.pdf
[f7]: figures/phase7/
[b7]: report/phase7/BUILD.md
[p8]: plan/Phase_8_Protocol.md
[r8]: report/phase8/Phase_8_Experimental_Report.pdf
[a8]: report/phase8/Phase_8_Network_Atlas.pdf
[f8]: figures/phase8/
[b8]: results/ada_associations_v8/REPRODUCE.md
[p9]: plan/Phase_9_Protocol.md
[r9]: report/phase9/Phase_9_Experimental_Report.pdf
[a9]: report/phase9/Phase_9_Network_Atlas.pdf
[f9]: figures/phase9/
[b9]: results/ada_associations_v9/REPRODUCE.md
[d9]: results/ada_associations_v9/DICTIONARY.md
[dec9]: results/ada_associations_v9/decisions_9.json
[pred9]: results/ada_associations_v9/predictions_9.json
[open9]: results/ada_associations_v9/opening.json
[tmpl9]: results/ada_associations_v9/templates_9.json
[links9]: results/ada_associations_v9/tables/template_links_9.csv
[sens9]: results/ada_associations_v9/tables/substitution_controls_9.csv
[ctrl9]: results/ada_associations_v9/controls_9.json
[inf9]: results/ada_associations_v9/group_influence.json
[modes9]: results/ada_associations_v9/mode_evaluation_9.json
[id9]: results/ada_associations_v9/identification_9.json
[ext9]: results/ada_associations_v9/extensions.json
[net9]: results/ada_associations_v9/networks_9.json
