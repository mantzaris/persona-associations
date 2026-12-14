# Persona Associations

This experimental study asks whether two conversations that end in exactly the same answer leave reproducible differences in a language model's concept relationships, and whether those differences predict a later decision. Phase 1 used Qwen2.5-7B-Instruct as its primary model and Qwen2.5-1.5B-Instruct for the locked replication. Phase 2 introduced controlled rosters and visible-history forecasts. Phase 3 tests organically elicited vocabularies, implicit decision priorities and longer histories on three architectures. The original proposal and the two amended research plans are in [plan/](plan/). The [research log](RESEARCH_LOG.md) records calibration, instrument changes and failures.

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

Use Python 3.10, a CUDA 12.8-compatible NVIDIA driver and the external RTX 5000 Ada Generation with 32 GB. The worker masks the single matching device by its full physical UUID before importing PyTorch. The subject models and both automated reviewers use their unquantized BF16 weights. All model calls, neural embedding reads, numerical theory checks, fitting and resampling run on the external card. Tokenization, plotting, storage and LaTeX compilation use the host.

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
