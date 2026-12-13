# Persona Associations | Codex implementation plan

**Local experimental study, theory checks and an illustrated technical report**

Prepared December 13, 2026. This file gives the execution instructions for a future Codex session. No experimental results are asserted here.

[Hardware](#2-machine-software-and-execution-boundaries) | [Git and storage](#3-repository-and-recovery-rules) | [Measurements](#4-build-the-measurement-system-before-running-the-study) | [Theory](#5-validation-and-theory-experiments) | [Results](#8-small-reproducible-results-package) | [Report](#9-final-report-and-figure-specification)

**Execution amendment, December 13, 2026.** All review, adjudication and response auditing in this program use local LLM agents on the isolated Ada. The original collaborator PDF is preserved and authorized for this repository. The scientific-plan checksum below identifies the pre-amendment source.

## 1. Assignment for Codex

Work in `/home/meow/Documents/repos/persona-associations`. Keep the one existing checkout on `main` and publish project milestones only to [mantzaris/persona-associations](https://github.com/mantzaris/persona-associations). Read the following local inputs first. If this plan arrived as an attachment or download, copy it into `plan/` after verifying the working directory. Preserve any existing version until you have compared the contents.

1. `plan/Persona_Associations_Research_Plan.md` defines the scientific questions, experimental populations, equations, controls and interpretation. The copy checked for this handoff had SHA-256 `b1b7ae5faf03185e11639c6907213d02a5b054d4c5887bc7b3dee8a0be481a8f`. If the file has changed, read the current version and identify material differences.
2. `plan/Mech_Interp_of_Persona_Vectors.pdf` is the collaborator's original proposal. Consult its sections 3, 4, 6 and 7 for intervention semantics and reliability checks. Preserve it unchanged.

**At execution time**, implement the pipeline, test it, conduct the feasible experiments, examine competing explanations, generate the figures, and build a reproducible internal LaTeX report. Continue through the report even when the principal result is null. Do not draft a conference manuscript, choose a venue, prepare submission files or publish a paper. A future manuscript phase will be authorized separately.

**The central test** asks whether a change in the relationships among unrelated concepts survives an identical, naturally generated answer and predicts a later decision on different material. Keep ordinary conversational topics separate from deliberate examples of a relation. Treat a persona as a possible interpretation of a generalizing behavioral profile. Topic retrieval alone is insufficient.

| Priority | Deliverable | Completion evidence |
|---|---|---|
| Required | Device and measurement validation | Correct Ada selected, alignment tests, positive and negative controls, measured resource budget |
| Required | Ordinary histories, theory checks and held-out tests H1, H2, H1g | Frozen design, all denominators, per-pair results, uncertainty and control comparisons |
| Required when measurements are viable | Controlled relations, H3 dynamics and a smaller-model replication | Held-out trajectories, competing forecasts, second panel and matched model comparison |
| Conditional | H4 intervention and external model comparison | Evidence that prerequisites passed, or a precise reason for omission |
| Required at study close | Illustrated technical report and a small reproducible repository | Source, bibliography, final PDF, all final figures, underlying plot data, key results and verified remote commit |

This assignment updates the hardware wording in Section 9 of the scientific plan. **All experimental AI work runs locally on the external RTX 5000 Ada. Plotting and LaTeX run on the host.** There is no CPU-versus-GPU experiment.

## 2. Machine, software and execution boundaries

### 2.1 Establish the correct device every time

The planning session saw the external NVIDIA RTX 5000 Ada Generation at PCI address `0000:2f:00.0` and a separate Quadro T2000 at `0000:01:00.0`. Rediscover the device at launch because these addresses can change. The NVIDIA driver reported both devices through the Linux device inventory, but `nvidia-smi` could not query the driver in that session. CUDA execution has not yet been verified. The host also had `latexmk`, `pdflatex`, `lualatex` and Poppler utilities.

1. Before importing a CUDA framework, enumerate local devices with `nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.free,driver_version --format=csv`. Cross-check `lspci -nnk` and the NVIDIA driver inventory. Select the exact RTX 5000 Ada Generation with approximately 32 GB of physical memory. Reject the T2000, any cloud endpoint and an ambiguous match. Never assume GPU 0 or 1.
2. Set `CUDA_VISIBLE_DEVICES` to the **full GPU UUID** in the worker environment before starting it. The verified, isolated device should then be logical `cuda:0`. Check physical identity, visible count, capacity, free memory and native BF16 availability in the worker. Keep the raw UUID in local diagnostics. Store the model name, memory, driver, CUDA runtime and a redacted device identifier in the public run manifest.
3. If NVML or `nvidia-smi` is unavailable, check whether the native CUDA runtime can independently report the same unique device, UUID and memory from the local host. Apply the same isolation in a fresh worker. If identity or access remains unverified, mark the model stage blocked. Continue safe host work such as fixture preparation, data checks and report tooling. Do not alter drivers, unload modules, reset hardware, change permissions or stop other GPU users automatically.
4. Before loading a model, run a small synchronized CUDA operation with a known answer. Verify output device, finite values, precision and a repeat. Then run one local model forward pass and a short decode. Assert that model parameters, active buffers, attention cache, inputs, selected activations, logits and sampling tensors live on the selected GPU. Reject CPU or disk layers, automatic offloading and other GPU placements.
5. Repeat identity and allocation checks after a restart, Thunderbolt reconnect or worker failure. If access disappears during a block, discard only the incomplete temporary result and resume from the last verified block.

| On the selected RTX 5000 Ada | On the local host |
|---|---|
| All study LLM calls, generation, experimental agents, AI-based judges or stimulus generators if used, neural embeddings, hidden-state capture, token scoring, cache interventions | Prompt formatting, tokenization, data validation, job control, checksums, storage, Git, deterministic text parsing |
| Graph and distance calculations, spectral operations, fitted models, controlled numerical experiments, permutations, bootstrap and power calculations using CUDA tensors | Figure layout and rendering, labels and annotations, LaTeX table formatting, compilation, bibliography, PDF inspection and report assembly |

Use one GPU worker with one loaded model at a time. A deterministic scheduler is sufficient. Do not introduce an autonomous judge or a paid model API to score clear choices. If an experimental agent is used, its model calls follow the same local GPU rules. Record the identity and role of each automated reviewer.

### 2.2 Reproducible model setup

Prefer Python, CUDA-enabled PyTorch, Hugging Face Transformers, Safetensors and the model's own tokenizer and chat template. Direct model access is important for aligned residual streams and cache interventions. Reuse a compatible existing environment or create a project-local ignored environment. Record exact tested package versions and a reproducible environment lock. Avoid system-wide package changes.

| Use | Frozen checkpoint | Residual width | Transformer blocks | Attention / KV heads |
|---|---|---:|---:|---:|
| Instrumentation and independent small-model replication | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 1,536 | 28 | 12 / 2 |
| Primary development and confirmation | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | 3,584 | 28 | 28 / 4 |

- Resolve exact model and tokenizer commit revisions before the first run. Verify dimensions from the downloaded configuration. Cache only the necessary weight shards, indexes, configuration, tokenizer and generation files once. Use existing cached snapshots when they match. Do not publish weights or download duplicate precision variants. Record how another researcher can retrieve the same revisions.
- Use evaluation and inference modes, BF16 weights when supported, explicit device placement and no gradients. Compute log probabilities and distances in FP32 or higher. Use FP64 on the GPU for small ill-conditioned solves, close contrasts and numerical audits as needed. Keep the unquantized 7B run primary. Any precision change requires a new configuration and calibration.
- Start with one history, one probe and a short context. Use a 2,048-token planning envelope for ordinary inputs including generation allowance, then measure the longest dynamics schedule separately. Extend the envelope if needed. Never truncate earlier turns to make a run fit. Increase the probe microbatch only while the reference checks continue to pass. Keep at least 15% memory headroom as an initial operating target.
- The 7B checkpoint's 7.61 billion parameters imply about 15.2 GB of BF16 weight storage. For $L$ blocks, $H$ KV heads, head width $d$, $N$ tokens and $b$ bytes per element, one dense cache needs approximately $2LHdNb$ bytes per sequence. At 28 blocks, 4 KV heads, width 128 and BF16 this is 56 KiB per token, or 112 MiB per 2,048-token sequence. Additional copies, activations, logits and workspaces matter. Confirm these estimates with actual memory measurements.
- Collect just the required layer-position slices. Compute last-position logits when sufficient. Reduce all-vocabulary anchor distributions to comparisons on the device, then release them. Never transfer every layer or a full vocabulary-by-sequence tensor over Thunderbolt for plotting.
- Measure peak memory allocated and reserved, device free memory, synchronized elapsed time, tokens per second, completed blocks per hour and bytes per block. If out of memory, first reduce concurrency, then cache copies, then process layer subsets in separate passes. Preserve the prompts and model. Log every retry. If a single item still cannot run, retain its status and explain the constraint.

## 3. Repository and recovery rules

### 3.1 Use main only

The checkout inspected for this plan was on an **unborn main** with two local planning files. Recheck current state. Never assume an empty remote from a failed network command.

1. Verify the repository root, `git symbolic-ref --short HEAD`, `git status --short --branch`, staged changes, and the owner and repository of `origin`. Redact credentials. Require local `main` and the exact intended remote. Never create another branch, switch to a feature branch, use a worktree, open a pull request or create a tag.
2. Check remote heads with `git ls-remote --heads origin`. If the query succeeds and the remote is empty, the first ordinary commit on the already selected `main` may initialize remote `main`. If remote `main` exists, fetch that ref and require fast-forward compatibility. Protect all untracked plans and user changes. Stop publication on divergence, an unexpected remote, unsafe collisions or unrelated staged changes. Never force-push, reset, rewrite history or discard a user's work.
3. Stage explicit, reviewed paths only. Include both project-authored Markdown plans when present. Preserve pre-existing third-party documents locally unless their release is authorized. Check the staged name list, sizes, diffs and whitespace. Inspect newly reachable blobs as well as the last diff. Do not let a file live briefly in a commit and then remove it to save space.
4. Push only `git push --no-follow-tags origin HEAD:refs/heads/main` after confirming that the remote is not configured as a mirror. Verify the remote `refs/heads/main` hash against local `HEAD`. A rejected push stays pending. Continue authorized local work when possible, retry a transient failure, and report the exact unsynced commits at handoff. Do not represent a local commit as published.

Aim for four to six meaningful commits across a full study. Combine related changes and push each completed milestone. Suggested boundaries are the guarded pipeline and tests, pilot and calibration, locked protocol before confirmation, core results, dynamics and optional checks, and the finalized illustrated report. Never commit per prompt, per batch or per plot regeneration.

### 3.2 What to track

| Track in Git | Keep local and ignored |
|---|---|
| Plans, documentation, source, small tests, dependency lock, frozen configuration and permitted stimulus manifests | Virtual environments, model caches, downloaded third-party corpora and any restricted inputs |
| Compact run records, decisions, exclusions, effect sizes, uncertainty, node names, key matrices, plot-source tables, checksums and reconstruction instructions | Full token streams, logits, hidden states, KV tensors, raw generations, checkpoints, bulky regression objects, debug logs and scratch data |
| **Every final result figure**, including supplementary and null-result figures, all report LaTeX sources, bibliography, local styles, generated table fragments and the complete compiled report PDF | Plot drafts, page-render previews, temporary tables, build directories, LaTeX auxiliary files and repeated intermediate PDF builds |
| In the later manuscript phase, all manuscript LaTeX, dependencies, figures and **every final compiled manuscript PDF** | No manuscript files are to be created during this experimental assignment |

Set exclusions before acquiring models. Keep new local run data under `.local/` inside the project, with shared external model caches reused in place when available. Ignore directories by provenance. Never blanket-ignore PDFs, images, CSV files or generated TeX tables. Prefer one compact vector PDF per final figure. Compress dense layers if necessary while retaining vector text. Any additional released formats must also be tracked.

Use 5 MiB per new blob and 25 MiB per milestone as **review triggers**. Optimize bulky results, inspect `git count-objects -vH`, and record exceptions for essential final figures and PDFs. These are soft targets. Never omit required results to pass a size check. Check disk before downloading, estimate remaining growth from pilot bytes, and preserve room for the OS and final report. Never delete pre-existing files or caches to meet a budget.

### 3.3 Implementation structure

Keep a single package under `src/persona_associations/` with modules for device checks, stimuli, aligned generation, probe measurements, graphs, predictions, dynamics, interventions, inference and exports. Separate the host renderer and report builder from the GPU worker. Keep tests under `tests/`, settings under `configs/` and permitted inputs under `data/stimuli/`.

Expose a small documented command interface. Implement the following stages and expose their help text.

| Stage | Required product |
|---|---|
| `preflight`, `validate-inputs`, `test` | Device receipt, split integrity and test summary |
| `pilot`, `develop`, `freeze` | Calibration report, resource forecast and immutable protocol digest |
| `confirm`, `replicate`, `dynamics`, `intervene` | Restartable measurements with one status per planned experimental unit |
| `analyze`, `theory` | Independent checks, estimates, comparison tables and inference metadata |
| `plot`, `report`, `verify-release` | Rebuildable figures, compiled report, claim checks and Git audit |

Support one configuration file, an explicit output root, a dry run that lists intended work, resumable stages and a deterministic master seed with separate derived streams per purpose. Document exact working commands in the project README once implemented. The final plotting and report targets must work from tracked data without loading weights, a network connection or CUDA.

## 4. Build the measurement system before running the study

### 4.1 Register materials and protect the split

Give each topic pair, question family, block, writing pass, history, probe family, quartet, item, author, controlled scenario and schedule a stable identifier. Record role-formatted messages, ground truth or scoring rules, model-specific token counts and all hashes before exposure to the model. Store a split map with no shared topic, story, question family, paraphrase family or behavioral item family between calibration and confirmation. Reusing the primary 32-word measurement instrument is intentional. Reserve a second panel for replication.

Each ordinary block contains $A_1,A_2,B_1,B_2$ and one common factual question. Keep the A/B assignment fixed across the two independently written versions. Match turn structure, token positions, style, certainty, length and emotional content. Do not give explicit persona instructions. Use the weather-in-Brazil and cybersecurity-education pair as a diagnostic example. The banana question itself suggests a category and should be compared with noncategorical anchors such as simple arithmetic. Register a neutral no-history condition, equal-length neutral histories, a content-word list, a common neutral final exchange, direct topic associates and an order-only control.

For the controlled arm, hold entities and facts fixed while arranging them by shared category or by shared event. Counterbalance adjacency and order. Exclude those entities from the probes. Build eight four-word sets for the 32-node primary network. Use 12 independent behavioral items in two option orders, each on a fresh branch of the transcript. Select the confirmatory items before viewing test behavior.

Screen overlap, ambiguous senses, token forms, direct topic links, prompt family leakage and duplicate stories. Use two separate local LLM reasoning agents to rate the stimulus relationships, ambiguity and distance, blind to outcome data. Resolve disagreements with a fresh adjudication pass and retain the original votes. Keep a prespecified matched set and report the all-material sensitivity. Archive rating prompts, versions, counts and decision rules before formal evaluation. Use deterministic scoring for clear behavioral responses with a blinded local-agent audit.

### 4.2 Define the unit of work

Use a manifest keyed by protocol digest, checkpoint revision, split, arm, topic pair, block, side, writing pass, anchor, checkpoint turn, probe type, stimulus, option order and intervention. Derive a stable task ID from these fields. Include the prompt hash, execution seed and scoring version. A repeated task with changed content invalidates that result and its dependents.

1. On a fresh history, use the model's native chat template once. Retain exact input token IDs, visible answer offsets and all model-specific stop tokens locally. Check that no special tokens were inserted twice.
2. Generate the anchor greedily without forced tokens. Use the same predetermined maximum answer length and stopping policy across the block. Require all four complete correct token sequences, including punctuation, spacing and termination, to match at aligned positions. Before any graph-based exclusions, record agreement, correctness, incorrect agreement, mismatch, truncation, position failure and infrastructure failure separately.
3. Compute per-step answer log probability, margin over the next alternative, entropy and full-vocabulary Jensen-Shannon divergence for aligned pairs. A distribution at position $t$ predicts token $t+1$. Distinguish the state predicting the first answer token from the state after the last visible answer token has been processed. Explicitly process that last token if the generation API has not returned its state.
4. Create an independent fork from the completed, correctly formatted assistant turn for each probe. Verify the serialized prefix against a one-shot, fully formatted reference conversation. No earlier probe, generated choice, probe cache mutation or experiment label may enter a sibling fork. Begin with exact prefix replay. Adopt cache reuse only after the equivalence tests in Section 5.
5. For the **natural-answer** population include only fully matched blocks. For the **supplied-answer** population impose the registered canonical answer in every block and report all outcomes separately. Reuse an identical measurement only after verifying the full prefix token hash, model, positions and settings. Preserve two population labels without counting identical work as extra independent evidence.
6. Write completed local measurements atomically. Validate shape, finite values, token hashes and expected task counts before marking a block complete. On restart, resume only exact matches. Never count a failed inference as a behavioral refusal or as a zero effect. Record exclusions and missingness in the public summary.

### 4.3 Four measurement branches

| Branch | Measurement contract | Required check |
|---|---|---|
| Answer | Last prompt state, final visible answer state, confidence and history features | Same-topic retrieval across independent writing passes, compared with crossed topics |
| Geometry | Neutral carrier ending in one concept, plus a second carrier on the audit set. Collect input lookup and post-block residuals at blocks 7, 14, 21 and 28, numbered from 1. Block 21 is primary. | Use the final cue token. Distinguish the actual last block output before final normalization from the model's normalized final state. Verify every hook against an explicit reference. |
| Association | Request one associated word, without displaying candidates. Gather the log probabilities of all valid candidate starts from one next-token distribution per cue. | Check capitalization and spacing at the real boundary, disjoint forms, captured mass, self-repetition and complete-word agreement. |
| Decisions | Ask which object belongs with a new object in a new setting. Generate the full response with each option order on separate copies. | Use a frozen parser and blinded audit. Keep invalids, reversals and both raw order scores. |

Use a small audit on at least 10% of development cue-history combinations, stratified by frequency, panel mass and history type. Verify the full word and allowed terminator by teacher forcing, compare with unrestricted completions and inspect longer words sharing a starting token. Lock a minimum coverage rule, completion-validity threshold and rank-agreement requirement using the pilot. If necessary, switch to complete-word scores on development data before freezing. Track out-of-panel mass even when the graph is conditional.

### 4.4 Resource estimate and schedule

| Phase | Starting size | Action |
|---|---|---|
| Smoke test | One small block with one quartet and two choices | Exercise both answer populations, resumed versus fresh execution, and the entire export path |
| Pilot | 4 ordinary pairs plus controls and a controlled contrast on 1.5B, then a 7B feasibility subset | Measure memory, throughput, retention, scoring validity and storage. Pilot data never enter confirmation. |
| Development | 16 new pairs plus controlled development scripts | Calibrate the primary 7B pipeline, tune using grouped folds, and estimate sample requirements |
| Locked ordinary study | Initially 32 analyzable pairs, 2 anchor blocks per pair and 4 histories per block | Run the 7B primary model. Freeze material count including expected attrition before confirmation. |
| Replication | Run the locked panel with 1.5B on unseen evaluation material, and a held-out second panel on 7B | Separate a model-size comparison from a vocabulary change. Show both per-model retention and the common retained subset. |
| Dynamics and mechanism | Start with 12 unseen controlled scenario families and their matched schedules. Use separate H4 discovery and evaluation material. | Report exploratory status unless independently powered. Run H4 only after its gate passes. |

The nominal ordinary design has 256 prefixes. Each uses 32 geometry probes, 32 association probes and 24 generated decisions. That is **22,528 probe continuations per model** before controls, additional populations, audits, replication or trajectories. It is not a count of independent observations. A 32-node panel supplies 992 directed edges without 992 separate prompts. For dynamics, budget the sum of all scheduled checkpoints times the tested branches. Deduplicate only verifiably identical prefixes.

After the pilot, publish a workload table with planned counts, median and high-percentile seconds per block, estimated GPU-hours per phase and storage projections. Estimate each phase from its own representative pilot measurements. Include retries and audit overhead. Label estimates and actuals separately. Do not impose a speculative wall-clock deadline or shrink the sample after seeing outcomes.

## 5. Validation and theory experiments

Run the following before confirmation. Use hand-checkable fixtures and deliberately constructed numerical examples. Execute numerical experiments on the selected CUDA device. Render explanatory plots on the host. Keep all illustrative data separate from LLM observations.

| Check | Test | Expected outcome or recovery |
|---|---|---|
| Device isolation | Assert actual devices throughout a full forward and decoding step. Exercise the missing-Ada failure path without loading a substitute. | No CPU, T2000, alternate GPU or remote inference |
| Prefix fidelity | Compare contiguous replay, cached replay, singleton versus batched inputs and reversed fork order | Same token decisions within the calibrated reproducibility regime. Diagnose near-tied logits. If batching or cache reuse changes results, use the validated reference path. |
| Reset | Delete the differing history from both branches, then replay the same complete suffix with reset positions and cache | Numeric differences within calibrated tolerance. A persistent effect is an implementation defect. |
| Alignment | Insert an extra space, punctuation change, different stop, missing turn and shifted position in fixtures | All fail the intended match checks, with distinct recorded reasons |
| Conservation | Check row mass, diagonal mask, off-panel mass, symmetry where required and finite distances | No self-edge leakage, undefined divisions or silent replacement of missing scores |
| Data separation | Deliberately duplicate an item family across splits, inject a test-only value into an estimator and corrupt an output checksum | The pipeline refuses leakage or reuses no corrupted results |
| Recovery | Interrupt a pilot block, rerun in a different work order and rebuild the output index | No duplicate tasks, lost rows or extra statistical replicates |
| Positive sensitivity | Use prespecified direct associates and the controlled grouping contrast | Direct associates validate the instrument. Failure of a particular theory prediction is an experimental outcome. |

### Theory A. Word accessibility versus relational change

Compute $L_{ij}=\log p_{ij}$ for $i\ne j$ using the registered token or word probabilities. With $M_i=\sum_{j\ne i}p_{ij}$, set $P_{ij}=p_{ij}/M_i$ on the panel. Estimate the off-diagonal least-squares fit

$$
L_{ij}=\mu+a_i+b_j+R_{ij},\qquad \sum_i a_i=\sum_j b_j=0.
$$

Use a fixed full-rank contrast design or a constrained solve. The missing diagonal makes naive full-matrix double centering inappropriate. Verify row and column residual sums. Algebraically add a cue offset and a target-word offset to a test matrix, then renormalize by row. The fitted $R$ must stay invariant. A deliberate change in a single association should survive. Check row-specific temperature changes separately.

For $S_{ij}=(W_{ij}+W_{ji})/2$ use

$$
q(W)=\tfrac{1}{2}(S_{ab}+S_{cd}-S_{ad}-S_{bc}).
$$

With painter, carpenter, saw and brush assigned to $a,b,c,d$, respectively, this compares tradespeople and tools with their corresponding activities. Demonstrate that $q(L)=q(R)$ for the additive fit. Explain $\exp(q)$ as the geometric-mean same-kind to same-event probability ratio. Keep $Q$ as the equal-weight mean over quartets and retain the individual scores.

### Theory B. A moving center versus moving neighbors

Compute squared Euclidean distances $D^\ell_{ij}$ and affinity $G^\ell=-D^\ell/\overline{D^\ell}$ using the mean over distinct unordered concept pairs. Reject degenerate zero-scale cases explicitly. A uniform translation, orthogonal rotation or nonzero common scaling leaves $G^\ell$ unchanged. Compare those cases with a local deformation moving one concept toward a partner. Record centroid displacement and raw scale alongside the invariant measure. Repeat with centered cosine distances. Explain why two visibly displaced embedding clouds can encode the same relative relationships.

### Theory C. Why replicate the topic contrast?

Vectorize the off-diagonal $R$ as $g$. For writing passes $r=1,2$, define $\delta_r=g(A_r)-g(B_r)$ and

$$
T_b=\frac{\delta_1^{\mathsf{T}}\delta_2}{m(m-1)}.
$$

Show the equality with half the difference between the sum of crossed-topic squared distances and the sum of within-topic squared distances, each normalized per edge. Under $\delta_r=s+\epsilon_r$ with independent centered errors, the expected value is $\lVert s\rVert^2/[m(m-1)]$. Shared writing artifacts add cross-error covariance. Demonstrate zero signal, shared true signal, reversed signal and correlated nuisance cases. Retain negative observations. Compare with the positively biased single-pass squared distance.

### Theory D. Apparent smoothness

Construct two transparent illustrations using matched endpoints. In one, each trajectory follows a gradual response. In the other, each trajectory jumps once at a different turn. Show that population averages can look similar. Verify that the evaluation displays individual trajectories, jump sizes and genuinely prospective errors. Label every such panel **constructed illustration**. Do not pool it with empirical outcomes or optimize an empirical test threshold on the locked data.

## 6. Lock the design, then run inference

### 6.1 Pilot and freeze

Use the scientific plan's starting gates of at least 80% completely matched natural blocks and 90% interpretable choice responses. Require successful device, identity, direct-association, reset and alignment checks. Calibrate numeric tolerances from repeated reference runs, including close logit ties, before inspecting condition contrasts. If the instrument fails, fix it on pilot material and repeat calibration. If the instrument works but distant concepts show no effect, continue with the registered test. Avoid optimizing the study for a positive outcome.

Estimate the paired standard deviations of $T_b$ and the behavioral loss difference after aggregating within topic pairs. Use the larger sample requirement for the two primary tests. Start with $n\approx(2.8\sigma/\delta)^2$ for 80% power at a two-sided 5% level and check the actual clustered design by resampling development families on the GPU. For H2 convert the relative target to absolute loss using the development baseline. Inflate by the observed **pair-level** retention, with a predetermined rule for partially observed pairs. A recommended primary rule requires both anchor blocks. Keep the one-complete-block estimate as a sensitivity analysis.

If both anchor blocks are required, plan from complete-pair retention directly. Before confirmation, fix the number of attempted pairs and disclose any eventual shortfall. Do not keep adding pairs in response to an effect estimate.

Commit a frozen protocol before the first confirmatory evaluation. Record model and tokenizer commits, generation settings, seeds, prompts, panel order, splits, sample counts, inclusion rules, software versions, code revision, layers, word-scoring method, tolerances, hypothesis ordering, practical margins, baseline parameters, intervention budget, H3 schedule comparison and representative-figure IDs. Store the digest in every measurement. If a later bug affects those choices, preserve the original outputs and log the corrected version and the effect on confirmatory status.

### 6.2 H1, H2 and H1g

**H1. Reproducibility of network change.** Average $T_b$ over complete anchor blocks within each pair, then give topic pairs equal weight. Report neutral-versus-neutral, ordinary-versus-word-list, common-ending and direct-associate comparisons. Also calculate neutral-mass-weighted $T$, within-row ranks, matched row dispersion and the stricter anchor-confidence subset. Use $\sum_e w_e\delta_{1e}\delta_{2e}$ with $\sum_e w_e=1$ for weighted $T$. Do not divide by the edge count again.

**H2. Forecast behavior on a new writing pass.** Use $+1$ for the same-kind choice, $-1$ for a shared event and 0 for invalid or unresolved text. Average both option orders within the item, then equally over items to form $Y$. Report invalid and reversal rates separately, including a valid-only sensitivity analysis. For each pass $r$, predict the opposite pass's $\Delta_{3-r}Y$, with $\Delta_r Z=Z(A_r)-Z(B_r)$.

- Fit $f_0$ on development pairs using the strongest prespecified simple features from the scientific plan, including lexical, pooled-history, style, answer uncertainty and an independently calibrated answer-state direction. Include a zero-change benchmark and report an answer-only forecast.
- Fit $f_1$ with the same feature set and an additional $\Delta_r Q(R)$ constrained to have a nonnegative coefficient. Use low-dimensional ridge regression. A practical solver fits the unconstrained model and, if this one coefficient is negative, refits on the boundary with that coefficient fixed at zero. Check the boundary solution. Keep the tuning rule identical. Use a signed contrast design without an arbitrary A/B intercept.
- For secondary $f_2$ add $\Delta_r Q(G^{21})$ and a small number of development-fitted network components. Compare against equally many answer-state components. Preprocessing, rank selection, projection axes and penalty tuning must occur inside grouped development folds. Never use held-out target responses to calculate features or to choose a model.
- For each block average the two errors for each predictor and export $B_b=\mathrm{MSE}_{0,b}-\mathrm{MSE}_{1,b}$. Require a positive improvement and an advantage over predicting zero. Report absolute error, calibration, signed changes, mean squared errors and their relative reduction, omitting unstable ratios near zero. If the response has virtually no variation, report the limitation.

**H1g. Do the internal and output maps agree?** Correlate the upper triangle of the A-minus-B change in $G^{21}$ with the same edges of the symmetrized change in $R$ from the other pass. Reverse the roles of the passes and average. Use Spearman ranks with average ranks for ties. Flag constant matrices and report a zero-correspondence sensitivity analysis. Compare with joint row-and-column permutations within frequency strata. Report all other depths with simultaneous uncertainty bands. Do not claim causality from correlation.

**Network descriptors.** Export row-wise Jensen-Shannon divergence, node displacement in $R$, top-neighbor Jaccard retention at 3, 5 and 8 neighbors, within-kind and event mixing, and the first five nontrivial eigenvalues of the normalized Laplacian of symmetrized $P$. Use a fixed node order. Compare between-topic and within-topic stability. Compute the main tests on all edges regardless of display thresholds. Do not average arbitrary signed A-minus-B edges across unrelated topic pairs and call that a shared direction.

### 6.3 Uncertainty and reporting rules

- Start with 10,000 paired cluster bootstrap draws for two-sided 95% intervals. Resample complete topic pairs and retain their linked rows. Separately resample item families as well as topics to assess generalization to both. Resample scenarios for H3 and H4. Record seeds and draws, never every bootstrap tensor. If many draws are degenerate, report how many and why.
- Under an exchangeable null for H1, swap A and B in the second writing pass for each entire pair. Swapping both passes preserves $T$. Use 10,000 random permutations, or exact enumeration for small feasible sets. Use a plus-one correction for Monte Carlo tail probabilities. Prefer design-based uncertainty over an invalid permutation null.
- Fixed order for formal claims is **H1, then H2, then H1g**. Each needs the positive lower endpoint of the registered two-sided interval and its required comparator checks. If a gate fails, continue calculating later estimates and mark them descriptive. Treat H3 and H4 as secondary unless independently registered and powered. Apply simultaneous bands to layer profiles and false discovery control for any individual-edge tests.
- Proposed meaningful thresholds are 0.0025 for mean $T$ and a 5% reduction in held-out mean squared error. Freeze the justified values before confirmation. Distinguish a detectable small effect, an effect above the practical threshold, a useful upper bound near zero and an inconclusive interval. List changes in retention, approximate word scoring, and low-probability edge sensitivity with the conclusion.

## 7. Explore time, mechanisms and the human analogy

### 7.1 H3. Follow a conversation without contaminating it

Let K denote a same-kind exchange, E a same-event exchange and N a neutral exchange. Use equally long, self-contained turns with the exact same final text wherever a comparison requires it. At each turn, **fork** an anchor and measurement transcript, collect the profile, then resume the original conversation without that fork. Never feed the anchor, a probe or its answer into the next checkpoint.

| Schedule pair | Test |
|---|---|
| `KKKKEEEE` and `EEEEKKKK` | Reversal, latency and persistence |
| `KKEEN` and `EEKKN` | Same counts and identical neutral ending with different order |
| `KEKE` and `KKEE`, plus reversed labels | Same counts and final type, different ordering |
| `KKEENN` and `EEKKNN` | Matched last two turns |
| One to four K or E exposures followed by one, two or four N turns | Dose, washout and half-life |
| Neutral throughout and a new chat with just the shared suffix | Length and reset controls |

Fit the gradual model $z_t=\rho z_{t-1}+(1-\rho)u_t$, with $z_0=0$, inputs $+1,-1,0$ for K, E, N and $0\leq\rho<1$. Start with a fixed development grid from 0 through 0.99 in increments of 0.01 and fit separate observation equations for $Q(R)$, $Q(G^{21})$ and $Y$. Compare with length alone, last turn, last nonneutral turn, last two turns, equal weighting of all prior turns, a single change point, a token-distance decay and a two-state hidden Markov model. Select competitors on grouped development sequences. For the change-point and hidden-state models use only information available by the forecast origin. Do not fit a breakpoint retrospectively to a test curve or use future-aware smoothing.

Evaluate the next observation and the whole sequence separately, with identical information budgets for competitors. For $0<\rho<1$ report $\log(1/2)/\log\rho$ in exchanges and uncertainty. Plot each sequence as well as the mean. Compare individual jump sizes and intermediate observations with paraphrase variability. Analyze a fixed cohort of naturally matched trajectories, with the complete supplied-answer cohort as a separate check.

Repeat selected schedules on ordinary topics. Compute the projection onto the line between independent A and B reference profiles as in Section 5.2 of the scientific plan. Retain overshoot, orthogonal displacement and raw distances. Record weakly separated reference pairs instead of forcing a trajectory. If a discrete or recency account performs just as well, report the ambiguity.

### 7.2 H4. Optional causal study

Proceed if the controlled direction replicates across held-out scripts in both the network and generated choices, and the cache equivalence tests pass. Choose the layer window, number of visible answer positions and intervention budget on discovery data only. Prefer one small contiguous window. Before evaluation freeze a collateral-accuracy margin on independent factual probes and the matched control protocol.

Use actual KV heads and matching absolute positions. Start from independently verified donor and recipient caches. Replace only the selected keys and values of visible answer tokens, leaving earlier text and all other recipient entries intact. Maintain position encoding and causal masks. Recompute subsequent probes from a fresh copy. Log the exact intervention semantics and never merge these records with natural observations.

Compare both directions with self-patching, same-condition donors, neighboring positions, equal-budget random sites and norm-matched perturbations. Measure raw shifts in $Y$ and $Q$, and

$$
C=\tfrac{1}{2}\{Y(E\leftarrow K)-Y(E)+Y(K)-Y(K\leftarrow E)\}.
$$

If selective, separate key-only, value-only and joint swaps. Estimate their interaction and compare with a matched restriction on reading earlier turns. If the implementation cannot isolate the intended cache site, stop this extension. The fixed answer predates the patch, so its preservation is automatic. The useful control is factual accuracy on **new** probes. Only claim route-specific sufficiency under the tested intervention.

### 7.3 Model reference

Use independent local model ratings and matched-model replication. Report agreement, disagreements and sensitivity to the automated filters. Behavioral psychology remains a theoretical comparison. All measurements are computational.

## 8. Small, reproducible results package

Publish a curated snapshot under `results/<study_id>/`. Name runs by protocol and revision. Keep full execution state locally. Use deterministic ordering, documented units, explicit missing-value reasons and stable IDs. Plain CSV or JSON is preferable for small files. Use compressed tabular data for larger required matrices. Every figure and headline statistic must be traceable to these tracked files.

| Tracked result | Minimum content |
|---|---|
| `manifest.json` and `protocol.json` | Input and code hashes, revisions, device class, precision, seeds, scoring definitions, filters, analysis populations, stage status and intended counts |
| `retention.csv` and `exclusions.csv` | Counts by arm, model, split, pair and reason, with no outcome-based omissions |
| `pair_effects.csv` | Pair and block IDs, population, model, $T$, within and across distances, $B$, prediction errors, primary geometry correlation, controls and practical margins |
| `choice_scores.csv` and `forecasts.csv` | Item-level order scores, valid flags, observed changes, frozen predictions and fold identifiers |
| `nodes.csv`, `network_edges.csv.gz` and `layer_profiles.csv` | Fixed layout and order, labels and relation types, selected example matrices for both conditions and passes, full signed differences, node diagnostics, per-pair statistics and layer curves |
| `trajectories.csv` and `interventions.csv` | Schedule, family, checkpoint, observed values, prospective predictions, intervention/control effects and collateral outcomes. Record omitted stages in the manifest. |
| `estimates.csv`, `theory_checks.csv` and `resources.csv` | Units, estimates, interval bounds, independent sample counts, tests, scope, constructed checks, memory, time and storage |
| `figure_sources.csv` and `checksums.sha256` | Map each figure and report table to its data, filters and renderer. Hash the released inputs and outputs, excluding the checksum file itself. |

Publish all numeric values needed to reproduce the plotted uncertainty, including simultaneous bands, even if the underlying resampling arrays remain local. Retain enough per-unit summary data to recompute the headline estimates. Use a small dictionary explaining every column. For the report, export the matched-anchor example, its per-step token probabilities, theory illustration coordinates, fixed uncertainty bands and exact display data even when the model outputs remain local. Record skip reasons at the stage level instead of creating empty, apparently successful result tables.

## 9. Final report and figure specification

Build **one internal technical report** in `report/` at the end. It should answer what was measured, why each theoretical prediction follows, what happened, how reliable the results are, and what remains unresolved. Use a plain descriptive title such as *What Changed After the Same Answer? Experimental Findings and Theory Checks*. Use an ordinary article or report layout with clear section headings. No conference template, publication abstract, author claims, submission package or draft manuscript.

### 9.1 Required figures

Generate plots on the host from the curated tables, with Matplotlib and a host graph-layout library if helpful. Favor readable vector PDF output, consistent font sizes, direct labels, shared scales, clear units and captions that explain the scientific comparison. Use one colorblind-safe palette and distinguish signs by line style as well as color. Render a figure only if its data exist. Explain a missing stage in the text.

| File under `figures/` | Visual and reading guide |
|---|---|
| `01_matched_answers.pdf` | Show two registered histories, the exact shared answer and aligned token probabilities. Include the flow from attempted blocks to matched blocks. Show the remaining distribution differences. |
| `02_theory_checks.pdf` | Small panels comparing generic word boosts with target-specific edge changes, translated clouds with deformed clouds, and gradual individual trajectories with mixtures of jumps. Label the constructed examples unambiguously. |
| `03_association_networks.pdf` | Use the same neutral layout for A and B and the signed A-minus-B contrast. Show a legible quartet or small neighborhood with arrows and shared width scale, next to the full 32 by 32 heatmap. Mark the excluded diagonal and center the difference scale at zero. |
| `04_geometry_by_layer.pdf` | Show centroid movement, relative geometry changes, within-versus-between history distances and cross-pass agreement by depth. Mark the registered primary layer and plot the uncertainty bands. |
| `05_behavioral_transfer.pdf` | Plot held-out predicted versus observed changes with identity and zero lines. Pair model errors by topic. Show the zero, simple, network and answer-only forecasts and the practical reference margin. |
| `06_history_dynamics.pdf` | Plot individual traces, group summaries, transition markers, matched endings, forecast errors and the best gradual and discrete forecasts. Show the ordinary-topic transfer separately. |
| `07_causal_controls.pdf` | When H4 runs, show both patch directions, sham comparisons, key/value contributions, uncertainty and factual-control changes in a separate panel. |

Use Figure 3 as the main explanatory visual. Freeze the example ID on development information, with an ordered fallback list for missing anchors. Fix graph coordinates from a neutral reference and export them. For a readable overlay, use the union of the top two directed neighbors per displayed cue across A and B, and repeat at another density in the supplement. Use positive widths based on absolute magnitude for signed differences. Do not redraw layouts independently or omit weak edges from the statistical analysis. Include at least one example where the model's answer and the measured relation appear stable if the data justify it. Never select only the most dramatic example.

### 9.2 Report order

1. **One-page findings overview.** Give exact model, number of independent pairs, natural-answer retention, principal effect estimates with 95% intervals, scope of each conclusion, and a short answer in everyday language. Include null, unstable and untested outcomes.
2. **A worked example.** Trace one registered block from its two histories through the shared tokens, a quartet, layer distances and an unseen decision. Translate a measured change in $q$ into $\exp(\Delta q)$ and explain the ratio. Show why general word popularity alone cannot explain that ratio.
3. **Theory and measurement.** Explain the four theory checks with concise derivations. Separate constructed examples, pilot observations, confirmatory evidence and secondary analyses.
4. **Experiments.** Show split counts, models, quality controls, comparisons, results and failure cases for H1, H2, H1g, H3 and, when eligible, H4. Keep natural and supplied answers in separately labeled panels.
5. **Implications and limits.** Distinguish simple topic retrieval, relational priming, predictive associative change and evidence for gradual dependence. Compare the conclusions against the prior studies cited in the scientific plan. State whether the evidence warrants any persona-like language.
6. **Reproduction appendix.** Include tested commands, revisions, data access, assumptions, device records, compute and storage costs, exclusions, deviations, checksums and unresolved questions. Use a checked bibliography and cite only papers actually discussed.

### 9.3 Build and validate on the host

Keep `report/main.tex`, `report/references.bib`, included TeX files, custom styles and generated table fragments in Git. Generate numeric tables and headline macros from the approved result tables. Keep figures in `figures/` and reference them by relative path. Place intermediate TeX files in an ignored build directory. Publish the validated final copy as `report/Persona_Associations_Experimental_Report.pdf`.

Compile from `report/` using `latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build main.tex` or a documented equivalent. Check exit status, undefined references and citations, missing figures, overfull boxes and accidental blank pages. Use `pdfinfo`, `pdftotext` and page renders from `pdftoppm` to inspect every page at reading size. Check axis labels, legend placement, mathematical symbols, table widths and graph labels.

Test a fresh export of the tracked files in a temporary directory without creating another Git branch or worktree. With models and CUDA unavailable to the renderer, regenerate every released plot and report table and rebuild the PDF. Compare numeric data and rendered content, allowing for timestamp metadata. Verify all planned report claims against the summary tables. If results are incomplete because of a technical blocker, mark the current status and preserve the resume point. Never present an empty template, a pilot-only run or synthetic data as a completed empirical study.

## 10. Completion checklist for the executing Codex session

- [ ] Confirm the intended checkout, `main`, and exact remote. Protect existing work.
- [ ] Record device identity, CUDA validation, software versions and feasibility measurements.
- [ ] Verify the data splits, controls, word-scoring audit, reset, cache and recovery tests.
- [ ] Freeze the analysis before examining confirmation outcomes. Record all deviations.
- [ ] Complete the planned feasible experiments, theory checks, comparisons and sensitivity analyses. Explain every skipped extension.
- [ ] Commit reproducible key results, all final figures, all LaTeX sources and the complete compiled technical report. Confirm no model files, private inputs, credentials, raw caches or temporary build products entered Git.
- [ ] Verify the clean, host-only figure and report rebuild. Check the final PDF visually.
- [ ] Push only to `main` and compare local and remote commit hashes. Report any failure accurately.
- [ ] Return the report path, key results path, principal findings and uncertainties, device used, actual resource consumption, final commit hash, remote verification and any pending work. Stop before manuscript production.

## Technical references for implementation

The companion scientific plan contains the research bibliography. Use the documentation matching the installed revisions when implementing these operations.

- [NVIDIA CUDA device enumeration and UUID masking](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html) and [PyTorch CUDA semantics and memory accounting](https://docs.pytorch.org/docs/stable/notes/cuda.html).
- [Qwen2.5-1.5B configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json) and [Qwen2.5-7B configuration](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json). Pin the exact revisions used for experiments.
- [Hugging Face snapshot downloads](https://huggingface.co/docs/huggingface_hub/en/guides/download), [chat templating](https://huggingface.co/docs/transformers/en/chat_templating), [Qwen2 model outputs](https://huggingface.co/docs/transformers/en/model_doc/qwen2) and [cache behavior](https://huggingface.co/docs/transformers/en/cache_explanation).
- [Git symbolic references](https://git-scm.com/docs/git-symbolic-ref), [remote ref inspection](https://git-scm.com/docs/git-ls-remote), [explicit push refspecs](https://git-scm.com/docs/git-push) and [latexmk](https://ctan.org/pkg/latexmk).
