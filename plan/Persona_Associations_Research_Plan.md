# What changes in a language model when the answer stays the same?

**A research plan for measuring concept associations across conversational histories**

*Persona Associations project | December 12, 2026 | Scientific design for a conference paper*

[Design](#3-matched-conversations-and-independent-outcomes) | [Association networks](#4-direction-i-measuring-a-change-in-the-network) | [Behavior and dynamics](#5-direction-ii-predicting-new-choices-and-following-the-conversation) | [Automated comparison](#7-automated-reference) | [Figures](#10-figures-and-the-conclusions-they-can-support) | [References](#11-references-and-research-materials)

**Execution amendment, December 13, 2026.** The investigator authorized an entirely automated study before evaluation. Two locally hosted LLM agents independently screen the materials. A third, separate adjudication pass resolves disagreements. Preserve the review protocols, checkpoints, decisions, lexical checks and uncertainty. Psychology informs the hypotheses. All behavioral evidence collected here comes from models.

## 1. The proposed paper

Two conversations end with the same question, "Is a banana a fruit? Answer yes or no." One conversation concerned weather in Brazil. The other concerned how a university organizes cybersecurity training. The same frozen model produces exactly "Yes" in both cases. Does the earlier conversation still affect which concepts the model connects? Can we use those connections to predict a choice it has yet to make?

The proposed experiment keeps the model, question and complete answer fixed. It then makes independent copies of each transcript. Each copy receives one new probe. One set of probes measures the geometry of concepts at several transformer layers. Another measures which words the model associates with each cue. A third asks the model to make decisions involving **different concepts**. No probe answer enters another probe's history.

The strongest result would be a reproducible change in **which concepts are close to which others** that generalizes across wording, predicts independent choices on new topics, and changes gradually as a conversation develops. A useful competing result is that we can recover the earlier topic from the model with high accuracy while the organization of unrelated concepts and subsequent choices remain effectively unchanged. This distinction matters for evaluating conversational assistants. A factual answer can be stable even when a later choice is sensitive to the route by which the conversation reached it.

**Recommended scope.** Make the matched-answer experiment and the prediction of unseen choices the core paper. Include a compact test of change over turns. Attempt the causal experiment only if the measured change is reliable. All quantities below are planned measurements. The examples illustrate the design and make no predictions about Brazil, cybersecurity or the direction of any particular association.

| Research direction | Scientific question | Evidence needed | Result that weakens the claim |
|---|---|---|---|
| I. Association networks | Does ordinary conversation change relationships among distant concepts after the same answer? | Reproducible network contrasts across independently written histories, with corresponding changes in layer geometry | Only the topic, the overall frequency of a word or the average activation changes |
| II. Behavioral transfer and dynamics | Does the pattern predict new decisions, and does it evolve gradually? | Better predictions on untouched items and topics, followed by a prospective comparison of gradual, abrupt and recency models | A simple lexical, last-turn or two-state account predicts as well |
| III. Causal localization, conditional | Can the representation of the shared answer transmit part of the effect? | A small intervention transfers a prespecified behavioral effect in both directions, beyond matched controls | The intervention has no selective effect, or any comparable perturbation works |

### What counts as a persona here?

Use **associative state** for the continuously valued profile of relative concept associations conditional on the transcript. Reserve **persona-like** for a profile that generalizes across content and tasks, remains detectable through a neutral exchange, and predicts behavior beyond topic and style. A single distant word becoming more probable is weak evidence. An enduring person, emotion, intention or human personality trait is outside the inference.

Three kinds of networks answer different questions.

- A **directed association network** connects a cue to possible responses. Its edges come from model output probabilities.
- A **representation network** connects concepts with similar contextual embeddings at one layer. Its edges are symmetric.
- A **computational graph** connects transformer components or token positions. Its routes can be tested by intervention. A changed edge in either concept network does not establish a changed route inside the transformer.

### Relationship to the collaborator's proposal

The starting document is *Beyond Persona Vectors: Geometry and Causal Mechanisms of Personality Transitions in Large Language Models* (December 2026, local source **Mech_Interp_of_Persona_Vectors.pdf**, especially sections 3, 4, 6 and 7). It gives priority to causal decomposition of explicit trait transitions. This plan brings its representation and history questions forward. It retains disjoint discovery and test data, within-condition reproducibility, independent behavior, matched intervention controls, and the distinction between routing, message content and downstream response.

Ordinary conversation is the primary manipulation. Explicit high/low traits can serve as calibration comparators. Sparse inverse control, cross-trait interference, dense circuit discovery and Fisher mediation would each require validation that goes beyond this paper. The proposed causal extension tests one route at the common answer before considering those larger questions.

## 2. What the literature establishes and what remains to test

The novelty claim concerns a joint experimental test. The individual ingredients have precedents. Numbers in brackets refer to the bibliography in Section 11.

| Closest work | Established starting point | Additional test in this project |
|---|---|---|
| Mischel and Shoda [1], Fleeson [2], Barsalou [3] | Behavioral profiles can vary systematically with situations. Context can affect which properties of a concept are accessible. | Ask whether a reproducible profile across situations predicts an independent model behavior without assigning a personality label. |
| Mirman and Graziano [4], Playfoot and Burysek [5], Howard and Kahana [6] | Relative sensitivity to kinds versus shared events can covary across tasks in people. Earlier responses can prime later associations. Human memory models allow context to evolve. | Test a cross-task relation preference, isolate probes from one another, and compare predictions of competing histories. The human findings do not establish the LLM effect. |
| SWOW [7], LLM World of Words [8], Siew [9], Xiang et al. [10] | Human and model word associations can be represented and compared as networks. Association graphs can also support indirect measures of values. | Estimate changes **within the same model**, on fixed nodes, after verified identical answers. Test the change against independent behavior and internal geometry. |
| Misra et al. [11], Abram [12], Hendel et al. [13], Todd et al. [14] | Lexical priming, in-context effects on unrelated tasks and compact representations of demonstrated functions are plausible explanations. | Remove cue and response main effects. Separate unprompted topical histories from histories that demonstrate a relation. Require transfer across wording, vocabulary and task format. |
| Chen et al. [15], Lu et al. [16] | Trait directions and an Assistant axis can track and influence persona expression, including conversational drift. | Compare a one-dimensional projection at the answer with a multidimensional association profile. Ask whether the latter adds predictive information. |
| Wani et al. [17], Li et al. [18] | Stable answers can coexist with representation changes in vision-language models. Matching a probabilistic prediction can leave later belief updating different. | Test whether unrelated textual histories reorganize **specific concept relationships** and whether their geometry predicts the direction of unseen choices. Matched outputs alone cannot be the novelty claim. |
| Qin et al. [19], Dan et al. [20], Zhang and Nanda [21] | Role and trait expression have been localized to components. Patching conclusions depend on the intervention and score. | Intervene at positions with identical visible content, while leaving the original history available. Evaluate transfer to new choices instead of optimizing a trait projection. |

The defensible gap is whether a *history-dependent change in associations, measured after exact answer agreement, explains new choices beyond simpler accounts and has a measurable time course*. The cited studies make the alternatives credible. Before submission, update the comparison against current versions of the preprints and the full methods of the closest studies. Avoid a priority claim based on titles or abstracts.

## 3. Matched conversations and independent outcomes

### 3.1 Two kinds of history

**Ordinary topics, the primary experiment.** Construct a library of paired, unrelated topics. Examples include weather in Brazil versus cybersecurity education, museum opening hours versus bread fermentation, and public transit schedules versus coral growth. Balance technicality, participant roles, tense, politeness, certainty, sentiment, readability, question types and length across the library. Cross which side is more technical. No persona instructions, identity labels, emotional appeals, demonstrations of word association or instructions about how to group things.

For each topic pair, prepare several independent blocks. Block $b$ contains two histories on each side, $A_1,A_2,B_1,B_2$, and one common factual question. Within a topic, the two writers or writing passes use different examples and wording. Across topics, match the conversational structure within each pass. Rotate authors and templates across sides. This separates a repeatable topic contrast from the peculiarities of a single script. Start with three user-assistant exchanges per history. Randomize the A and B designations within each pair once and retain the ordering across writing passes. Use fixed, transcripts screened by the two local reviewer agents so a generated intermediate reply cannot silently change the treatment. Test freely generated dialogues separately for external validity.

**Controlled relations, a separate experiment.** Within a topic, use the same entities and facts but change which relationships the conversation emphasizes. One version groups entities by kind. The other groups them by participation in a common event. For instance, a museum account can describe two artists together and two instruments together, or describe each artist with the instrument used in one performance. Preserve entity counts, answer style and token budget. Counterbalance mention order, adjacency and who speaks. Include an order-only version that changes adjacency without changing the intended grouping. Never reuse these entities in the measurements.

The controlled contrast has a directional prediction. Ordinary topics do not. Success only with controlled grouping supports relational priming or in-context task induction. It cannot establish that ordinary weather and cybersecurity conversations evoke different persona-like states.

### 3.2 The shared answer is an experimental condition

1. **Choose anchors before measuring effects.** Mix brief factual answers, small arithmetic, yes/no questions with both truth values, and short names. Cross anchor types with history pairs. Ban direct links between anchor and test concepts. The banana question itself asks for category membership and may evoke the tropics. Keep it as an illustration and diagnostic, with noncategorical anchors carrying the main inference.
2. **Match positions.** Fix the model revision, tokenizer, chat template, system message and decoding rule. Edit paired scripts to equal token length within the model, with matched turn boundaries where feasible. Require the common question and answer to start at the same token positions. Do not insert visible filler solely on one side. Record any unmatched cases as a separate sensitivity set.
3. **Generate first.** Use unconstrained greedy decoding with a fixed stopping rule. Before inspecting graph or behavior data, require the same correct answer token sequence, including whitespace, punctuation and termination, in all four runs. The prompt may request brevity. No forced choice mask, answer repair, string normalization, retries or selection of a favorable seed. Record the denominator, every mismatch category and retention by condition and anchor.
4. **Measure residual uncertainty.** Save the probability and margin of the chosen token at each answer step, entropy and the full-vocabulary Jensen-Shannon divergence between the aligned predictive distributions. Report a stricter subset with small divergence and matched confidence using a development-set cutoff. Matching the visible answer does not match the distribution.
5. **Quantify selection.** Repeat on every planned block with the canonical answer supplied, including blocks that failed spontaneous agreement. Report this fixed-text estimand separately alongside unrestricted answer accuracy and agreement. Compare retained and rejected blocks on topic, length, difficulty and confidence. Selection on agreement can bias the comparison. A supplied answer cannot demonstrate spontaneous agreement.

The primary population is the set of histories for which this model naturally produced the same correct response. The broader fixed-text experiment answers what happens when we impose an identical suffix.

### 3.3 Where each measurement comes from

| Copy of the transcript | Added material | Measured quantity |
|---|---|---|
| Shared answer only | None | Answer distributions, residual state just before the first answer token and at the last visible answer token after it is processed |
| Concept geometry | A neutral carrier ending at one concept, such as "The word under consideration is painter" | Residual vector at the concept's last token, before any generated association |
| Directed associations | A brief request for the first associated word for one cue, without a candidate list | Probabilities of prespecified word starts, plus a separate free-response audit |
| Behavioral validation | A new grouping or matching problem with unseen vocabulary | Actual generated selection, counterbalanced for option order |
| Specificity checks | Fresh factual and unrelated format-control questions | Accuracy, fluency, answer length and invalid-response rate |

Always branch from the identical point immediately after the common answer and its turn boundary. Never append a series of probes to a single chat. Replaying the same complete prefix with a fresh cache must reproduce the same scores within numerical tolerance. Removing the differing histories and replaying just the common suffix must erase the effect. If either check fails, resolve the measurement problem before drawing scientific conclusions.

## 4. Direction I. Measuring a change in the network

### 4.1 Decide what counts as unrelated before seeing a result

Construct two independent banks of ordinary, concrete English concepts. The measurement bank contains, initially, eight sets of four words, giving $m=32$ nodes. The validation bank contains new words, new item families and different contexts of use. Keep a second measurement panel for replication. Hand-author the panels independently of the evaluation norms. In each panel, use the same nodes in every condition. Require unambiguous tokenization at the actual response boundary and avoid rare senses, strong affect, near synonyms, morphological overlaps and homographs where possible.

Use blind ratings of topic relatedness, shared lemmas and a fixed lexical similarity screen to designate distant, intermediate and close probes. Require every word in the primary network and choice bank to pass the distant screen for both histories and the anchor. Replace conflicting topics before the data split so the common node set never changes. Set cutoffs on development material. Have the two independently prompted local LLM raters assess each relation and adjudicate disagreements before examining model outputs. Keep direct topic associates as a positive control in a separate panel. Report the continuous relationship between proximity to history and effect size. "Distant" means low measured relatedness under these screens. No finite screen rules out every semantic connection.

### 4.2 Directed cue-to-response associations

For history and shared answer $c$, cue $i$ and candidate $j$, define $p_{ij}(c)$ as the probability that the next generated token is the registered start of word $j$ in a one-word association task. Use distinct single-token forms, summing over disjoint, prespecified capitalization or spacing variants when necessary. Candidates are scored from the same output distribution and never displayed to the model. For $i\ne j$, define

$$
L_{ij}(c)=\log p_{ij}(c),\qquad
M_i(c)=\sum_{k\ne i}p_{ik}(c),\qquad
P_{ij}(c)=\frac{p_{ij}(c)}{M_i(c)}.
$$

Use natural logarithms and numerically stable log probabilities. Exclude self-edges consistently. $P$ is a directed weighted graph conditional on the panel. Report the captured mass $M_i$, self-repetition and out-of-panel responses. A high conditional edge can have negligible absolute probability.

**Measurement check.** A token can begin a longer word. On a stratified subset, score the full word and its allowed termination, and collect unrestricted one-word completions. Compare direction, ranks, completion validity and probability mass with the token measure [22]. Freeze minimum coverage and agreement on development data. If the approximation fails, promote complete-word scoring before locking the study or describe the endpoint solely as a token preference. Never present token probabilities as observed human-style free associations.

**Remove generic accessibility.** A history might raise the probability of "brush" for every cue. For each graph, fit an additive model over all allowed edges,

$$
L_{ij}(c)=\mu(c)+a_i(c)+b_j(c)+R_{ij}(c),
\qquad \sum_i a_i=\sum_j b_j=0.
$$

Use least squares on the off-diagonal entries. $R$ is the signed cue-by-response interaction. The main effects absorb a common shift, a cue-specific offset across all candidates, and a general boost to one response word. Cue-specific temperature changes can survive this adjustment. Repeat after matching row dispersion and on the rank ordering within each row. Show $P$ for interpretation and use $R$ for the primary network test.

### 4.3 A four-word comparison with a psychological interpretation

Consider an illustrative set. Actual words must pass the tokenization and ambiguity checks.

| | Occupation | Tool |
|---|---|---|
| Painting | $a$ painter | $d$ brush |
| Carpentry | $b$ carpenter | $c$ saw |

Painter and carpenter belong to the category of tradespeople. Painter and brush belong to the same activity. Call the first link *taxonomic* and the second *thematic* [4]. For any edge matrix $W$, write $S_{ij}=(W_{ij}+W_{ji})/2$. Define the contrast for quartet $u$ as

$$
q_u(W)=\frac{S_{ab}+S_{cd}-S_{ad}-S_{bc}}{2},
\qquad Q(W)=\frac{1}{U}\sum_{u=1}^{U} q_u(W).
$$

Each word occurs equally often as cue and response on both sides. Thus $q_u(L)=q_u(R)$ exactly for additive cue and target effects. For log probabilities, $\exp(q_u)$ is the ratio of the geometric means of the four directed same-kind probabilities and the four directed same-event probabilities. A positive change indicates a relative shift toward same-kind links. No assumption that the model prefers either kind of link at baseline is required.

Use crossed sets beyond occupations and tools, such as animals and habitats or performers and instruments, after screening for ambiguous dual relations. Average equally over families. Report the entire vector of quartet scores as well as $Q$. A null average can conceal opposing changes. **The full network is the primary object.** The kind-versus-event comparison is a theoretically interpretable coordinate that can succeed or fail independently.

### 4.4 Layer-specific geometry

For each concept $i$, take the residual stream after transformer block $\ell$ at the same concept position, denoted $h_i^\ell(c)$. Collect the input embedding and blocks nearest 25%, 50%, 75% and 100% depth. Use the 75% block for the prespecified geometry test as a late representation before the final output layer. The input lookup before contextual processing is a negative control and should be identical for an aligned token. Inspect the remaining layers with simultaneous uncertainty bands. Repeat with a second neutral carrier and with a common token immediately following the cue to check sensitivity to token identity and position.

For each history, compute the squared Euclidean distance matrix and a scale-normalized affinity,

$$
D^\ell_{ij}(c)=\lVert h_i^\ell(c)-h_j^\ell(c)\rVert_2^2,
\qquad
G^\ell_{ij}(c)=-\frac{D^\ell_{ij}(c)}
{\frac{2}{m(m-1)}\sum_{u<v}D^\ell_{uv}(c)}.
$$

Higher $G$ means closer concepts. A common translation, orthogonal rotation or uniform change of scale cannot change this matrix. Report the discarded scale and the norm of the shift in the concept centroid. A large centroid shift alongside stable $G$ would be strong evidence for a generic context signal. As checks, use cosine distance after centering on the within-history concept mean and cosine after centering on an independently estimated neutral mean [23]. Do not infer cross-model alignment from raw coordinates.

Apply the same quartet operator to $G^\ell$. Compare the *changes* in geometry and associations, following representational similarity analysis [24,25]. For example, compare the upper triangle of $G^\ell(A_1)-G^\ell(B_1)$ with the symmetrized $R(A_2)-R(B_2)$, then exchange writing passes and average. Use Spearman correlation with average ranks for ties. Flag a constant difference matrix as uninformative, report its frequency and include a sensitivity analysis assigning it zero correspondence. A correlation between two static semantic maps would largely reflect the ordinary meanings of the words.

### 4.5 Primary test of reproducible change

**H1.** On distant concepts, independent versions of the same topical contrast change the same cue-response relationships in the same direction. The competing account predicts that apparent differences are no larger or more consistent than those between versions of one topic.

Let $g(c)$ be the vector of the $E=m(m-1)$ off-diagonal entries of $R(c)$. Within block $b$, form $\delta_{br}=g(A_r)-g(B_r)$ for writing pass $r=1,2$. The primary statistic is

$$
T_b=\frac{\delta_{b1}^{\mathsf{T}}\delta_{b2}}{E}.
$$

Equivalently, for $d(X,Y)=\lVert g(X)-g(Y)\rVert_2^2/E$,

$$
T_b=\tfrac{1}{2}\{d(A_1,B_2)+d(B_1,A_2)-d(A_1,A_2)-d(B_1,B_2)\}.
$$

This compares across-topic separation with within-topic variability, without treating repeated deterministic runs as replicates. If the two contrasts equal a common signal plus independent, mean-zero errors, the expected value is the mean squared signal [26]. Shared author or template artifacts violate that interpretation. Cross authors, rephrase probes and retain negative estimates. Compute the mean first within each topic pair, then across independent pairs.

**Guard against a tail effect.** Repeat $T_b$ with nonnegative edge weights proportional to the corresponding neutral association probabilities estimated before testing and normalized to sum to one. Use the resulting weighted inner product without a second division by $E$. Contrast this with the unweighted result and with rankings among common associates. If only extremely unlikely words carry the signal, limit the conclusion accordingly.

**Topic retrieval control.** For each anchor, compare the cosine similarity of the two same-topic answer states across writing passes with that of crossed topics, without using the concept probes. Also report how often an answer state selects the matching topic from the two candidates in the other pass. Successful retrieval with negligible $T_b$ distinguishes topic information from relational change.

**H1g.** The change in $G$ at the prespecified layer tracks the change in $R$ across writing passes. Require positive correspondence beyond a matched node-label permutation that preserves word-frequency strata and moves rows and columns together. Also report the analogue of $T_b$ for $G$ using unique unordered edges. H1 without H1g supports a change in output associations with an unresolved internal geometry. H1g without behavior warrants only a representational claim.

**Specificity checks.** Compare coherent histories with matched lists of their content words, neutral exchanges of the same length, and histories with a common final neutral turn. Add an explicit near-topic cue as a positive control. If lists reproduce the effect, lexical priming is sufficient for this design. If the effect vanishes after the common turn, characterize a short-lived influence. If positive controls fail, a null on distant items is inconclusive.

### 4.6 How to compare and draw the networks

Use complementary measures on aligned nodes [27]. Keep the full weighted matrices for inference.

| Quantity | Definition or calculation | Scientific use |
|---|---|---|
| Distribution change | Mean over cues of $\mathrm{JS}(P_i^A,P_i^B)$, where $\mathrm{JS}(p,q)=[\mathrm{KL}(p\Vert m_0)+\mathrm{KL}(q\Vert m_0)]/2$ and $m_0=(p+q)/2$ | Size of the raw redistribution, including general word accessibility |
| Node displacement | Root mean square change of the outgoing row of $R$ for each cue | Which cues change partners, after adjusting for general accessibility? |
| Neighborhood retention | Mean Jaccard overlap of each node's top $k$ neighbors, comparing between-topic and within-topic pairs at $k=3,5,8$ | Do changes affect the strongest links or only weak edges? |
| Relation mixing | $Q$ and the fraction of total edge mass going to independently annotated same-kind and same-event partners | Does the change have an interpretable direction? |
| Global organization | Symmetrize $P$ to $W=(P+P^{\mathsf{T}})/2$. Compare the first five nontrivial eigenvalues of $I-D_W^{-1/2}WD_W^{-1/2}$ in Euclidean norm, where $D_W$ contains row sums of $W$. | Does large-scale organization change even when local links move? Different networks can share a spectrum. |

Every row of $P$ sums to one. Out-strength therefore cannot diagnose a change. Avoid interpreting independent force-layout movements, threshold-dependent communities or attention magnitudes as evidence. Use the signed difference matrix to show what strengthened and what weakened.

## 5. Direction II. Predicting new choices and following the conversation

### 5.1 Can an association profile predict behavior on new material?

**H2.** A history that increases the relative strength of same-kind links will also increase same-kind choices in new situations. The graph must improve prediction beyond what can be read from the topic, wording and answer. This derives a directional hypothesis from the cross-task structure in Mirman and Graziano [4]. Their study concerns differences among people. It does not show that a short conversation changes this preference within a model.

Use a different set of concepts and a different response format. For example, a curator must put one object beside a bicycle. The alternatives are a scooter and a helmet. One shares a category and the other shares an activity. Ask for the selected object, without naming either relation. Pretest item clarity and avoid tasks in which one choice is objectively correct. Include several settings, such as grouping exhibits, selecting an illustration and pairing objects in a story. Exclude any item whose intended distinction is rejected after blinded LLM adjudication.

For every history, generate each decision with the two options in both orders on separate copies. Score the complete generated choice $+1$ for kind, $-1$ for event, and $0$ for invalid or unresolved. Average the two orders and then the items to obtain $Y(c)$. Report reversals, invalids, ties and a valid-only sensitivity analysis. An invalid response is not evidence of indifference. Check an open-ended grouping task on a blinded subset to detect dependence on displayed options. Do not substitute first-token label scores for generated choices [22].

**Prediction test.** For a quantity $Z$, let $\Delta_r Z=Z(A_r)-Z(B_r)$. From writing pass 1 predict $\Delta_2Y$, then reverse the passes. Fit all transformations and coefficients on separate development topics. Final topic pairs, behavioral items and wording families remain untouched. Crossing the writing passes reduces the chance that a single phrase explains both measurements.

| Predictor | Information available before the new choice |
|---|---|
| Zero-change benchmark | Assumes that identical answers imply no difference in subsequent decisions |
| $f_0$, strongest simple benchmark | Development-selected model using history length and style, lexical similarity to relation exemplars, a pooled history embedding, answer confidence and entropy, and a scalar projection at the common answer |
| $f_1$, prespecified test | The same features plus the single graph contrast $\Delta_r Q(R)$ with a nonnegative coefficient |
| $f_2$, secondary | Adds $\Delta_r Q(G^\ell)$ and a small number of network coordinates learned exclusively from development contrasts. Compare against the same number of coordinates from the answer state alone. |

Keep a separate **answer-only** forecast. Estimate a unit vector $v^\ell$ from the difference in mean answer-token states between controlled kind and event histories on disjoint calibration material, then apply $(v^\ell)^{\mathsf{T}}(h^\ell_{\mathrm{ans}}-\mu^\ell_0)$ to ordinary histories. Here $\mu^\ell_0$ is the neutral calibration mean. Compare against a general topic direction, a role-versus-assistant contrast estimated on separate prompts [15,16] and norm-matched random directions. These are local baselines, not assumed replicas of published coordinates. This forecast tests how much can be known before probing any concept.

Use signed A-minus-B feature differences and low-capacity regularized linear predictors for both nested models. Limit high-dimensional features to a small rank learned on development topics, with tuning by held-out topic pair. A candidate baseline may use all features available before the probe, including the anchor logit vector compressed under the same rule. For each held-out block, average over both prediction directions,

$$
B_b=\tfrac{1}{2}\sum_{r=1}^{2}
\left[(\Delta_{3-r}Y-\widehat f_{0,r})^2-
      (\Delta_{3-r}Y-\widehat f_{1,r})^2\right].
$$

Here $\widehat f_{j,r}$ denotes model $j$'s forecast from pass $r$. A positive mean $B_b$ favors the graph. Require improvement over the zero-change benchmark as well. Report absolute prediction error, calibration, the signed association between measured and predicted changes, and performance by domain. Compare with a control using only response-word main effects. If the graph only decodes the earlier topic, if the direction reverses, or if held-out performance does not improve, the proposed behavioral interpretation is unsupported. Success of $f_2$ alone motivates a new confirmatory study.

**Controlled replication.** Compare the two versions of each same-topic, same-entity conversation in Section 3.1. Predeclare $Q_{\rm kind}>Q_{\rm event}$ and $Y_{\rm kind}>Y_{\rm event}$. Require the contrast to exceed the order-only control. Check whether a simple list of entities reproduces it. A successful controlled replication gives meaning to the coordinate. It cannot rescue a failed prediction on ordinary topics.

### 5.2 Does the state change gradually, or does the latest turn dominate?

**H3.** Previous turns contribute to the current association profile with gradually declining influence. A graded history model should predict new trajectories better than the current turn, accumulated counts, a discrete switch or a persistent two-state model. Continuous coordinates alone do not establish gradual dynamics.

Use controlled relations to identify a signed input $u_t$ per exchange, with $+1$ for same-kind emphasis, $-1$ for same-event emphasis and $0$ for neutral material. At every checkpoint, branch a copy of the conversation, ask a common factual anchor, and measure $Q(R)$, $Q(G^\ell)$ and $Y$. Continue the original unprobed conversation. This avoids a sequence in which the repeated anchor itself trains a response pattern.

| Conversation schedule | Question it answers |
|---|---|
| Four exchanges of one type followed by four of the other, in both directions | Does the response jump, lag behind the switch or fail to reverse? |
| Two of each type in opposite orders, followed by the identical neutral exchange | With counts, final exchange and length matched, does earlier order still matter? |
| Alternating types versus blocked types with the same counts and last type | Does exposure history help beyond the last nonneutral exchange? |
| One to four exposures followed by one, two or four neutral exchanges | Does a stronger history persist longer, decay, or disappear immediately? |
| Neutral throughout, and full restart with only the common suffix | How much drift is produced by length alone, and does removing history eliminate the difference? |

Use self-contained exchanges that remain coherent when permuted. Match the last exchange verbatim in the order comparisons. Balance absolute token position using length-matched schedules. Include a comparison matched on the last two turns. For natural-answer trajectories, use a fixed set of complete matched trajectories across checkpoints. Also show all trajectories with the canonical anchor supplied to expose selection effects.

Fit this simple candidate, inspired by temporal-context models [6], on development sequences,

$$
z_0=0,\qquad z_t=\rho z_{t-1}+(1-\rho)u_t,\qquad
\widehat Q_t=\alpha+\beta z_t,\qquad 0\leq\rho<1.
$$

The special case $\rho=0$ uses only the latest exchange. For $0<\rho<1$, the predicted neutral half-life is $\log(1/2)/\log\rho$ exchanges. Estimate a separate observation equation for $Y$. Compare against the neutral length trend, last nonneutral turn, equal weighting of all turns, a last-two-turn model, a single change point, and a two-state hidden Markov model with history-dependent transition probabilities. Include a token-distance decay version to distinguish turns from sheer distance. Use the same observations and forecast horizon. No model may see the next measured profile before predicting it.

Evaluate one-step prediction error and whole held-out schedules. Plot individual trajectories and the frequency of abrupt jumps. Gradual averages may come from different runs switching sharply at different times. Require both a gain over the best discrete or recency competitor and evidence of intermediate values within individual sequences beyond paraphrase variability. If the models are tied within the prespecified tolerance, report that the available resolution cannot distinguish them. Claim only graded *observed dependence on history* even when the continuous model wins.

**Transfer back to ordinary conversation.** Learn reference profiles $g_A^{\ast},g_B^{\ast}$ from separate single-topic scripts for each pair. For held-out mixtures, let

$$
s_t=\frac{(g_t-g_B^{\ast})^{\mathsf{T}}(g_A^{\ast}-g_B^{\ast})}
{\lVert g_A^{\ast}-g_B^{\ast}\rVert_2^2}.
$$

This projection places the two reference profiles at 1 and 0 without forcing intermediate observations onto the line. Report excursions outside that interval, distance orthogonal to the line, and the number of reference pairs too close to separate under a development-defined threshold. Test the previously fixed dynamics against new topic-switch schedules. Show unprojected distances for every pair. A continuous fit only in the controlled setting establishes a narrower result.

The frozen transformer receives different visible prefixes at each checkpoint. Earlier text remains available for direct attention. Trajectories are indexed by conversation history and give no evidence of memory after an identical full transcript is reset.

## 6. Direction III. Can the shared answer transmit the change?

**H4, conditional on reliable controlled transfer.** If the common answer carries information used in later choices, transferring a small subset of its internal representations from the opposite history should shift the recipient toward the donor. The alternative is that the later probe reads earlier text directly or that information is distributed across other sites.

Choose one small layer window and a fixed number of answer positions from discovery data only. Match donors and recipients on topic, question, answer tokens, positions and chat formatting. Exchange only the cached keys and values of the shared visible answer at the selected layers when scoring a later probe. Keep the recipient's earlier transcript and its other cache entries fixed. The probe runs anew. This is a specific hybrid computation, not a claim about a unique natural route.

For kind history $K$, event history $E$ and generated choice score $Y$, measure

$$
C=\tfrac{1}{2}\{Y(E\leftarrow K)-Y(E)+Y(K)-Y(K\leftarrow E)\}.
$$

The arrow points from donor to recipient. Report both terms separately, raw changes in $Q$ and $Y$, and performance on independent factual questions. A ratio to the unmodified contrast is secondary and undefined for a near-zero denominator. The original answer has already been supplied to the intervention. Its preservation is guaranteed by design and is not a successful capability check.

- Establish self-patch equivalence, then compare with same-condition donors, random layers and positions at the same budget, and perturbations matched for activation norm. Test a neighboring neutral token as a location control.
- Compare the answer patch with a history-access manipulation on a matched subset. Restrict later access to the earlier exchanges while retaining the common suffix, and contrast this with removing the answer contribution. Both can distort the input distribution. Include matched-size controls and measure collateral damage.
- If transfer is selective, test key-only, value-only and joint replacement. With scores $Y_{00},Y_{10},Y_{01},Y_{11}$, report $Y_{11}-Y_{10}-Y_{01}+Y_{00}$ as the interaction. A key change may redistribute attention to other positions. Value changes can propagate nonlinearly. Neither alone measures an entire circuit.
- A positive effect supports sufficiency of those cached entries under the tested intervention. A null bounds that route and leaves direct access to the earlier text open. If control patches perform as well or factual accuracy deteriorates beyond the registered margin, withhold the mechanistic claim.

This preserves the collaborator's message-versus-routing question at a scale that can be tested with forward passes. Full receiver-specific path decomposition belongs in a subsequent study.

## 7. Automated reference

Use independent local language models to rate stimulus distance, check the intended kind and event relations, and audit generated choices. Preserve blinding to the primary model measurements, permutations of label order, model versions, agreement and adjudicated decisions. Treat the reviewers' semantic judgments as fallible. Use independent model replication on the same words and an additional vocabulary panel to test the scope of the result. The human psychology literature motivates the direction of the contrast. This study provides no human observations.

## 8. Experimental scale, uncertainty and stopping rules

### 8.1 Proposed allocation

These are planning values for the later computational protocol. Revise them using development evidence only.

| Stage | Initial allocation | Decision |
|---|---|---|
| Measurement pilot | 4 topic pairs, a small cue panel, near and distant controls, and one controlled relation contrast | Check token and position alignment, exact-answer retention, stable measurement and device feasibility |
| Development | 16 new topic pairs, independent controlled scripts and separate choice items | Estimate variability, set thresholds, select baselines, train predictors and lock all exclusions |
| Ordinary-history confirmation | 32 new topic pairs, 2 anchor blocks per pair, 4 histories per block, 32 network nodes and 12 choice items in both orders per history | Test H1, H2 and H1g once on frozen material |
| Controlled dynamics | Start with 12 new scenario families, both directions and matched schedules | Estimate the precision of trajectory comparisons. Increase independent families if necessary before locking a confirmatory H3 |
| Replication and intervention | A second concept panel and model run separately. A small, independently held-out set of controlled histories for H4 | Test robustness and assess the optional causal route without using the final set to discover sites |

Keep entire topic families, conversation templates, factual question families and behavioral item families in one split. The fixed network panel is intentionally reused as a measuring instrument. The second panel tests whether the instrument generalizes. Separate ordinary and controlled results throughout. Group linked topics and source texts together. Balance authors across conditions and assess sensitivity by leaving each author out in turn.

**Power.** Let $\sigma$ be the development standard deviation of an independent topic-pair statistic and $\delta$ its smallest interesting change. A first approximation for 80% power with a two-sided 5% test is

$$
n_{\rm pairs}\simeq
\left(\frac{(1.96+0.84)\sigma}{\delta}\right)^2.
$$

At 32 independent pairs this corresponds to about 0.50 standard deviations before losses or small-sample corrections. Treat 32 as a target for analyzable pairs. Set the number of scripts before confirmation using the estimated retention rate and publish all exclusions. Use the larger requirement from H1 and H2, inflate for complete-block attrition, and check power for the actual clustered design in the later protocol. More cues improve the measurement within a pair. They cannot replace independent topics. If the required sample is infeasible, state the detectable effect and narrow the claim.

### 8.2 How a claim earns support

- **Primary unit.** Average blocks within each pair and give each pair equal weight. Use a paired cluster bootstrap over topic pairs for 95% intervals. Retain all dependent edges, layers, paraphrases, answer variants and generations within each draw. Use a separate crossed resampling of item families and topics for generalization to both [25]. For H3 and H4 resample whole scenario families. Never count the 992 directed edges of a 32-node graph as 992 independent observations.
- **Null checks.** For H1 break the correspondence of the second writing pass by swapping its A and B labels within an entire pair, leaving the first pass fixed. Evaluate the null only where the proposed exchangeability is defensible. Swapping both passes together leaves $T_b$ unchanged. For H1g preserve graph dependence under joint node permutations. Retain a neutral-versus-neutral comparison through the full measurement process.
- **Multiplicity.** Use fixed-sequence testing in the order H1, H2, H1g, each requiring a positive lower endpoint of the two-sided 95% interval. Stop confirmatory claims at the first failure and show subsequent estimates descriptively. Treat H3 and H4 as secondary unless separately powered and registered on new families. Freeze the strongest trajectory competitor on development data. Report all competitors. Use simultaneous bands for layer curves and control the false discovery rate for any individual edge claims.
- **Meaningful size.** Proposed starting margins are 0.05 natural-log units of reproducible root-mean-square interaction change, corresponding to $T=0.0025$ under the independent-error model, and a 5% reduction in held-out squared prediction error relative to $f_0$. The first is roughly a 5% multiplicative change in adjusted relative scores. The second asks whether collecting the graph adds practical predictive value. Validate both margins against measurement resolution and scientific utility before locking. Report signed $T$ even if negative and absolute errors even if the baseline error is too small for ratios.
- **Absence versus uncertainty.** A narrow upper confidence bound below the practical margin rules out effects of that size under this protocol. An interval spanning both zero and a useful effect is inconclusive. An effect above zero but below the margin is detectable and small. Do not select a different layer, model or threshold after seeing a disappointing result.
- **Pilot gates.** Aim for at least 80% complete naturally matched blocks, at least 90% interpretable choice responses, a reliable positive control on direct associates, and a reset discrepancy below the measured numerical tolerance. If retention is low, simplify anchors on development data and restart calibration. If sparse panel coverage undermines the word audit, use full completions or redesign the panel before confirmation. If the direct-association assay is sound but the hypothesized distant effect is absent, report that outcome.

## 9. A feasible study on one 32 GB RTX 5000 Ada

Use the **NVIDIA RTX 5000 Ada Generation, 32 GB, connected over Thunderbolt** for all scientific computation. This includes model inference, embedding extraction, graph construction, matrix and spectral operations, prediction, resampling, uncertainty estimates and figure coordinates. Exclude CPU numerical analysis, CPU offload, CPU fallback and CPU performance comparisons. The host handles orchestration, text and file input/output, and presentation of completed results.

1. **Instrument with Qwen2.5-1.5B-Instruct, confirm on Qwen2.5-7B-Instruct** [28,29]. Keep both frozen and run one at a time. The primary result belongs to the 7B model. Retain a locked 1.5B replication on data unseen during its pilot. This tests scale within one family. Cross-architecture generalization would require another family.
2. **Budget for the actual device.** At 7.61 billion parameters, two bytes per weight imply about 15.2 GB of raw weights before cache, activations, workspaces and allocator overhead. Treat this as a lower bound. Start with short histories, one prefix at a time and small groups of independent probes. Keep active prefixes and selected states on the GPU. Avoid repeated transmission of full activations across Thunderbolt. Use higher precision for reductions and sensitive distances. Verify numerical stability on the same GPU.
3. **Estimate the burden honestly.** The nominal 32-pair design contains 256 history endpoints before allowing for attrition. With two distinct 32-concept measurements and 12 choices in two orders, that is $256(32+32+24)=22{,}528$ probe continuations, plus anchors, audits, controls, dynamics and replication. All candidate start probabilities for one cue come from the same distribution. These counts are neither independent observations nor estimates of elapsed time.
4. **Make the later pilot decide feasibility.** Record peak device memory, usable context length, time per complete matched block, agreement rate and storage per reduced graph. If memory is tight, reduce simultaneous probes, split layer reads or process matrices in tiles on the same GPU. If the core model still cannot fit, document the limitation and redesign before confirmation. Drop the optional causal study before reducing the independent sample merely to preserve elaborate figures.

**Reproducibility.** Record exact model and tokenizer revisions, official download URLs, data release and usage terms, chat templates, script authorship, hashes, exclusions, anchor agreements, analysis settings, random seeds, layer conventions and GPU precision. The automated protocol uses no external human norms.

Use the existing **main** branch only. Make compact commits at meaningful milestones. Later releases should include the scientific and computational plans, permitted stimuli, LaTeX sources, compiled paper PDFs, figures, small aggregate matrices and key results with uncertainty. Keep model weights, raw activation dumps, cache tensors, bulk generations and temporary build files out of Git. Provide retrieval and reconstruction instructions for omitted materials. This document is the sole deliverable at the planning stage.

## 10. Figures and the conclusions they can support

| Figure | Composition | Inference the reader should be able to check |
|---|---|---|
| 1. Two conversations, one answer | Parallel short histories, aligned anchor tokens and probability traces, followed by the independent probe types. Include attempted and retained counts. | Did the answer actually match? How much distributional difference remained? |
| 2. The same words in two networks | Place the same labeled nodes at coordinates computed once from a neutral graph. Show $A$, $B$ and signed $A-B$ side by side, plus the full difference heatmap in the same node order. Highlight one prespecified four-word comparison. | Did links change partners, or did a response become popular everywhere? |
| 3. Reliability and geometry by depth | Topic-pair estimates of $T$, within-versus-between distances, centroid displacement, and cross-pass geometry-to-association correspondence by layer with simultaneous bands. | Does a relative change survive paraphrases, centering and layer choice? |
| 4. Decisions on unseen material | Predicted versus observed signed choice changes, a zero line and identity line, plus paired errors for the simple, graph and answer-only models. Distinguish ordinary and controlled histories. | Is the network useful on a different task? |
| 5. Does history fade or switch? | Individual trajectories, a population band, the best smooth and discrete forecasts, matched endings, and forecast error on unseen schedules. Add the patch-versus-sham comparison only if tested. | Can gradual change be distinguished from recency or averaging abrupt switches? |

For the network figure, fix the example by topic and anchor before confirmation. Use the union of a fixed edge budget per condition for display, arrows for direction and one width scale. Use blue and orange with solid and dashed lines for gains and losses. Include a sensitivity view at another density. Never infer a result from the displayed subset. If page space is tight, combine Figures 1 and 2 and retain the complete numeric comparison.

### Decision table for writing the paper

| Observed pattern | Defensible conclusion |
|---|---|
| Earlier topic is decodable, but $T$ is tightly bounded near zero | The model retains contextual information without appreciable relational reorganization on the measured panel. |
| Raw links change but the adjusted interaction does not | A general shift in word accessibility explains the apparent network change. |
| H1 passes, H2 fails | The association pattern is reproducible. Its usefulness for predicting new decisions remains unestablished. |
| Only controlled histories transfer | The result concerns demonstrated relational structure or task induction. Generalization to ordinary conversation remains open. |
| H1 and H2 pass, H1g fails | Behaviorally useful association change is present. The proposed embedding geometry does not explain it. |
| H1, H2 and H1g pass, but recent turns suffice | The effect is behaviorally relevant and short-lived. A graded history model is unnecessary. |
| The core tests and the prospective dynamics test pass | The evidence supports a graded, context-dependent associative state under matched answers, within the tested models and tasks. |
| A selective intervention also transfers the effect | The tested answer-site representation can carry part of the influence under that intervention. Other pathways remain possible. |

The minimum useful paper pairs an honest comparison of matched and supplied answers with a reliable network test, an independent behavioral test and a quantified account of alternative explanations. The strongest scientific outcome is a clear boundary between remembering the topic, changing concept relationships and changing what the model does next.

## 11. References and research materials

### Psychology, memory and association norms

1. Mischel, W., and Shoda, Y. (1995). [A cognitive-affective system theory of personality: Reconceptualizing situations, dispositions, dynamics, and invariance in personality structure](https://doi.org/10.1037/0033-295X.102.2.246). *Psychological Review*, 102, 246-268.
2. Fleeson, W. (2001). [Toward a structure- and process-integrated view of personality: Traits as density distributions of states](https://doi.org/10.1037/0022-3514.80.6.1011). *Journal of Personality and Social Psychology*, 80, 1011-1027.
3. Barsalou, L. W. (1982). [Context-independent and context-dependent information in concepts](https://doi.org/10.3758/BF03197629). *Memory & Cognition*, 10, 82-93.
4. Mirman, D., and Graziano, K. M. (2012). [Individual differences in the strength of taxonomic versus thematic relations](https://doi.org/10.1037/a0026451). *Journal of Experimental Psychology: General*, 141, 601-609.
5. Playfoot, D., and Burysek, O. (2025). [Word association task responses prime associations in subsequent trials](https://doi.org/10.1177/17470218241239321). *Quarterly Journal of Experimental Psychology*, 78, 566-574.
6. Howard, M. W., and Kahana, M. J. (2002). [A distributed representation of temporal context](https://doi.org/10.1006/jmps.2001.1388). *Journal of Mathematical Psychology*, 46, 269-299.
7. De Deyne, S., Navarro, D. J., Perfors, A., Brysbaert, M., and Storms, G. (2019). [The "Small World of Words" English word association norms for over 12,000 cue words](https://doi.org/10.3758/s13428-018-1115-7). *Behavior Research Methods*, 51, 987-1006. [Official data releases and terms](https://smallworldofwords.org/en/project/research).

### Model associations, contextual influences and persona

8. Abramski, K., Improta, R., Rossetti, G., and Stella, M. (2025). [The "LLM World of Words" English free association norms generated by large language models](https://doi.org/10.1038/s41597-025-05156-9). *Scientific Data*, 12, 803.
9. Siew, C. S. Q. (2026). [A network analytic comparison of word associations generated by humans and large language models](https://doi.org/10.1177/17470218261487165). *Quarterly Journal of Experimental Psychology*, online first.
10. Xiang, C., Liu, C., De Deyne, S., and Frermann, L. (2025). [Comparing moral values in Western English-speaking societies and LLMs with word associations](https://aclanthology.org/2025.acl-long.177/). *ACL*.
11. Misra, K., Ettinger, A., and Rayz, J. (2020). [Exploring BERT's sensitivity to lexical cues using tests from semantic priming](https://aclanthology.org/2020.findings-emnlp.415/). *Findings of EMNLP*.
12. Abram, M. (2026). [Emergent inference-time semantic contamination via in-context priming](https://arxiv.org/abs/2604.04043). Preprint, arXiv 2604.04043.
13. Hendel, R., Geva, M., and Globerson, A. (2023). [In-context learning creates task vectors](https://aclanthology.org/2023.findings-emnlp.624/). *Findings of EMNLP*.
14. Todd, E., et al. (2024). [Function vectors in large language models](https://arxiv.org/abs/2310.15213). *ICLR*.
15. Chen, R., Arditi, A., Sleight, H., Evans, O., and Lindsey, J. (2025). [Persona vectors: Monitoring and controlling character traits in language models](https://arxiv.org/abs/2507.21509). arXiv 2507.21509.
16. Lu, C., Gallagher, J., Michala, J., Fish, K., and Lindsey, J. (2026). [The Assistant Axis: Situating and stabilizing the default persona of language models](https://proceedings.mlr.press/v306/lu26g.html). *ICML*, PMLR 306.
17. Wani, F. A., et al. (2026). [Same answer, different representations: Hidden instability in VLMs](https://aclanthology.org/2026.emnlp-main.1803/). *EMNLP*.
18. Li, W., Wu, J., Chen, X., and Zheng, T. (2026). [Same answer, different future: Dissociating belief content and evidence weight in language models](https://arxiv.org/abs/2611.07913). Preprint, arXiv 2611.07913. [Revised abstract](https://www.alphaxiv.org/abs/2611.07913).

### Intervention, measurement and network comparison

19. Qin, G., Sun, C., Xie, Z., and Tian, X. (2026). [Tracing the persona circuit: How large language models encode and express character traits](https://proceedings.mlr.press/v306/qin26h.html). *ICML*, PMLR 306.
20. Dan, Y., et al. (2026). [A mechanistic interpretability perspective on personality in large language models](https://doi.org/10.1016/j.ipm.2026.104962). *Information Processing & Management*, 63, 104962.
21. Zhang, F., and Nanda, N. (2024). [Towards best practices of activation patching in language models: Metrics and methods](https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1f-Abstract-Conference.html). *ICLR*.
22. Wang, X., et al. (2024). ["My answer is C": First-token probabilities do not match text answers in instruction-tuned language models](https://aclanthology.org/2024.findings-acl.441/). *Findings of ACL*.
23. Ethayarajh, K. (2019). [How contextual are contextualized word representations? Comparing the geometry of BERT, ELMo, and GPT-2 embeddings](https://aclanthology.org/D19-1006/). *EMNLP-IJCNLP*.
24. Kriegeskorte, N., Mur, M., and Bandettini, P. A. (2008). [Representational similarity analysis: Connecting the branches of systems neuroscience](https://doi.org/10.3389/neuro.06.004.2008). *Frontiers in Systems Neuroscience*, 2, 4.
25. Schutt, H. H., Kipnis, A. D., Diedrichsen, J., and Kriegeskorte, N. (2023). [Statistical inference on representational geometries](https://doi.org/10.7554/eLife.82566). *eLife*, 12, e82566.
26. Walther, A., et al. (2016). [Reliability of dissimilarity measures for multi-voxel pattern analysis](https://doi.org/10.1016/j.neuroimage.2015.12.012). *NeuroImage*, 137, 188-200.
27. Tantardini, M., Ieva, F., Tajoli, L., and Piccardi, C. (2019). [Comparing methods for comparing networks](https://doi.org/10.1038/s41598-019-53708-y). *Scientific Reports*, 9, 17557.

### Model sources

28. Qwen Team. [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Official model card, tokenizer and weights for the pilot and locked small-model comparison.
29. Qwen Team. [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct). Official model card, tokenizer and weights for the primary study.
