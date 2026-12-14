# Phase 3 research plan

Starting point is the verified Phase 2 release f26314a. The objects of inference are conditional distributions of a model's responses to a probe after a visible conversation and a fixed answer. Human traits are outside the estimand. All perspectives below are implicit editorial decisions in dialogues. A new topic family, including both wordings, all directions and its anchors, is one sampling unit.

## Why change the instrument?

Independent reconstruction on the Ada found 186 of 1,536 Qwen unrestricted responses in the 32-word panel, all from chef, and zero of 1,536 for Phi. In E08, changing only the response menu changed the leader for key from piano to promise to door. Qwen picked the closer of two roster names 234/256 times, including just 4/64 correct outer-pair decisions. The nearest-name rule achieved 75% against Qwen's 69.5%. Full-precision development scoring and independent cached branches had previously changed signs of tiny network estimates. Neither blind judge found a wholly distant setting. The new assay audits individual cues, answer surfaces, positions and denominators.

## Closest precedents and falsifiable contributions

| Precedent and result | Extension and alternative | Outcome that weakens the hypothesis |
|---|---|---|
| De Deyne et al. collected large English human cue–response norms. Abramski et al. sampled free-association norms from three LLMs and compared their networks. | Discover responses on development conversations only. Validate on different prompts and conversations, measure complete terminated probability, and compare exact, normalized, per-cue and shared lexicons. A frequent generic response or punctuation convention can give deceptively high coverage. | Little improvement over the old vocabulary on the same prompts, or divergent performance across cues, models or sampling temperatures. |
| Aitchison's compositional analysis studies ratios under closure. Directed network scores usually compare conditional shares. | Separate displacement of a fixed set of absolute word events, shared log ratios, mass captured and changes from new alternatives. Different entropy, leaders and communities can arise with exactly the same history. | Failure of within-intersection ratio invariance on a single underlying score array indicates a computational defect. Vanishing contextual effects on common log ratios undermines a content-change claim. |
| Chen et al. identified internal directions for prompted character traits. Li et al. showed that matched answers can precede different belief updates. | Learn an output-association direction after an identical factual answer. Cross unrelated topics, independent rewrites, reversed option positions and vocabulary. Compare lexical recency, semantic encodings, sentiment, hidden/token confidence and zero. | Cross-topic accuracy near chance, an unreliable behavioral manipulation, or no out-of-sample improvement over the competing baseline. |
| Schiekiera et al. compared free-association and forced-choice geometries to layerwise hidden similarity. Ou et al. preserve asymmetric proximities using source and target representations in directed graphs. | Predict context-dependent directed changes on unseen topics and cues with separate cue and target features and a regularized asymmetric map. Test the symmetric restriction directly. | No reduction of held-out error relative to symmetry and the neutral-network baseline, or apparent gains confined to the fitting cues. |
| Liu et al. demonstrated dependence on the position of information in an LLM's visible context. The Phase 2 ensemble forecast favored equal history. | Change the order while holding exchange counts, ending and token offset fixed. Compare learned lag weights with equal, last, exponential, power-law, nonlinear and switching forecasts. | A last-exchange or discrete forecast wins on independent ordinary families. Undistinguished kernels leave shape and half-life unresolved. |
| Mucha et al. related communities across network layers. Static association norms already show persistent clusters. | Measure reliability of residual contextual change, held-out reconstruction by a development subspace and random-subspace controls. | Reconstruction fails across wordings or performs no better than a neutral or random-subspace prediction. |
| Jones and Golonka measured distinct thematic and taxonomic priming. | Test independent concrete choices, freely generated advice and independently coded manipulation checks after three implicit decision priorities. | Failing a development or validation reliability threshold makes behavioral prediction descriptive. |

The three perspectives concern benefits to a group or one recipient, delayed or immediate benefit, and exploratory or conservative choice. They use distinct tradeoffs, can be realized within every topic and produce concrete actions that can be scored independently of association vocabulary. Opposite decisions share lexical content whenever feasible. Different rewrite vocabularies express similar decisions. The local models may use position, plan labels, topic or stock responses even if they answer a factual question identically.

## Mathematical target

For disjoint complete-response events let p denote absolute probabilities, M their sum in a vocabulary, and W=p/M. For V contained in U, all shared edges contract by M(V)/M(U); ranking among the old candidates stays fixed, but new competitors can overtake them. For a cue, the context difference in log W equals the difference in log p minus the difference in log M. All pairwise log ratios on a common support cancel that row term. Residual mass 1−M includes every unscored completion, including invalid and nonterminating events. Free sampling estimates separate components but never assigns each residual completion a word. A normalized distribution on named events plus one residual bin coarsens the true distribution. Its total variation is a lower bound on the full total variation; cancellation within the residual can be arbitrarily large. Use this limitation when interpreting any small observed difference.

## Primary literature

- De Deyne et al., *The “Small World of Words” English word association norms for over 12,000 cue words*. [Behavior Research Methods](https://doi.org/10.3758/s13428-018-1115-7)
- Abramski et al., *The “LLM World of Words” English free association norms generated by large language models*. [Scientific Data](https://www.nature.com/articles/s41597-025-05156-9)
- Aitchison, *The Statistical Analysis of Compositional Data*. [JRSS B](https://doi.org/10.1111/j.2517-6161.1982.tb01195.x)
- Chen et al., *Persona Vectors*. [Original paper](https://arxiv.org/abs/2507.21509)
- Li et al., *Same Answer, Different Future*. [Original paper](https://arxiv.org/abs/2611.07913)
- Schiekiera et al., *From Associations to Activations*. [ICML 2026](https://proceedings.mlr.press/v306/schiekiera26a.html)
- Ou et al., *Asymmetric Transitivity Preserving Graph Embedding*. [Original paper](https://zw-zhang.github.io/files/2016_KDD_HOPE.pdf)
- Liu et al., *Lost in the Middle*. [TACL](https://aclanthology.org/2024.tacl-1.9/)
- Mucha et al., *Community structure in time-dependent, multiscale, and multiplex networks*. [Science](https://doi.org/10.1126/science.1184819)
- Jones and Golonka, *Different influences on lexical priming for integrative, thematic, and taxonomic relations*. [Original experiment](https://doi.org/10.3389/fnhum.2012.00205)
