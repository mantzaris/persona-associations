"""Write the pre-acquisition protocol from completed development and power outputs."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
out=root/"results/ada_associations_v8"
read=lambda p:json.loads(p.read_text())
d=read(out/"design.json")
assert not (out/"opening.json").exists()
completed=read(out/"development.json")["models"]
parts=["""# Phase 8 prospective registration

## Status and unit

This protocol is fixed before collection of any candidate-family association outcomes. The registration commit and live origin/main equality are recorded by the separately executed opening gate. All Phase 6, Phase 7 and V000–V007 results are exploratory or developmental. A family, its two independently authored versions and its AB/BA pair travel together. Independent matched quartets supply the randomization and resampling units.

## Cohort and measurement

Use the first N candidate families in the frozen nested roster. The complete IDs and secondary panels are enumerated in `results/ada_associations_v8/design.json`. The pilot IDs V000–V007 never enter the cohort. Keep all assignments. Cross factual anchor, opening/closing order, source author and one of four eight-exchange suffixes. A quartet also shares its two ordered WordNet topic categories. AB and BA contain exactly the same tokens and exchanges within each wording, with identical starts, ends, lengths and probe offsets. Record natural native responses. An eligible family has the exact canonical factual answer and native termination in all four histories. H1 requires four eligible members per quartet. H2 uses every eligible member of each quartet with at least two eligible families. Include all four-member quartets regardless of eligibility in the supplied-answer sensitivity. Report differences in token length and observed named-mass matching within quartets. These continuous nuisance variables may still vary across independently rewritten families.

Use one shared 64-word instrument and the historical Qwen partition zero for both checkpoints. Wording 1 provides the 32 source concepts, wording 2 the 32 target concepts. Both named response and cue are restricted to their permitted set. Omit diagonals for both primary hypotheses. In the fixed full-network subset, extract those same cells before scoring. Remaining families are acquired using only the corresponding 32-by-32 menus. Complete native word probabilities use four case/spacing spellings and the assistant terminator. Preserve the other probability and its bins. Model inference is FP32 with TF32 disabled under the physical external Ada lock; numerical analysis is FP64.

## Training and anonymous observation

The graph uses the highest training cross-wording covariance plus 0.15 times within-wording variance for separate source and target selection. Training-standardized cells form a union of signed one-to-one matchings. Coefficients and per-axis scales are stored in the two frozen operator files. Select support and number of matchings on independent Phase 6 validation families by signed predictive cosine. Refit on all eligible Phase 6 families. For every randomized comparator permute source identities within nearest-neighbor quartets in training log neutral strength, log variance and reliability. Each null preserves signed in-degree, out-degree, strength and all per-layer weights for each standardized vertex. The new links remain entirely endpoint-disjoint and external. Target scaling is identical. Report movement and matching discrepancies; physical-unit effective weights may change under standardization. Average the individual predictive cosines of the 24 null maps. The competitive global baseline is selected from neutral concentration tangents, source/destination marginal bases and one, four or eight empirical PCs, each with its own validation-selected ridge penalty. Unrestricted word ridge and a separate reduced-rank ridge are benchmarks.

Each target contrast is multiplied by its independent, deterministic hidden sign. H1 uses the absolute cosine after removing the historical mean source and target directions by orthogonal projection on the corresponding side. H2 scores all methods against the unknown orientation before revealing the true sign for evaluation. Neither predictor nor its preprocessing sees the current target beyond the explicitly permitted comparison operation.

## Primary decisions

H1 identifies the correct independent rewrite among four candidates in the matched quartet. A candidate receives equal top-one credit among all scores within the model-specific tolerance of the row maximum. The statistic is total credit across independent complete quartets. Under exchangeability of target family labels conditional on the matched block, enumerate all 24 common target-label permutations per quartet. Convolve their discrete distributions exactly, using twelfths to represent fractional tie credit. Take the inclusive one-sided upper tail. Require at least 30% top-one accuracy and positive average correct-minus-distractor absolute cosine, in addition to corrected significance. Report mean reciprocal rank, top-two, matched excess, whole-quartet intervals, and the Fano lower bound.

H2 compares the sparse network's signed cosine against two competitors, averaged over eligible families within each quartet that has at least two. For each comparator, a quartet wins if its paired mean improvement exceeds the calibrated tolerance and loses if it is below the negative tolerance. The exact one-sided binomial sign test concerns the probability of a positive comparison among decisive blocks. It requires independent sampled blocks and the stated sign-probability null. It makes no symmetry assumption on the magnitudes. Use the larger of the two component p-values for the intersection-union claim. Require at least 0.015 mean cosine gain against each comparator in addition to corrected significance. Report all ties and paired means and intervals. Compare ridge descriptively.

The familywise error rate is 0.05, Holm-adjusted over Qwen H1, Qwen H2, Phi H1 and Phi H2. H1 requires at least 24 complete eligible quartets. H2 requires at least 24 usable quartets and at least 96 eligible families in those quartets. This separate H2 rule retains within-family comparator measurements when a distractor is ineligible. A development simulation requiring all four for H2 reached 78.5% planned power on Phi at the 384-family capacity. Use 4,096 fixed-seed percentile whole-quartet bootstrap draws for descriptive intervals. Reuse within-quartet assignments for all matching statistics. Report no additional confirmatory hypotheses. Classify analyses outside these four decisions as secondary or exploratory.

## Sensitivity and integrity

Report the supplied-answer cohort, within-topic shuffles, the directly measured different-word prompt, correct versus design-matched wrong source, one versus sixteen dependent views, finite categorical samples including the complement, a genuine one-anonymous-history task and four families' unrestricted generated words. The full panel is eight prespecified quartets, with 16 families for each within-topic and prompt comparison. No future observation can alter assignment, fitting, exclusion rules, panel selection or stopping. The independent scorer uses explicit coefficients, raw cell subtraction, native metadata and independently enumerated permutations.

## Development estimates

The alternative used for planning is 35% true four-way accuracy and 70% block wins against both controls, with historical dependence and magnitude distributions. The preliminary Monte Carlo upper cutoff for H1 is replaced in the final test by each observed design's exact randomization law. The more modest alternative is 32% accuracy and 65% block wins. Selection takes the first balanced cohort size where both model-specific hypotheses attain 80% planned power at the first Holm cutoff, or the 384-family capacity if this threshold is unattainable. Historical plug-in estimates reflect the earlier cohorts' observed effects. They can be much smaller than power under the design alternative.
"""]
parts.append(f"The frozen roster contains **{d['n']} families** from {d['assigned'][0]} through {d['assigned'][-1]}, in {d['n']//4} preassigned quartets.\n")
parts.append("| Model | Selected graph | Global competitor | Score tolerance | Planning power H1 / H2 | Historical plug-in H1 / H2 |\n|---|---|---|---:|---:|---:|")
for m,r in d["models"].items():
    par=completed[m]["selection"];g=par["graph"]
    rows={v["scenario"]:v for v in r["rows"] if v["assigned"]==d["n"]}
    v=rows["planned"];h=rows["historical"]
    parts.append(f"| {m} | {g['k']} cells per side, {g['layers']} matchings | {par['global_model']['name']}, penalty {par['global_model']['alpha']} | {r['tolerance']:.8g} | {v['h1']:.3f} / {v['h2']:.3f} | {h['h1']:.3f} / {h['h2']:.3f} |")
parts.append("\nThe recorded pilot score tolerance equals four times the largest independent score discrepancy, with an absolute floor of 1e-7. The score is unit-free. See the per-model precision receipts for independent full-prefix teacher forcing and alternative cue packing.\n")
(root/"plan/Phase_8_Protocol.md").write_text("\n".join(parts))
