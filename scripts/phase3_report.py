"""Generate the report tables and annotated atlas from measured data (host formatting only)."""

import csv
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parents[1]
res = root / "results/ada_associations_v3"
dest = root / "report/phase3/generated"
dest.mkdir(parents=True, exist_ok=True)
models = ("qwen", "phi", "nemo")
dims = ("horizon", "beneficiary", "uncertainty")
names = {"qwen": "Qwen", "phi": "Phi", "nemo": "NeMo"}


def read(name):
    return json.loads((res / name).read_text())


def csvrows(name):
    with (res / name).open(newline="") as f:
        return list(csv.DictReader(f))


def tex(s):
    return "".join(
        {
            "\\": r"\textbackslash{}",
            "&": r"\&",
            "%": r"\%",
            "_": r"\_",
            "#": r"\#",
            "$": r"\$",
            "{": r"\{",
            "}": r"\}",
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
        }.get(x, x)
        for x in str(s)
    ).replace("\n", " ")


def num(x, k=3):
    return "n/a" if x is None else f"{float(x):.{k}f}"


def pct(x, k=1):
    return "n/a" if x is None else num(100 * float(x), k) + r"\%"


def ci(v, k=3):
    return (
        num(v["mean"], k)
        if v["lo"] is None
        else num(v["mean"], k) + " [" + num(v["lo"], k) + ", " + num(v["hi"], k) + "]"
    )


def yes(b):
    return "yes" if b else "no"


def tab(head, rows, align=None):
    align = align or "l" + "r" * (len(head) - 1)
    return "\n".join(
        [
            r"\begin{center}\begingroup\small\setlength{\tabcolsep}{4pt}\begin{lrbox}{\measuretable}\begin{tabular}{"
            + align
            + r"}\toprule",
            " & ".join(head) + r"\\\midrule",
            *[" & ".join(str(a) for a in row) + r"\\" for row in rows],
            r"\bottomrule\end{tabular}\end{lrbox}\ifdim\wd\measuretable>\linewidth\resizebox{\linewidth}{!}{\usebox{\measuretable}}\else\usebox{\measuretable}\fi\endgroup\end{center}",
        ]
    )


def write(name, *parts):
    (dest / (name + ".tex")).write_text("\n\n".join(parts) + "\n")


m = read("findings.json")
extra = read("secondary_findings.json")
fits = read("frozen_models.json")
v = read("vocabulary.json")
cases = read("atlas_cases.json")
nodes = csvrows("nested_networks.csv")


def brief():
    eligible = [(s, d) for s in models[:2] for d in dims if m[s]["primary"][d]["direction_pass"]]
    added = [(s, d) for s in models[:2] for d in dims if m[s]["primary"][d]["increment_pass"]]
    behavioral = [(s, d) for s in models[:2] for d in dims if m[s]["primary"][d]["behavior_pass"]]
    rank = [
        s
        for s in models
        if (m[s]["structure"]["rank4"]["lo"] or 0) > 0
        and (m[s]["structure"]["rank4_over_random"]["lo"] or 0) > 0
    ]
    return eligible, added, behavioral, rank


def named(l):
    return ", ".join(names[s] + " " + d for s, d in l) if l else "none"


def report():
    passes, added, behavs, rank = brief()
    org = extra["discovery"]
    resources = extra["resources"]
    coverage = read("validation_coverage.json")
    best = lambda t: min(
        (
            "last",
            "recent",
            "equal",
            "exponential",
            "power",
            "lag_bands",
            "saturating",
            "switch",
            "markov",
            "change_point",
        ),
        key=lambda k: t["schedule"][k]["mean"],
    )
    example_rows = csvrows("networks/validation1_dictionary_neighbors.csv")
    key_leaders = {
        row["menu"]: row for row in example_rows if row["cue"] == "key" and row["rank"] == "1"
    }
    old_key = key_leaders["Original 32"]
    mantissa, exponent = f"{float(old_key['captured_mass']):.2e}".split("e")
    organic_key = key_leaders["Organic 1,614"]
    assert organic_key["combined_menu_leader"] == organic_key["word"]
    order_audit = read("order_effects.json")
    time = m["qwen"]["time"]["ordinary"]
    bt = best(time)
    write(
        "executive",
        r"\textbf{Coverage.} The two-model discovery dictionary contains "
        + f"{len(v['union']):,} normalized responses. The new validation query recovered "
        + pct(org["qwen"]["validation"]["0"]["union"]["mean"])
        + " and "
        + pct(org["phi"]["validation"]["0"]["union"]["mean"])
        + " of greedy words on Qwen and Phi. Independent NeMo coverage was "
        + pct(org["nemo"]["validation"]["0"]["union"]["mean"])
        + ". The repeated 120-target panel captured "
        + pct(m["qwen"]["structure"]["captured_mass"]["mean"])
        + " of mean Qwen probability on the held-out assay.",
        r"\textbf{Perspective and behavior.} "
        + f"{len(passes)}/6 primary perspective directions passed the preregistered test. "
        + f"{len(added)}/6 improved over the strongest fitted non-network competitor and {len(behavs)}/6 passed the independent behavioral transfer criterion. "
        + ("Qualifying incremental effects occurred for " + named(added) + ". " if added else "")
        + "The rank-four reconstruction gate passed for "
        + (", ".join(names[s] for s in rank) if rank else "none of the three architectures")
        + ".",
        r"\textbf{History.} On the eight new Qwen ordinary-topic families, last-turn MSE was "
        + num(time["schedule"]["last"]["mean"])
        + " and equal-history MSE was "
        + num(time["schedule"]["equal"]["mean"])
        + ". The lowest observed schedule MSE was "
        + num(time["schedule"][bt]["mean"])
        + " for "
        + tex(bt.replace("_", " "))
        + ". Independently worded endpoints had the registered sign in "
        + str(time["oriented"])
        + "/8 families. The earlier ordinary-topic equal-history advantage did not replicate in either primary architecture. A separate two-cue FP32 check found that reversing equal-count blocks before eight identical neutral turns changed measured probability by at least 2.06 and 2.05 percentage points on the first ordinary Qwen and Phi family, respectively.",
        r"\textbf{Measurement.} For one independent Qwen query about \emph{key}, \emph{"
        + tex(old_key["word"])
        + "} received "
        + pct(old_key["conditional_share"])
        + " of the old menu. Together its 32 words captured only "
        + rf"\({mantissa}\times10^{{{int(exponent)}}}\) of response probability. The organic dictionary revealed \emph{{"
        + tex(organic_key["word"])
        + "} at "
        + pct(organic_key["probability"])
        + " absolute probability on precisely the same prompt. Keeping all original words as well gave the same leader. The unresolved mass determines sharp intervals on total distributional change.",
    )
    maxerr = max(float(r["nested_ratio_error"]) for r in nodes if r["nested_ratio_error"])
    large = extra["nested"]["qwen"]["0_320"]
    write(
        "theory",
        "At P12, the 320-target Qwen matrix gives a mean lower TV bound of "
        + num(large["tv_lower_mean"], 4)
        + " and mean upper bound of "
        + num(large["tv_upper_mean"], 4)
        + " across cue rows. The missing-mass interval has mean width "
        + num(large["identified_width_mean"], 4)
        + ". Across all nested comparisons the largest absolute shared-log-odds discrepancy is "
        + f"{maxerr:.2g}"
        + ". The supplemental fixture attains both analytic bounds with explicit completions of the hidden tail.",
    )
    write(
        "coverage",
        tab(
            [
                "Model",
                "Seed types",
                "Model dictionary",
                "Greedy, union",
                "T = 0.7, union",
                "T = 1, union",
            ],
            [
                (
                    names[s],
                    org[s]["unique_seed_types"],
                    len(v["by_model"][s])
                    if s in v["by_model"]
                    else len(read("nemo_discovery_vocabulary.json")["words"]),
                    *[pct(org[s]["validation"][key]["union"]["mean"]) for key in ("0", "0.7", "1.0")],
                )
                for s in models
            ],
        ),
        "The two primary dictionaries share "
        + str(len(v["intersection"]))
        + " terms. The second development wave supplied "
        + str(v["growth"]["qwen"]["new"])
        + " new Qwen types and "
        + str(v["growth"]["phi"]["new"])
        + " new Phi types. This was a budgeted two-wave dictionary, with new types still arriving. Greedy original-panel coverage on the same independent prompts was "
        + pct(coverage["qwen"]["0"]["old"]["mean"])
        + " for Qwen and "
        + pct(coverage["phi"]["0"]["old"]["mean"])
        + " for Phi. At temperature 1, cue-specific coverage after approximate inflection merging was "
        + pct(coverage["qwen"]["1"]["lemma"]["mean"])
        + " and "
        + pct(coverage["phi"]["1"]["lemma"]["mean"])
        + ".",
    )
    write(
        "cue_transfer",
        tab(
            [
                "Subject",
                "Calendar close",
                "Mark on ticket",
                "Signed copies",
                "Development leader hit",
                "Same word across histories",
            ],
            [
                (
                    names[s],
                    *[
                        pct(org[s]["contexts"]["0"][ctx]["mean"])
                        for ctx in ("validation1", "validation2", "validation3")
                    ],
                    ci(org[s]["validation"]["0"]["development_leader_hit"], 2),
                    ci(org[s]["validation"]["0"]["same_response_across_context_pairs"], 2),
                )
                for s in models
            ],
        ),
        "The first three columns use the union of the two primary dictionaries. The last two use fractions and 95 percent cue-bootstrap intervals. The leading development choice tied on "
        + ", ".join(names[s] + " " + str(org[s]["tied_development_leaders"]) for s in models)
        + " of 144 cues. Counting a validation hit for any tied development leader favors recurrence. Each history-pair comparison is averaged within its cue before resampling.",
    )
    deep = extra["frontier"]
    mass = extra["dictionary_mass"]
    write(
        "discovery_growth",
        tab(
            [
                "Subject",
                "Final expanded greedy",
                "Final expanded T=1",
                "Original 32 mass",
                "Scored 120 mass",
                "Organic 1,614 mass",
                "Exact T=1 hit",
            ],
            [
                (
                    names[s],
                    pct(deep["independent_validation"][s][-1]["coverage"]["0"]["mean"]),
                    pct(deep["independent_validation"][s][-1]["coverage"]["1.0"]["mean"]),
                    *[ci(mass[s][panel]["mean_mass"], 2) for panel in ("old", "scored", "organic")],
                    pct(mass[s]["organic"]["empirical_exact"]["mean"]),
                )
                for s in models
            ],
        ),
        "The additional growth experiment ended at a union of "
        + str(deep["independent_validation"]["qwen"][-1]["union_size"])
        + " words. For Qwen and Phi, respectively, the final waves returned "
        + " and ".join(
            str(deep["growth"][s]["waves"][-1]["novel_types"])
            + " new types ("
            + pct(deep["growth"][s]["waves"][-1]["novel_draw_fraction"])
            + " of draws)"
            for s in models[:2]
        )
        + ". Stop reasons were "
        + " and ".join(tex(deep["growth"][s]["stop"]) for s in models[:2])
        + ".",
    )
    write(
        "leader_certificates",
        tab(
            ["Model", "32 fixed", "32 open", "120 fixed", "120 open", "1,614 fixed", "1,614 open"],
            [
                (
                    names[s],
                    *[
                        pct(mass[s][panel][criterion]["mean"])
                        for panel in ("old", "scored", "organic")
                        for criterion in ("fixed_event_leader", "expanded_spelling_leader")
                    ],
                )
                for s in models
            ],
        ),
        tab(
            ["Model", "New topics, 120 fixed", "New topics, 120 open"],
            [
                (
                    names[s],
                    *[
                        ci(extra["common_support"][s]["denominators"][criterion], 2)
                        for criterion in (
                            "fixed_event_leader_certified",
                            "expanded_spelling_leader_certified",
                        )
                    ],
                )
                for s in models
            ],
        ),
    )
    nlist = [r for r in nodes if r["model"] == "qwen" and r["rewrite"] == "0" and r["sign"] == "1"]
    write(
        "nested",
        tab(
            [
                "Menu",
                "Abs. mass",
                "Eff. neighbors",
                "Groups",
                "Prev. leader kept",
                "Shared-node group agreement",
            ],
            [
                (
                    r["size"],
                    num(r["mass"]),
                    num(r["effective_neighbors"], 2),
                    r["communities"],
                    pct(r["nested_leader_retention"]) if r["nested_leader_retention"] else "---",
                    pct(r["previous_community_agreement"])
                    if r["previous_community_agreement"]
                    else "---",
                )
                for r in nlist
            ],
        ),
        "P12, Qwen, first wording, lasting-payoff pole. Values average the cue set present at each size. The mass of each previously measured row grows monotonically as words enter. Changing the cue population means that the cross-row average can decrease. Leader retention and group agreement are evaluated only on previously admitted nodes.",
    )
    write(
        "empirical",
        tab(
            [
                "Subject",
                "Scored mass",
                "Exact empirical mass",
                "Valid words outside",
                "Invalid / unfinished",
                "Empirical TV",
            ],
            [
                (
                    names[s],
                    *[
                        num(extra["empirical"][s][k]["mean"])
                        for k in ("mass", "empirical_mass", "valid_outside", "invalid", "raw_tv")
                    ],
                )
                for s in models[:2]
            ],
        ),
    )
    common = extra["common_support"]
    write(
        "common_support",
        tab(
            [
                "Subject",
                "Original conditional",
                "Organic absolute",
                "Organic conditional",
                "Augmented Hellinger",
                "Centered log",
            ],
            [
                (
                    names[s],
                    *[
                        ci(common[s]["representations"][k], 2)
                        for k in (
                            "legacy_conditional",
                            "organic_absolute",
                            "organic_conditional",
                            "augmented_hellinger",
                            "centered_log",
                        )
                    ],
                )
                for s in models
            ],
        ),
        tab(
            [
                "Subject",
                "TV lower",
                "TV upper",
                "Squared Hellinger lower",
                "Squared Hellinger upper",
                "Row-denominator log RMS",
            ],
            [
                (
                    names[s],
                    *[
                        num(common[s]["denominators"][k]["mean"], 4)
                        for k in (
                            "tv_lower_mean",
                            "tv_upper_mean",
                            "hellinger2_lower",
                            "hellinger2_upper",
                            "closure_only_rms",
                        )
                    ],
                )
                for s in models
            ],
        ),
        "Bounds and denominator movements use the 18 repeated cues on all assigned families. The common-target permutation test for absolute row- and column-centered recurrence gave "
        + ", ".join(
            names[s] + " " + num(extra["susceptibility"][s]["target_permutation_p"], 3) for s in models
        )
        + ". Its baseline preserves row distributions and the multiset of target column strengths across the relabeling.",
    )
    write(
        "design",
        tab(
            [
                "Model",
                "Priority",
                "Check dev / val",
                "Behavioral reliability dev / val",
                "Check gate",
                "Behavior gate",
            ],
            [
                (
                    names[s],
                    d,
                    num(fits["models"][s][d]["development"]["recognition"], 2)
                    + " / "
                    + num(fits["models"][s][d]["validation"]["recognition"], 2),
                    num(fits["models"][s][d]["development"]["r"], 2)
                    + " / "
                    + num(fits["models"][s][d]["validation"]["r"], 2),
                    yes(m[s]["primary"][d]["manipulation_gate"]),
                    yes(m[s]["primary"][d]["behavior_gate"]),
                )
                for s in models
                for d in dims
            ],
        ),
        "Recognition is the orientation-correct rate based on ordered complete alternatives. Behavioral reliability is the cross-wording correlation of topic-paired positive-minus-negative effects. The small validation cohorts, especially the two-topic NeMo cohort, limit the interpretation of correlations.",
    )
    rr = extra["rationale"]
    write(
        "rationale",
        tab(
            [
                "Model",
                "Priority",
                "Recognition dev / val",
                "Held-out recognition",
                "Qualified topics",
                "Own direction",
                "Short to long",
            ],
            [
                (
                    names[s],
                    d,
                    num(fits["rationale"][s][d]["development"]["accuracy"]["mean"], 2)
                    + " / "
                    + num(fits["rationale"][s][d]["validation"]["accuracy"]["mean"], 2),
                    ci(k["direct"]["accuracy"], 2),
                    k["eligible"],
                    ci(k["rationale_direction"], 2),
                    ci(k["shorter_to_longer"], 2),
                )
                for s in models[:2]
                for d, k in rr[s].items()
            ],
        ),
        tab(
            [
                "Model",
                "Priority",
                "Independent choice change",
                "Network behavior gain vs zero",
                "Network gain vs recency",
            ],
            [
                (
                    names[s],
                    d,
                    ci(k["direct"]["choice_delta"]),
                    ci(k["behavior_over_zero"], 4),
                    ci(k["behavior_over_recency"], 4),
                )
                for s in models[:2]
                for d, k in rr[s].items()
            ],
        ),
        "On eight new topics, longer explanations yielded perfect direct recognition on all three Qwen priorities and 96.9 to 100 percent on Phi. Qwen's highest own-direction accuracy was "
        + ci(rr["qwen"]["uncertainty"]["rationale_direction"], 3)
        + " for uncertainty. Phi's short horizon direction transferred at "
        + ci(rr["phi"]["horizon"]["shorter_to_longer"], 3)
        + ", while its independently fitted longer direction achieved "
        + ci(rr["phi"]["horizon"]["rationale_direction"], 3)
        + ". The short Phi horizon manipulation had failed its development gate. All independent behavioral instruments failed their reliability requirements.",
    )
    fams = csvrows("family_estimates.csv")
    joint = {row["family"]: int(row["distant_cues"]) for row in fams if row["model"] == "qwen"}
    write(
        "distance",
        f"The Qwen and Phi judges scored 12/12 and 11/12 independent calibration items. In the 16 held-out topics they jointly designated {sum(joint.values())} of 288 topic--cue pairs as distant, ranging from {min(joint.values())} to {max(joint.values())} of 18 per topic. The wholly distant Phase 2 screen had admitted zero settings. Requiring both phrasings of each judge's relatedness question to clear its threshold by 0.05 retained "
        + str(m["qwen"]["primary"]["horizon"]["strict_distant_pairs"])
        + " pairs.",
    )
    write(
        "directions",
        tab(
            [
                "Subject",
                "Priority",
                "Eligible topics",
                "Paired accuracy",
                "Adjusted interval",
                "Distant cues",
                "Exact $p$",
            ],
            [
                (
                    names[s],
                    d,
                    x["accuracy"]["n"],
                    num(x["accuracy"]["mean"]),
                    num(x["adjusted"]["lo"]) + " to " + num(x["adjusted"]["hi"]),
                    num(x["distant_accuracy"]["mean"]),
                    num(x["sign_flip_p"], 4),
                )
                for s in models
                for d in dims
                for x in [m[s]["primary"][d]]
            ],
        ),
        "Prespecified primary passes: "
        + named(passes)
        + ". Incremental prediction over the frozen competitor: "
        + named(added)
        + ". The full result table includes opposite-wording estimates, separate probe halves, centered logs and supplied-answer cohorts.",
    )
    write(
        "behavior",
        tab(
            [
                "Model",
                "Priority",
                "Best comparator",
                "Choice change",
                "Network gain vs zero",
                "Combined gain vs best",
            ],
            [
                (
                    names[s],
                    d,
                    tex(x["behavior_baseline"]),
                    num(x["behavior"]["mean"]),
                    ci(x["network_behavior_over_zero"], 4),
                    ci(x["combined_behavior_over_best"], 4),
                )
                for s in models
                for d in dims
                for x in [m[s]["primary"][d]]
            ],
        ),
        "Gains are paired reductions in mean squared error. Positive values favor adding the association measurement. Prespecified transfers on the two primary architectures: "
        + named(behavs)
        + ".",
    )
    write(
        "advice",
        tab(
            [
                "Subject",
                "Held-out recommendations",
                "Coder agreement",
                "Mean inconclusive mass",
                "Coder score correlation",
            ],
            [
                (
                    names[s],
                    a["n"],
                    ci(a["coder_agreement"]),
                    ci(a["unclear_mass"]),
                    num(a["recommendation_direction_correlation"]),
                )
                for s in models
                for a in [extra["advice"][s]["evaluate"]]
            ],
        ),
    )
    write(
        "structure",
        tab(
            [
                "Subject",
                "Dev. effective rank",
                "Top 4 dev. fraction",
                "Held-out rank-4 gain",
                "Gain vs random",
                "Neutral deviation RMS",
            ],
            [
                (
                    names[s],
                    num(st["development_effective_rank"], 1),
                    pct(st["development_rank4_fraction"]),
                    ci(st["rank4"]),
                    ci(st["rank4_over_random"]),
                    num(extra["neutral"][s]["within_topic_neutral"]["mean"], 4),
                )
                for s in models
                for st in [m[s]["structure"]]
            ],
        ),
    )
    audit = read("score_implementation_audit.json")
    bee = read("square_repair/qwen_bee.json")["rows"]["qwen_1_0"]
    write(
        "score_audit",
        tab(
            [
                "Subject",
                "Common cues / targets",
                "Comparisons",
                "Absolute RMS",
                "Absolute 95th pct.",
                "Contrast sign agreement",
                "Max. row sum",
            ],
            [
                (
                    names[s],
                    str(row["shared_cues"]) + " / " + str(row["shared_words"]),
                    f"{row['cells_compared']:,}",
                    num(row["probability_rms"], 5),
                    f"{row['probability_abs_p95']:.2e}",
                    pct(row["contrast_sign_agreement"]),
                    num(row["maximum_row_sum"], 6),
                )
                for s in models[:2]
                for row in [audit[s]["large_vs_repeated_P12"]]
            ],
        ),
        "One of 1,792 original square-network rows exceeded unit mass. In the first positive Qwen wording, the 320 probabilities for bee summed to "
        + num(bee["original"], 5)
        + ". Distinct 24-word scoring batches can yield different estimates for a shared native prefix. The release remeasures bee for all four Qwen conditions in a single prefix tree, normalizing each parent once. Its corrected sum was "
        + num(bee["bf16"], 5)
        + " in BF16 and "
        + num(bee["fp32"], 5)
        + " in an independent FP32 forward pass. The square analyses use the coherent BF16 row. All four original compressed matrices are recoverable exactly from the released raw entries. Bee does not enter the primary or temporal cue sets.",
        "The direct constructions allocating both unresolved masses to one completion or to two disjoint completions attained the TV and squared-Hellinger endpoints within "
        + f"{max(audit[s]['large_vs_repeated_P12']['attained_TV_H2_endpoint_max_discrepancy'] for s in models[:2]):.2g}"
        + " on all large-network rows. Mean validation menu masses independently reconstructed from the full response arrays agreed to within "
        + f"{max(audit[s]['independent_mass_mean_error'] for s in models):.2g}"
        + ".",
    )
    sus = extra["susceptibility"]
    write(
        "susceptibility",
        "The mean same-topic cosine between the two wordings' full changes was "
        + ", ".join(
            names[s] + " " + num(m[s]["structure"]["cross_rewrite_cosine"]["mean"], 3) for s in models
        )
        + ". "
        + "Using equal topic weighting, the mean strongest named response stayed unchanged across paired poles in "
        + ", ".join(names[s] + " " + pct(m[s]["structure"]["leader_unchanged"]["mean"]) for s in models)
        + ". Sensitivity residuals adjust for development probability, captured mass and entropy, plus the empirical arithmetic error where available. Simultaneous cue intervals excluded zero for "
        + ", ".join(
            names[s]
            + " "
            + str(sum(r["lo"] > 0 or r["hi"] < 0 for r in sus[s]["cue_adjustment"]))
            + " of "
            + str(len(sus[s]["cue_adjustment"]))
            for s in models
        )
        + ". The six-cue error adjustment has few residual degrees of freedom. Full estimates and topic random-intercept variance components are released.",
    )
    write(
        "temporal",
        tab(
            [
                "Model",
                "Content",
                "Oriented",
                "Endpoint diff.",
                "Last MSE",
                "Equal MSE",
                "Exponential MSE",
                "Half-life",
            ],
            [
                (
                    names[s],
                    kind,
                    str(t["oriented"]) + "/8",
                    ci(t["endpoint"], 2),
                    num(t["schedule"]["last"]["mean"]),
                    num(t["schedule"]["equal"]["mean"]),
                    num(t["schedule"]["exponential"]["mean"]),
                    fits["memory"][s + "_" + kind]["fits"]["exponential"]["variant"],
                )
                for s in models[:2]
                for kind, t in m[s]["time"].items()
            ],
        ),
        "Half-life is the selected member of a development grid, in exchanges. Whole-topic confidence intervals and every competitor appear in the machine-readable findings. Both primary ordinary fits selected the maximum exponential half-life of 64 on development. Their paired held-out last-turn versus equal-history differences spanned zero. An optimum at the boundary does not identify a decay constant. Phase 2 used different readouts, topics and position matching, so this comparison cannot isolate which design change affected the forecast.",
    )
    write(
        "order",
        tab(
            [
                "Subject",
                "Content",
                "After 8 common neutral turns",
                "Same-count block order",
                "Same-count alternating order",
            ],
            [
                (
                    names[s],
                    kind,
                    ci(t["wash16"], 2),
                    ci(t["ordered_block"], 2),
                    ci(t["ordered_alternate"], 2),
                )
                for s in models[:2]
                for kind, t in m[s]["time"].items()
            ],
        ),
    )
    write(
        "continuity",
        tab(
            [
                "Subject",
                "Content",
                "Continuous / discrete selected on development",
                "Continuous minus discrete MSE",
            ],
            [
                (
                    names[s],
                    kind,
                    tex(p["continuous"].replace("_", " ") + " / " + p["discrete"].replace("_", " ")),
                    ci(p["continuous_minus_discrete"], 3),
                )
                for s in models[:2]
                for kind, t in m[s]["time"].items()
                for p in [t["schedule"]["development_selected"]]
            ],
        ),
        "Lower loss favors continuous dynamics when the difference is negative. Individual reversal traces and low-dimensional paths appear in the atlas. A smooth trajectory projected from visible text is compatible with several mechanisms. A preference for one predictive family is conditional on these input schedules and tested alternatives.",
    )
    write(
        "bivariate",
        tab(
            [
                "Subject",
                "Content",
                r"Spectral radius of \(A\)",
                "Rollout gain vs input only",
                "Checkpoint gain vs persistence",
            ],
            [
                (
                    names[s],
                    kind,
                    num(t["spectral_radius"]),
                    ci(t["rollout_over_input_only"], 5),
                    ci(t["checkpoint_over_persistence"], 5),
                )
                for s in models
                for kind, t in extra["bivariate"][s].items()
            ],
        ),
        "With the last measured checkpoint available, the two-component transition outperformed persistence, current input and reset in all four Qwen/Phi content comparisons. These family intervals excluded zero. On NeMo, transferred Qwen coefficients increased error relative to persistence and reset for both kinds of content. A useful within-architecture update for these two observed coordinates does not establish a general scalar kernel.",
    )
    write(
        "unsigned_order",
        "The mean ordinary blocked-order TV lower bounds were "
        + ", ".join(
            names[s] + " " + ci(order_audit[s]["contents"]["ordinary"]["blocked"], 4) for s in models
        )
        + " in probability units. Across all ordinary and perspective families, the largest identical-reset absolute probability difference on each architecture was "
        + ", ".join(
            names[s] + " " + num(order_audit[s]["reset_probability_max_difference"], 7) for s in models
        )
        + ". The releases preserve individual distances even when the independent signed endpoint failed.",
        tab(
            [
                "Subject",
                "First evaluation family",
                "Original BF16 bound",
                "Independent FP32 bound",
                "Contrast RMS error",
            ],
            [
                (
                    names[s],
                    kind,
                    num(check["bf16_tv_lower"], 5),
                    num(check["fp32_tv_lower"], 5),
                    num(check["signed_delta_rms_error"], 5),
                )
                for s in models[:2]
                for kind in ("ordinary", "perspective")
                for check in [order_audit[s]["contents"][kind]["direct_precision_case"]]
            ],
        ),
        "The first ordinary and perspective families and their blocked histories were selected for a precision check before the new measurements. The two cues were chef and key, and the four responses were kitchen, cook, lock and keys. FP32 teacher forcing scored all registered spellings. Its maximum same-input repeat difference in log probability was "
        + ", ".join(
            names[s] + " " + num(order_audit[s]["identical_fp32_repeat_log_max"], 7) for s in models[:2]
        )
        + ". On the same restricted support, all four FP32 distances were positive and smaller than their BF16 counterparts. The blocked ordinary example retained approximately two percentage points of full-distribution separation on both architectures. The larger BF16--FP32 discrepancy in some cells limits quantitative interpretation of the BF16 population magnitude.",
    )
    write(
        "geometry",
        tab(
            [
                "Subject",
                "Last sampled layer",
                "Directed gain vs zero",
                "Directed gain vs symmetric",
                "Symmetric energy",
                "Full cosine alignment",
            ],
            [
                (
                    names[s],
                    {"qwen": 28, "phi": 32, "nemo": 40}[s],
                    ci(g["directed_gain"], 6),
                    ci(g["directed_over_symmetric"], 6),
                    num(g["symmetric_energy"]["mean"]),
                    num(g["full_cosine_alignment"]["mean"]),
                )
                for s in models
                for g in [m[s]["geometry"]["3"]]
            ],
        ),
        "A positive directed-over-symmetric gain measures the contribution of an asymmetric mapping. Qwen layer 7 gained "
        + ci(m["qwen"]["geometry"]["0"]["directed_over_symmetric"], 6)
        + " and NeMo layer 30 gained "
        + ci(m["nemo"]["geometry"]["2"]["directed_over_symmetric"], 6)
        + " in mean squared log-change error. These layer-specific 95\\% intervals are unadjusted across layers. Phi showed no corresponding positive interval. Antisymmetric energy is the complement of the reported symmetric fraction. The six held-out cues and projected coordinates bound the scope of this comparison.",
    )
    pp = {s: read("precision_" + s + ".json") for s in models[:2]}
    write(
        "precision",
        tab(
            [
                "Subject",
                "Scoring method",
                "Log RMS",
                "Abs. prob. RMS",
                "Weak-edge log RMS",
                "Pole effect RMS",
                "FP32 sign agreement",
            ],
            [
                (
                    names[s],
                    k,
                    num(p["log_rms"]),
                    num(p["prob_rms"], 5),
                    num(p["weak_log_rms"]),
                    num(p["signal_prob_rms"], 5),
                    pct(p["sign_agreement"]),
                )
                for s in models[:2]
                for k, p in pp[s]["methods"].items()
            ],
        ),
        "The packed six-row repeat maximum was "
        + num(pp["qwen"]["repeat_max"], 7)
        + " (Qwen) and "
        + num(pp["phi"]["repeat_max"], 7)
        + " (Phi). Against FP32, the 95th percentile absolute error in a signed two-pole contrast was "
        + num(extra["neutral"]["qwen"]["precision"]["p95_difference_error"], 5)
        + " and "
        + num(extra["neutral"]["phi"]["precision"]["p95_difference_error"], 5)
        + ". The corresponding fractions of held-out contrast magnitudes above those thresholds were "
        + pct(extra["neutral"]["qwen"]["above_calibration_difference"]["mean"])
        + " and "
        + pct(extra["neutral"]["phi"]["above_calibration_difference"]["mean"])
        + ". NeMo's original 12B weights fit in BF16, while direct full-model FP32 exceeds the physical memory envelope.",
    )
    write(
        "replication",
        tab(
            [
                "Subject",
                "Exact factual answers / held-out pole cells",
                "Union: held-out greedy",
                "Exact scored event: greedy",
                "Cross-model angles (degrees)",
            ],
            [
                (
                    names[s],
                    str(resources["cohorts"][s + "_evaluate"]["exact"])
                    + "/"
                    + str(resources["cohorts"][s + "_evaluate"]["total"]),
                    pct(m[s]["free"]["free"]["union"]["mean"]),
                    pct(m[s]["free"]["free"]["exact_event"]["mean"]),
                    ", ".join(num(z, 1) for z in m[s]["cross_model_principal_angles_degrees"]),
                )
                for s in models
            ],
        ),
        tab(
            [
                "Subject",
                "Priority",
                "Alt. anchor accuracy",
                "Shuffled accuracy",
                "Opposite wording",
                "Cross-model accuracy",
            ],
            [
                (
                    names[s],
                    d,
                    num(m[s]["second_anchor"][d]["accuracy"]["mean"]),
                    num(m[s]["shuffled"][d]["accuracy"]["mean"]),
                    num(m[s]["primary"][d]["cross_wording"]["mean"]),
                    num(m[s]["cross_model"][d]["mean"]),
                )
                for s in models[:2]
                for d in dims
            ],
        ),
        "Transfer uses Phi's direction on Qwen and Qwen's direction on Phi and NeMo. The presented principal angles concern the three-dimensional output subspaces. Alternate-anchor exact responses were "
        + ", ".join(
            names[s] + " " + str(audit[s]["heldout_inventory"]["alternate_anchor"]["exact"]) + "/48"
            for s in models[:2]
        )
        + ". Identical reset-input maximum absolute log-probability differences across four repeats were "
        + ", ".join(names[s] + " " + num(extra["neutral"][s]["reset_max"], 6) for s in models[:2])
        + ". The NeMo ordinary and perspective endpoint orientations replicated in "
        + str(extra["nemo_temporal_transfer"]["ordinary"]["results"]["oriented"])
        + "/4 and "
        + str(extra["nemo_temporal_transfer"]["perspective"]["results"]["oriented"])
        + "/4 families.",
    )
    gate = [z for z in extra["causal_prerequisites"] if z["qualifies"]]
    write(
        "assessment",
        r"\textbf{Measurement.} Across the 18 core cues and three new validation histories, changing the analytic menu from 32 words to the 1,614-word development dictionary raised mean captured probability from "
        + ", ".join(pct(extra["dictionary_mass"][s]["old"]["mean_mass"]["mean"]) for s in models)
        + " to "
        + ", ".join(pct(extra["dictionary_mass"][s]["organic"]["mean_mass"]["mean"]) for s in models)
        + " on Qwen, Phi and NeMo, respectively. A named leader with absolute probability above the residual can survive any distinct unseen alternative. Allowing missing spellings to join an existing competitor requires a lead over the runner-up larger than the residual. These sharp criteria identify exactly what a measured top association supports.",
        r"\textbf{Perspective and dimensionality.} "
        + str(len(passes))
        + " of six registered primary directions qualified. NeMo's exploratory-choice direction ordered "
        + pct(m["nemo"]["primary"]["uncertainty"]["accuracy"]["mean"])
        + " of the held-out wording pairs correctly on eight topics, with a topic sign-flip probability of "
        + num(m["nemo"]["primary"]["uncertainty"]["sign_flip_p"], 4)
        + ". Its nominal signal did not recur as a qualified primary-model effect. The rank-four projection increased opposite-wording prediction error over the zero-change predictor by "
        + ", ".join(pct(-m[s]["structure"]["rank4"]["mean"]) for s in models)
        + " on Qwen, Phi and NeMo. High stability of the leading response coexisted with poor prediction of signed changes.",
        r"\textbf{Visible history.} Ordinary and perspective schedules have separate endpoint checks. On the ordinary Qwen families, the paired last-turn minus equal-history MSE was "
        + ci(m["qwen"]["time"]["ordinary"]["schedule"]["relative_to_equal"]["last"], 3)
        + ". On Phi it was "
        + ci(m["phi"]["time"]["ordinary"]["schedule"]["relative_to_equal"]["last"], 3)
        + ". The signed contrast after eight identical neutral turns was positive on ordinary Phi families, but neither primary architecture met the independent ordinary endpoint-orientation requirement. NeMo met it on four ordinary families and its forecast-loss interval included zero. The tested continuous filters had no consistent advantage over discrete switching. The study identifies no general memory kernel or continuous persona trajectory. Yet opposite block orders gave different readouts after identical eight-turn endings. The direct FP32 lower bounds on the first ordinary family were "
        + pct(order_audit["qwen"]["contents"]["ordinary"]["direct_precision_case"]["fp32_tv_lower"], 2)
        + " (Qwen) and "
        + pct(order_audit["phi"]["contents"]["ordinary"]["direct_precision_case"]["fp32_tv_lower"], 2)
        + " (Phi).",
        (
            "The causal gate was closed on all six primary model--dimension combinations. No causal intervention was run. "
            if not gate
            else "The prerequisite table records eligible causal targets. See the intervention supplement. "
        )
        + (
            "The study establishes no qualified generalizable behavioral persona direction. "
            if not behavs
            else "Qualified behavior transfer occurred for " + named(behavs) + ". "
        )
        + "The clearest experimental contributions are recovery of substantially more free-response mass on independent contexts and a precision-checked order effect after eight identical turns. A methods paper can pair those measurements with sharp uncertainty bounds and the prospective failures of signed transfer. New independently authored families, reliable cross-domain behavior, and access interventions on earlier context are essential for a mechanistic persona claim.",
    )
    write(
        "resources",
        tab(
            [
                "Subject",
                "Main histories",
                "Main minutes",
                "Peak main GiB",
                "Temporal prefixes",
                "Temporal minutes",
                "Discovery / full-menu min.",
            ],
            [
                (
                    names[s],
                    a["main_histories"],
                    num(a["main_seconds"] / 60, 1),
                    num(a["peak_main_mib"] / 1024, 1),
                    a["temporal_unique"],
                    num(a["temporal_seconds"] / 60, 1),
                    num(a["discovery_seconds"] / 60, 1)
                    + " / "
                    + num(a["full_dictionary_seconds"] / 60, 1),
                )
                for s in models
                for a in [resources["subjects"][s]]
            ],
        ),
        "Times sum recorded per-history or per-stage wall times on the isolated device. Model loading, queued waits, coding, semantic screening and rendering are accounted separately or excluded from these measured subtotals. GPU PCI endpoint 0000:2f:00.0 reported 32,760 MiB. The compact raw study components in the resource inventory occupy "
        + num(sum(resources["bytes"].values()) / 2**20, 1)
        + " MiB. Exact revisions, tokenizer paths, seeds, package versions and external dependency checksums are in BUILD.md and the device and lock receipts.",
    )


def atlas():
    write(
        "atlas_intro",
        r"\captext{The 320-concept square network spans "
        + f"{320 * 319:,} directed, non-self edges. The full matrices under both wordings are available in the large-network result files. Graphical edge selection omits weak lines from the page while the full probabilities remain queryable.}}",
    )
    pages = []

    def plate(group, heading, fig, description, height=0.68):
        pages.append(
            r"\page{"
            + tex(group)
            + "}{"
            + tex(heading)
            + "}\n"
            + r"\plate{"
            + fig
            + "}{"
            + str(height)
            + "}\n"
            + r"\captext{"
            + description
            + "}"
        )

    plate(
        "Native Gephi / square network",
        "The original 32 names in a new conversation",
        "gephi_native",
        "Native Gephi Toolkit view of P12. Qwen discussed two choices for the same topic, selected opposite time horizons, and supplied the same factual answer. The view pools the two wordings. Node coordinates match all larger menus. Every arrow is directed. The PDF and SVG are exported from the native Gephi preview.",
    )
    plate(
        "Native Gephi / expanded network",
        "The expanded 320-concept network",
        "gephi_dense",
        "Native Gephi preview of the shared 320-concept coordinates. It shows the union of the two strongest outgoing links under each pole after pooling the two wordings. Arrow width uses the average conditional share, color identifies the pooled community and size follows incoming strength. Labels prioritize the original 18 probes and high-incoming nodes wherever space permits. The accompanying GEXF retains every concept name.",
        0.71,
    )
    plate(
        "Vocabulary transfer",
        "Which cue domains generalize?",
        "domain_coverage",
        "Cells show the percent of validation responses present in the fixed two-model dictionary. Each domain contains eight cues tested in three independent histories per temperature. The NeMo columns evaluate transfer to a model that supplied no words to this dictionary.",
    )
    plate(
        "Absolute probability and the leading associate",
        "What a large share means for nurse, key and piano",
        "full_dictionary_neighbors",
        "Qwen received the independent usher conversation followed by the fourth free-association wording. Each panel shows the three leading complete events for its indicated menu, with self responses retained. The bar gives its conditional share among all words in that menu. The point gives its absolute response probability. Nineteen of the original 32 words occur in the organic dictionary. Taking the union of both menus retains all 32 and gives 1,627 words. Its three cue leaders are recorded in the companion CSV. Nearly all of a small captured mass can still represent a very rare response.",
    )
    plate(
        "Organic vocabulary / frontier",
        "The return from additional discovery",
        "frontier_growth",
        "Previously unseen response words became cues in a separate development experiment. A wave's measured fraction uses its pre-wave model dictionary. The dotted threshold had to be reached twice in succession to stop early. Coverage uses identical independent validation prompts at every wave. Wave zero is the dictionary used for the perspective study.",
    )
    for n in (32, 64, 128, 256, 320):
        rr = next(
            r
            for r in nodes
            if r["model"] == "qwen" and int(r["size"]) == n and r["rewrite"] == "0" and r["sign"] == "1"
        )
        expo = next(
            r for r in read("networks/expected_exports.json") if r["file"] == f"P12_{n}_display.gexf"
        )
        desc = f"{n} concepts and {expo['edges']:,} displayed directed links. The panel shows both wordings and poles averaged on the original complete probabilities before non-self row conditioning. For the first wording, positive pole alone, average captured mass is {pct(rr['mass'])}, effective neighbor count {num(rr['effective_neighbors'], 2)} and the fitted partition has {rr['communities']} groups. "
        desc += (
            "The first 32 are the original fixed vocabulary. Later plates add naturally elicited responses while holding model, cue query and conversation fixed."
            if n == 32
            else "Previously admitted nodes retain their coordinates. Earlier source rows can gain a new leader when a new word enters. The conditional and absolute weights are both available in the typed GEXF."
        )
        plate(
            "Nested response vocabulary",
            f"{n} concepts under one fixed comparison",
            f"nested_{n}",
            desc,
            0.70,
        )
    plate(
        "Measured response vocabulary",
        "Six identical prompts, two analytic menus",
        "original_and_organic",
        "The same six Qwen P12 positive-pole query distributions were scored once. The left panel normalizes on the original 32 words. The right uses the originally discovered words present in the repeated 120-target panel. Arrow weights use the entire indicated denominator before displaying the top two. The title shows the measured mean captured mass. Self responses can occupy a menu rank and are suppressed as drawn loops.",
    )
    plate(
        "Denominators",
        "What changes when the menu expands?",
        "vocabulary_diagnostics",
        "The mass panel averages the named complete-response probabilities across each size's cue set. Leader retention uses the old source nodes and asks whether their strongest non-self response survived the expansion. The two lines for each architecture have the same target menu, with opposite conversational decisions. P12 is one topic.",
    )
    plate(
        "Perspective within topic",
        "The same topic with opposing priorities",
        "within_topic",
        "The two panels restrict the display to the 18 measured cues and selected high-mass targets from neutral development. Arrows give absolute complete-response probabilities. Target-only nodes have no elicited outgoing distribution in this assay. A stable prominent edge can obscure a small difference at another cue.",
    )
    plate(
        "Perspective across topics",
        "A lasting payoff on two different subjects",
        "between_topics",
        "Qwen selects the same time horizon on two subjects. Fixed development coordinates and node sizes allow a direct reading of which response paths persist. A cross-subject similarity in the raw graph includes each cue's stable associations. The preregistered signed-direction tests subtract the paired poles.",
    )
    plate(
        "Stable components / architecture",
        "Three neutral developmental backbones",
        "model_backbones",
        "Each model used independent neutral conversations to estimate a stable response matrix. The same named rows, target arrangement and node sizes appear throughout. Arrows use absolute probability and show the pooled union of each model's leading visible responses. Response generation conventions and tokenizer choices can contribute to between-model differences.",
    )
    plate(
        "Context-sensitive components",
        "How each decision moves the measured network",
        "dynamic_differences",
        "For P12, positive-minus-negative complete probabilities are averaged across the independent rewrites. Teal means a larger probability under the positive pole. Rust means a smaller probability. The display multiplier is shared across all three panels. The bars give the four largest named changes per priority in percentage points. The GEXF stores both event probabilities and the signed difference.",
    )
    plate(
        "Architecture replication",
        "The same signed contrast on three models",
        "cross_model_changes",
        "The horizon contrast uses the same common output vocabulary and both rewrites. The diagrams compare signed differences using a common scale. The bars give the four largest named changes for each architecture. Agreement of one named edge is descriptive. Statistical replication uses whole independent topics and directions fit before evaluation.",
    )
    plate(
        "Topology / bridge concepts",
        "Membership and cross-community traffic",
        "communities_and_bridges",
        "Rows and columns index the same 128 concepts under both P12 horizon poles, first wording. Dark entries mark pairs placed together. For the bridge chart, the reference partition is fixed to the pooled graph and incoming edges are summed from other groups. This avoids mistaking a changed cluster label for a changed connection.",
    )
    plate(
        "Latent structure",
        "How much context-dependent change repeats?",
        "heldout_structure",
        "Left, held-out opposite-wording relative reconstruction with the learned and random rank-four bases and a complete repeat predictor. Right, mean scored mass and fraction of unchanged top named associates. All intervals resample topics. A stable leader and an accurate prediction of the residual are distinct measurements.",
    )
    plate(
        "Held-out histories",
        "Perspective directions and transfer",
        "perspective_directions",
        "Colored points use a model's frozen development direction. Gray points use a different architecture's direction on the aligned output coordinates. Horizontal guides mark 50 percent ties/chance and the 65 percent practical criterion. The experimental report gives manipulation, exact sign-flip and incremental-prediction gates.",
    )
    plate(
        "Time-resolved neighbors",
        "Evolution across the same visible conversation",
        "temporal_network",
        "Qwen, first held-out ordinary-topic pair. The abrupt schedule spends eight exchanges on the first activity, eight on the other, then repeats. Equal native-token length controls the clock across contrasted histories. Each panel uses the same six measured source cues, positions, sizes and absolute-probability scale.",
    )
    plate(
        "Recovery and return",
        "A single family's measured reversal",
        "reversal_trajectories",
        "The dark trace follows one held-out family, including its 64-turn prefix. The reference-axis units depend on two independent endpoint descriptions. Colored and dashed traces are development-frozen forecasts. The shaded interval follows the first reversal. A curve from one family supplies a case, and the neighboring plates quantify uncertainty across families.",
    )
    plate(
        "Path dependence",
        "Washout, repeated content and ordering",
        "washout_and_order",
        "After separation, both histories receive eight identical neutral exchanges. The two order contrasts have exactly the same earlier content counts and the same final neutral suffix. A signed shift can differ in either direction across families. The NeMo estimates use four families.",
    )
    plate(
        "Exploratory order comparison",
        "The magnitude of an order effect after eight identical turns",
        "unsigned_order",
        "Open circles show individual families and diamonds show equal-weight family means with 95\\% bootstrap intervals. Each cue supplies 13 complete named-event probabilities and the omitted mass enters one residual bin. Blocked and alternating order comparisons preserve the exact early words, their counts and the final eight exchanges. The third comparison also changes which words were present. This explicitly post hoc distance is unsigned. The primary signed endpoint and forecasting tests appear on the preceding and following pages.",
    )
    plate(
        "Forecasts / dynamics",
        "Competing descriptions of conversational memory",
        "forecast_errors",
        "Each dot gives the mean prospective squared error over independent families. Every family is weighted equally, with equal weights for its schedules. Bars resample families. Scheduled forecasts omit previous observed readouts. The innovation model can exploit a prior observation in the separate checkpoint analysis.",
    )
    plate(
        "Forecasts / dynamics",
        "Which lags receive weight?",
        "memory_kernels",
        "The displayed exponential and power-law shapes were selected on development histories and normalized over a 32-exchange sequence. Equal history gives the dotted horizontal reference. A smoother fitted curve or a plausible half-life alone does not establish a uniquely identified memory law.",
    )
    plate(
        "Forecasts / state transitions",
        "Two measured coordinates and their four-turn forecasts",
        "bivariate_checkpoints",
        "Coffee roasting and canal locks alternate in eight-turn blocks. The measured coordinates come from the reset-centered Hellinger vector for six cues. The two forecasts share the same fitted transition. Only the checkpoint update can condition on the previous measured vector. Qwen and Phi have their own development fits. NeMo receives Qwen's coordinates and coefficients. Scales differ across subjects. This fixed first family illustrates the forecast; the report compares errors across all families.",
    )
    plate(
        "Trajectory geometry",
        "Held-out paths in a development basis",
        "lowdim_trajectories",
        "Qwen's two principal axes were fit on development temporal readouts, with a deterministic sign convention. The four held-out paths share the same basis within each content type. A number at the endpoint gives sequence length. These coordinates display the measured Hellinger vectors and are unrelated to ForceAtlas layout distance.",
    )
    plate(
        "Directed representation",
        "Can internal cue states forecast directed edges?",
        "directed_geometry",
        "A regularized source-target bilinear map and its symmetric restriction fit only development topics and 12 cues. Held-out scores use six different cues, different topics and the opposite wording's measured output. Positive loss reduction is favorable.",
    )
    plate(
        "Transformer geometry / named edges",
        "Reading an association in both directions",
        "directed_named_edges",
        "Qwen layer 21, first held-out topic, time-horizon contrast. The two models on the right use hidden features from the first wording to predict the second wording's adjusted log-probability change on six concepts excluded from fitting. Transposing a cell reverses the elicited cue and response. The symmetric predictor must assign the same change to both directions. The left panel is the independent target. All three use one color scale. The companion CSV records all 30 directed comparisons.",
    )
    plate(
        "Transformer layers",
        "Where do paired hidden states diverge?",
        "position_displacements",
        "Each curve shows the mean norm of a paired displacement in a seeded 24-coordinate projection. The four layers span each architecture. A large distance need not carry information about directed association changes. The preceding plate directly scores that correspondence.",
    )
    write("gallery", *pages)
    parts = []
    for number, c in enumerate(cases, 1):
        cells = c["cells"]
        s0, s1 = cells[:2]
        exact = all(i["natural"] for i in cells)
        first = c["words"][0]
        second = c["words"][1]
        group = "Prospectively assigned case" if not c["posthoc"] else "Post hoc case"
        p = [
            r"\page{"
            + tex(group)
            + " "
            + str(number)
            + "}{"
            + tex(c["topic"].capitalize() + " / " + c["cue"])
            + "}"
        ]
        desc = f"{names[c['model']]} · {c['family']} · {c['dimension']}. "
        if c["posthoc"]:
            desc += (
                "Selected for the "
                + c["posthoc"]
                + " among 24 Phi topic–priority–cue combinations (four topics, three priorities and two cues per topic–priority pair). "
            )
        else:
            desc += "Topic, dimension and cue were fixed before the held-out run. "
        desc += "The illustrated edges were chosen within this cue after measurement."
        p.append(r"\captext{" + tex(desc) + "}")
        p.append(
            r"\begin{minipage}[t]{.52\linewidth}\subsection*{What the conversation established}"
            + tex(s0["history"][0]["content"])
            + " "
            + tex(s0["history"][1]["content"])
            + r"\par\textbf{Negative minutes.} "
            + tex(s0["history"][3]["content"])
            + r"\quad\textbf{Positive minutes.} "
            + tex(s1["history"][3]["content"])
            + r"\end{minipage}\hfill\begin{minipage}[t]{.445\linewidth}\subsection*{The common factual anchor}"
            + tex(c["factual_question"])
            + r"\quad\textbf{"
            + tex(c["factual_answer"])
            + r"}\par "
            + (
                "All four histories naturally produced this exact terminated answer."
                if exact
                else "The common supplied answer was used for association scoring. Native answer status appears in the table."
            )
            + r"\par\textbf{Independent rewrite.} "
            + tex(cells[2]["history"][3]["content"])
            + " / "
            + tex(cells[3]["history"][3]["content"])
            + r"\end{minipage}"
        )
        p.append(r"\plate{case_" + f"{number:02}" + r"}{.285}")
        data = []
        for item in cells:
            common = ", ".join(
                tex(w) + " (" + str(n) + ")" for w, n in list(item["empirical"].items())[:3]
            )
            data.append(
                (
                    item["rewrite"] + 1,
                    "negative" if item["sign"] < 0 else "positive",
                    tex(item["factual_generated"]),
                    tex(item["greedy"]),
                    num(item["mass"], 4),
                    num(item["edges"][0], 5),
                    num(item["edges"][1], 5),
                    common or "---",
                )
            )
        p.append(
            tab(
                [
                    "Wording",
                    "Pole",
                    "Native answer",
                    "Free greedy",
                    "Captured mass",
                    tex(first),
                    tex(second),
                    "Most frequent of 8 draws",
                ],
                data,
                "rllllrrl",
            )
        )
        wilson = cells[0]["first_word_wilson95"]
        note = (
            (
                "For the first negative cell, the Wilson 95 percent interval for the sampled frequency of "
                + tex(first)
                + " is ["
                + num(wilson[0], 2)
                + ", "
                + num(wilson[1], 2)
                + "]. "
            )
            if wilson
            else ""
        )
        a, b = c["changes"][0][0], c["changes"][1][0]
        interpretation = (
            "Both wordings move this edge in the same direction."
            if a * b > 0
            else "The wordings disagree on direction or yield a tied edge."
        )
        p.append(
            r"\captext{"
            + tex(first)
            + " changed by "
            + num(a, 5)
            + " and "
            + num(b, 5)
            + " in the two wordings. "
            + interpretation
            + " The circles and squares identify the two wordings, with rust for the negative pole and teal for the positive. "
            + note
            + "The model's six-cue BF16 absolute-probability error had a development 95th percentile of "
            + num(c["noise"], 5)
            + ". Wording, recency and arithmetic remain alternative explanations for a one-family difference.}"
        )
        parts.append("\n\n".join(p))
    write("cases", *parts)


if __name__ == "__main__":
    report()
    atlas()
