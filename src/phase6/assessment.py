"""Final scientific evaluation using the frozen decisions and independently measured controls."""

from .print_support import *


def complete(d, incremental):
    main = d["primary"]
    s = d["structure"]
    rob = d["robustness"]
    fin = d["finite"]
    ctl = d["controls"]
    cov = d["covariates"]
    t = d["temporal"]
    cases = read(OUT / "networks/cases.json")
    nat = {m: main[m]["populations"]["natural"] for m in MODELS}

    def duo(fn):
        return " ".join(f"{SHORT[m]} {fn(m)}." for m in MODELS)

    def g(m):
        return nat[m]["graph"]

    def role(m):
        return cov[m]["partial_role"]["participation"]["signed_contribution"]

    def bridge(m):
        return next(
            row for row in rob[m] if row["policy"] == "bridge_probes" and row["budget"] == 16
        )

    h1 = [m for m in MODELS if nat[m]["h1"]["supported"]]
    h2 = [m for m in MODELS if nat[m]["h2"]["supported"]]
    affirmative = ", ".join(SHORT[m] for m in h1) if h1 else "neither checkpoint"
    answers = []
    answers.append(
        (
            "1 · Reproducible reorganization",
            "Matched-content order changes produced the following mean same-edge agreement, summed over directed cells per cue. "
            + duo(lambda m: ci(s[m]["total"], 2, 1e6) + " ×10⁻⁶")
            + " These values describe repeated perturbations. Incremental explanatory power belongs to the separate topology comparison.",
        )
    )
    answers.append(
        (
            "2 · Forecasting other concepts",
            "The registered disjoint-cue criterion was met by "
            + affirmative
            + ". "
            + duo(lambda m: effect(g(m)) + "% correct")
            + " This is an aggregate order decision over withheld rows. The accuracy of individual edge signs is reported separately.",
        )
    )
    answers.append(
        (
            "3 · Incremental predictive role",
            incremental
            + " "
            + duo(
                lambda m: "graph gain over the frozen baseline "
                + effect(nat[m]["baseline_gain"])
                + " pp, over the strength null "
                + effect(nat[m]["null_gain"])
                + " pp"
            ),
        )
    )
    answers.append(
        (
            "4 · Localization",
            "After removing source, destination and ordered community effects, the edge residual accounted for "
            + " and ".join(
                SHORT[m] + " " + pct(s[m]["components"]["edge"]["magnitude_share"]) for m in MODELS
            )
            + " of the mean absolute-term share. It spans 3,920 of 4,096 dimensions. After dividing by rank, mean residual minus additive agreement per dimension was "
            + " and ".join(
                SHORT[m]
                + " "
                + ci(
                    d["mesoscale"][m]["dimension_adjustment"]["edge_minus_other_per_dimension"][
                        "node"
                    ],
                    3,
                    1e6,
                )
                for m in MODELS
            )
            + " ×10⁻⁶. This exploratory comparison shows how the size of the residual space affects the interpretation of its total.",
        )
    )
    answers.append(
        (
            "5 · Bridge information",
            "Adjusted association of participation with a cue's signed contribution was "
            + " and ".join(SHORT[m] + " " + ci(role(m)) for m in MODELS)
            + ". The adjustment uses neutral probability, frequency and semantic covariates. Offering the 16 highest-participation probes changed accuracy relative to 16 random probes by "
            + " and ".join(
                SHORT[m] + " " + effect(bridge(m)["paired_vs_random"]) + " pp" for m in MODELS
            )
            + ".",
        )
    )
    answers.append(
        (
            "6 · Community robustness",
            "The family-paired change in rewrite cosine from edge to community averages was "
            + " and ".join(
                SHORT[m] + " " + ci(s[m]["communities"]["paired_minus_edge"]) for m in MODELS
            )
            + ". Relative to size- and strength-matched groups, the genuine advantage was "
            + " and ".join(
                SHORT[m] + " " + ci(s[m]["communities"]["paired_minus_strength"]) for m in MODELS
            )
            + ".",
        )
    )
    answers.append(
        (
            "7 · Evolution across intervening exchanges",
            duo(
                lambda m: f"had {t[m]['complete']} fully eligible trajectories and graph recovery at lags 0 and 64 of "
                + pct(t[m]["curves"][0]["complete"]["graph_accuracy"])
                + " and "
                + pct(t[m]["curves"][-1]["complete"]["graph_accuracy"])
            )
            + " This small subset supports discrete comparisons. It has little power to distinguish families of continuous decay laws.",
        )
    )
    answers.append(
        (
            "8 · Probe and sample efficiency",
            duo(
                lambda m: "recovered "
                + pct(bridge(m)["accuracy"])
                + " with 16 offered bridge probes and "
                + pct(fin[m]["budgets"]["256"]["neighbor_regularized"]["graph_accuracy"])
                + " with 256 smoothed draws per cue and history. The paired gain from neighbor smoothing over neutral smoothing was "
                + effect(
                    fin[m]["budgets"]["256"]["neighbor_regularized"]["gain_vs_neutral_smoothing"]
                )
                + " pp"
            ),
        )
    )
    answers.append(
        (
            "9 · Generalization across architectures",
            "Both checkpoints were evaluated on the same fresh conceptual vocabulary and family design. "
            + incremental
            + " "
            + duo(
                lambda m: "target accuracy with the other model's operator and source measurements was "
                + pct(cov[m]["transfer"]["other_source_and_operator"]["accuracy"])
            )
            + " Common recovery on two models does not establish universal latent geometry.",
        )
    )
    answers.append(
        (
            "10 · Text and contextual access",
            duo(
                lambda m: "recovery after restricting cue rows to nonliteral and semantically distant concepts was "
                + pct(ctl[m]["controls"]["text"]["distant_nonliteral_recovery"])
            )
            + " The measured priors and recency features are incomplete accounts of priming. The original conversation stays visible to the subject, so persistent private memory is unidentifiable.",
        )
    )
    answers.append(
        (
            "11 · Mathematical contribution",
            "A weighted, masked and rank-robust orthogonal decomposition partitions cross-wording reproducibility exactly. The disjoint-cue margin has a connected-triple expansion and an explicit missing-mass bound. A constant-row predictor supplies a constructive counterexample to inferring topology from recovery alone.",
        )
    )
    if h2:
        claim = (
            "Selected genuine links beat both validated alternatives under the registered thresholds on "
            + ", ".join(SHORT[m] for m in h2)
            + "."
        )
    elif h1:
        claim = (
            "Changes on some concepts forecast an independent order assignment on hidden concepts for "
            + affirmative
            + ", with an explicit empirical limit on the incremental value of genuine links."
        )
    else:
        claim = "The fixed-cohort comparison directly measures the limits of disjoint-cue extrapolation and isolates which levels contribute to compositional agreement."
    answers.append(
        (
            "12 · Empirical contribution",
            claim
            + " The archive preserves complete directed named probabilities and their complements for independent reanalysis.",
        )
    )
    paper = (
        "A narrowly framed positive predictive topology study is warranted for the architecture(s) meeting H2, with the observed effect sizes and matched-control limits."
        if h2
        else "A network-science methods or limitations paper is defensible. A central claim that genuine connectivity is necessary or consistently improves held prediction is unsupported by the registered comparison."
    )
    answers.append(("13 · Readiness for a paper", paper))
    answers.append(
        (
            "14 · Limits of the claims",
            "The measurements do not identify a discrete personality, human psychological state, a causal message-passing mechanism, a hidden state that survives removal of visible context, or dense semantic structure outside the named events. The selected counterexamples and strongest triples illustrate measured behavior and cannot estimate its prevalence.",
        )
    )
    emit("answers_one", "".join(panel(*row) for row in answers[:7]))
    emit("answers_two", "".join(panel(*row) for row in answers[7:]))
    c = cases["qwen"][0]
    v = c["triple"]
    emit(
        "example",
        para(
            "The preassigned Qwen example "
            + c["family"]
            + " paired "
            + " and ".join(c["topics"])
            + ". In one partition the largest-magnitude triple connected withheld "
            + v["target"]
            + ", observed "
            + v["source"]
            + ", and response "
            + v["response"]
            + f". The fitted weight was {v['weight']:.3f} and the neutral probability from {v['target']} to {v['source']} was {100 * v['neutral_edge']:.1f}%. The observed change was {v['source_change']:+.4f}. Combining all observed cues predicted {v['predicted']:+.5f} for the withheld edge, which measured {v['target_change']:+.5f} in square-root coordinates. Qwen reversed the family decision. Phi recovered the same family's order even though its largest individual triple also had the wrong sign."
        ),
    )
    bad = ""
    for m in MODELS:
        a = elem(cases[m], "role", "most_reversed")
        b = elem(cases[m], "role", "community_over_edge")
        bad += para(
            f"{SHORT[m]}'s strongest negative margin was {a['margin'] * 1e6:+.2f} ×10⁻⁶ in {a['family']} ({' and '.join(a['topics'])}). Its best post-hoc community-over-edge case was {b['family']}, with community cosine {b['community_r']:.3f} and full-edge cosine {b['edge_r']:.3f}."
        )
    emit("negative_example", bad)
    released = fetch("heldout_open")
    f = fetch("freeze")
    integ = fetch("integrity")
    sensitivity_rows = []
    for key, label in (
        ("lower_prior_similarity", "Below the prior-theme cutoff"),
        ("all_english", "All-English exchanges"),
        ("nemo_source", "NeMo-authored source cards"),
        ("small_source", "Qwen-1.5B-authored source cards"),
        ("same_domain", "Topics from one domain"),
        ("different_domain", "Topics from different domains"),
    ):
        row = [label]
        for m in MODELS:
            subset = integ["models"][m]["eligible_strata"][key]
            row.extend([subset["n"], effect(subset)])
        sensitivity_rows.append(row)
    emit(
        "material_sensitivity",
        table(
            [
                "Material subset",
                "Qwen n",
                "Qwen recovery % [95% CI]",
                "Phi n",
                "Phi recovery % [95% CI]",
            ],
            sensitivity_rows,
            "Yrlrl",
        ),
    )
    text = para(
        f"The protocol opening was recorded at {released['utc']} after matching local and remote main at {released['remote_main'][:12]}. The manifest binds {len(f['operands'])} inputs before the first evaluation association measurement."
    )
    for m in MODELS:
        audit = integ["models"][m]
        pr = read(OUT / "precision" / m / "N032.json")
        masks = audit["complete_target_mask_audit"]
        eng = audit["eligible_strata"]["all_english"]
        comparisons = d["independent_audit"]["models"][m]["repeat_scores"]
        preserved = sum(
            z["original_orientation"] == z["repeat_orientation"] for z in comparisons.values()
        )
        text += para(
            f"{SHORT[m]} held repeat-packing maximum absolute difference {pr['full_group_error']:.2g}, independent direct error {pr['direct_error']:.2g}. Repacking preserved {preserved}/{len(comparisons)} selected observer orientations on the preassigned N032 replicate. All acquired rows conserved probability within {audit['maximum_conservation_error']:.2g}. All {masks['comparisons']} candidate-by-partition forecasts survived replacement of both writers' target rows with invalid values in a separate development check. The preregistered all-English sensitivity retained {eng['n']} eligible families and scored {pct(eng)}."
        )
    emit("release", text)
    edge_rows = []
    repack = []
    for m in MODELS:
        sensitivity = integ["models"][m]["edge_sign_precision"]
        scores = sensitivity["direction_above_floor"]
        edge_rows.append(
            [
                SHORT[m],
                str(sensitivity["families_with_resolved_edges"]),
                pct(sensitivity["fraction_above_floor"]),
                pct(sensitivity["strengthening_fraction"]),
                *[effect(scores[k]) for k in ("graph", "baseline", "null")],
            ]
        )
        repeat = sensitivity["evaluation_repack"]
        repack.append(
            f"{SHORT[m]} repeated {100 * repeat['agreement_all']:.2f}% of all measured edge signs and "
            f"{num(repeat['agreement_above_floor'], 2, 100)}% of those above the floor"
        )
    emit(
        "edge_precision",
        table(
            [
                "Model",
                "Families",
                "Retained",
                "Increasing",
                "Graph % [CI]",
                "Baseline % [CI]",
                "Null % [CI]",
            ],
            edge_rows,
            "lrccYYY",
        )
        + caption(
            "Retained and increasing percentages average within each eligible family. The latter is conditional on exceeding the floor. Forecast accuracy counts strict directional agreement. Brackets are 95% whole-family bootstrap intervals."
        )
        + para(
            "On the independent second packing of the assigned N032 example, "
            + ". ".join(repack)
            + "."
        ),
    )
    resources = []
    for m in MODELS:
        audit = integ["models"][m]
        for key, name in (
            ("core", "Primary"),
            ("within", "Within-topic order"),
            ("lags", "Additional lags"),
        ):
            lane = audit["lanes"][key]
            resources.append(
                (
                    SHORT[m],
                    name,
                    str(lane["families"]["evaluation"]),
                    str(lane["histories_by_split"]["evaluation"]),
                    f"{lane['seconds_by_split']['evaluation'] / 3600:.2f}",
                    f"{lane['compact_array_bytes_by_split']['evaluation'] / 2**20:.1f}",
                )
            )
    emit(
        "acquisition_cost",
        table(
            ["Model", "Measurement", "Families", "Histories", "Hours", "MiB"], resources, "lYrrrr"
        )
        + caption(
            "Family wall time covers acquisition and in-family storage on the dedicated external GPU. It excludes loading models, development, fitting, independent precision repeats and direct word generation. MiB counts compressed scientific arrays. Model and timing metadata are additional."
        )
        + para(
            "Peak allocated device memory across the original acquisition lanes was "
            + " and ".join(
                f"{SHORT[m]} {integ['models'][m]['maximum_peak_allocated_mib'] / 1024:.2f} GiB"
                for m in MODELS
            )
            + ". The additional lags reuse the primary lag-eight measurement. These overlapping families contribute one independent unit each to the primary test."
        ),
    )
