"""Secondary numerical results for the experimental report."""

from .print_support import *


def populate(d):
    st, mes, rob, temp, finite, ctrl, cov = (
        d[k]
        for k in (
            "structure",
            "mesoscale",
            "robustness",
            "temporal",
            "finite",
            "controls",
            "covariates",
        )
    )
    comp = []
    additive = []
    com = []
    ro = []
    rr = []
    te = []
    time_words = ""
    sm = []
    si = []
    sample_flows = []
    single_rules = []
    single_budgets = []
    val = ""
    tx = []
    tr = []
    rep = []
    reptxt = ""
    for m in MODELS:
        name = SHORT[m]
        v = st[m]
        x = mes[m]
        for k, r in v["components"].items():
            comp.append(
                [
                    name,
                    k,
                    ci(r["signed"], 2, 1e6),
                    mean(x["dimension_adjustment"]["signed_margin_per_dimension"][k], 3, 1e6),
                    pct(r["energy_share"]),
                    pct(r["magnitude_share"]),
                ]
            )
        additive.append(
            name
            + " "
            + ", ".join(
                k + " " + mean(v["additive_detail"][k], 2, 1e6)
                for k in ("grand", "source", "destination")
            )
        )
        c = v["communities"]
        q = x["partition_observers"]
        com.append(
            [
                name,
                ci(c["paired_minus_edge"]),
                ci(c["paired_minus_strength"]),
                effect(q["strength_matched"]["genuine_minus"]),
            ]
        )
        rows = rob[m]

        def remove(policy, f):
            return next(r for r in rows if r["policy"] == policy and r["fraction"] == f)

        ro.append(
            [
                name,
                *[
                    pct(remove(z, 0.5)["accuracy"])
                    for z in ("random_nodes", "strength", "bridges", "development_contribution")
                ],
                pct(x["retrospective_top_contributor"]["accuracy"]),
            ]
        )
        partial = cov[m]["partial_role"]
        r2 = v["role_associations"]["participation"]
        rr.append(
            [
                name,
                ci(r2["signed_contribution"]),
                ci(partial["participation"]["signed_contribution"]),
                ci(partial["participation"]["held_prediction_mse"]),
            ]
        )
        v = temp[m]
        by_time = {r["lag"]: r["complete"] for r in v["curves"]}
        for t in (0, 8, 64):
            z = by_time[t]
            te.append(
                [
                    name,
                    t,
                    v["complete"],
                    ci(z["TV"], 4),
                    pct(z["graph_accuracy"]),
                    mean(z["rewrite_community"]),
                ]
            )
        at_64 = v["curves"][-1]["available"]["graph_accuracy"]
        time_words += para(
            f"{name} recovered {pct(at_64)} of {at_64['n']} eligible families at lag 64 when eligibility was assessed at that lag alone."
        )
        if v["forecasts"]:
            ranking = sorted(v["forecasts"].items(), key=lambda item: item[1]["test_mse"]["mean"])
            low = ranking[0]
            constant = v["forecasts"]["constant"]
            time_words += para(
                f"{name} had {len(v['train'])} training and {len(v['test'])} test families. The lowest held error for displacement relative to lag zero was {low[0].replace('_', ' ')} ({mean(low[1]['test_mse'], 4)} squared units). The constant forecast gave {mean(constant['test_mse'], 4)}."
            )
        else:
            time_words += para(
                f"{name} lacked an eligible train/test split across all lags. The release reports every available-case trajectory."
            )
        fv = finite[m]
        for budget in (1, 4, 16, 64, 256):
            z = fv["budgets"][str(budget)]
            if budget in (1, 16, 256):
                raw = z["empirical"]
                prior = z["neutral_prior"]
                sample_flows.append(
                    [
                        name,
                        budget,
                        mean(raw["sampled_edge_cosine"]),
                        mean(raw["sampled_flow_cosine"]),
                        ci(raw["sampled_flow_minus_matched"]),
                        ci(prior["sampled_flow_minus_matched"]),
                    ]
                )
            sm.append(
                [
                    name,
                    budget,
                    *[
                        pct(z[t]["graph_accuracy"])
                        for t in ("empirical", "neutral_prior", "neighbor_regularized")
                    ],
                    mean(z["neutral_prior"]["edge_rank"]),
                    mean(z["neutral_prior"]["one_draw_boundary_ari"]),
                ]
            )
        for ident in ("N016", "N032"):
            samp = read(OUT / "sampling" / m / (ident + ".json"))
            val += f"{name} {ident} {100 * samp['observed_captured']:.1f}% observed vs {100 * samp['expected_captured']:.1f}% expected (z {samp['independent_draw_z']:+.2f}). "
        single = fv["complete_observer"]
        single_rules.append(
            [
                name,
                "Selected graph",
                effect(single["graph_single"]),
                effect(single["graph_minus_vector"]),
            ]
        )
        for key, v in single["other_single_observers"].items():
            single_rules.append(
                [name, lab(key), effect(v["accuracy"]), effect(v["difference_vs_vector"])]
            )
        for b in ("1", "16", "256"):
            v = fv["budgets"][b]["neutral_prior"]
            single_budgets.append([name, b, pct(v["graph_single"]), pct(v["vector_single"])])
        si.append(
            [
                name,
                effect(single["graph_single"]),
                effect(single["non_network_single"]),
                effect(single["vector_single"]),
                pct(single["paired"]),
            ]
        )
        ctl = ctrl[m]["controls"]
        f = ctl["text"]
        nui = ctl["marginals"]
        tx.append(
            [
                name,
                mean(f["zero_mse"], 2, 1e6),
                mean(f["text_mse"], 2, 1e6),
                pct(f["text_only_recovery"]),
                pct(f["distant_nonliteral_recovery"]),
                pct(nui["remove_both"]),
            ]
        )
        cf = cov[m]["transfer"]
        tr.append(
            [
                name,
                cf["common_n"],
                pct(cf["own"]["accuracy"]),
                pct(cf["other_operator"]["accuracy"]),
                pct(cf["other_source_and_operator"]["accuracy"]),
                num(cf["reference_partition_ari"]),
            ]
        )
        hz = ctrl[m]["representations"]
        layers = hz["layers"]
        for l, z in enumerate(layers):
            rep.append(
                [
                    name,
                    ["Quarter", "Middle", "Three quarters", "Final"][l],
                    mean(z["baseline_alignment"]),
                    mean(z["permutation_control"]),
                    ci(z["perturbation_alignment"]),
                    num(z["community_ari"]),
                ]
            )
        last = layers[-1]
        reptxt += para(
            f"{name} fitted the change map on {hz['development']} families and evaluated {hz['evaluation']}. Final-layer mean squared error ×10⁶ was {mean(last['behavioral_predicted_mse'], 2, 1e6)}, compared with {mean(last['behavioral_zero_mse'], 2, 1e6)} for zero. Mean final-layer displacement at the identical factual answer was {mean(hz['identical_positions']['anchor'][-1][0])} in projected units. Final-layer correlation with actual directed probabilities was {mean(last['directed_association_alignment'])} and the top-five outgoing neighborhood Jaccard was {mean(last['outgoing_neighbor_jaccard'])}."
        )
    detailed = []
    for m in MODELS:
        x = mes[m]
        q = x["resolution_seed_slice_ari_quantiles"]
        detailed.append(
            [
                SHORT[m],
                f"{q[2]:.3f} [{q[0]:.3f}, {q[4]:.3f}]",
                num(x["neutral_consensus_ari"]),
                ci(x["top5_neighborhood_jaccard"]),
                ci(x["participation_displacement"]),
            ]
        )
    emit(
        "structure_detail",
        table(
            [
                "Model",
                "Neutral ARI median [range]",
                "Consensus ARI",
                "Outgoing overlap",
                "Absolute role shift",
            ],
            detailed,
        ),
    )
    emit(
        "decomposition",
        table(
            [
                "Model",
                "Component",
                "Signed margin ×10⁶ [95% CI]",
                "Per dimension ×10⁶",
                "Energy share",
                "Absolute-term share",
            ],
            comp,
            "llYcrr",
        )
        + caption(
            "The source/destination, ordered-block and remaining edge spaces have 127, 49 and 3,920 dimensions. The final space has 95.7% of all dimensions. The exploratory per-dimension column divides the signed total by the numerical rank of its component. "
            "The additive node margin splits exactly into three signed contributions in the same units. "
            + ". ".join(additive)
            + "."
        ),
    )
    emit(
        "communities",
        table(
            [
                "Model",
                "Block − edge cosine",
                "Block − strength-matched cosine",
                "Genuine − matched recovery (pp)",
            ],
            com,
        )
        + caption(
            "The flow comparison divides each block sum by its number of possible cue–response pairs. Total and source-mass-normalized flow changes, matched group sizes, alternative resolutions and neutral partition stability are in the mesoscale and structure tables."
        ),
    )
    emit(
        "robustness",
        table(
            [
                "Model",
                "Random half",
                "Strong half",
                "Bridge half",
                "Dev. half",
                "Remove top post hoc",
            ],
            ro,
        )
        + caption(
            "Percent correct after deleting half the concepts and their response columns. The final column deletes one retrospectively selected cue."
        ),
    )
    emit(
        "roles",
        table(
            [
                "Model",
                "Bridge vs. contribution",
                "Adjusted bridge vs. contribution",
                "Adjusted bridge vs. target error",
            ],
            rr,
        )
        + caption(
            "Adjustment removes neutral strengths, entropy, coverage, self-probability, book frequency, semantic similarity, topic proximity and literal mention. Each correlation is within a family across its cues."
        ),
    )
    emit(
        "temporal",
        table(["Model", "Lag", "Complete", "TV [95% CI]", "Recovery", "Block cosine"], te, "lrrYrr")
        + time_words,
    )
    emit(
        "sampling",
        table(
            [
                "Model",
                "Draws",
                "Empirical",
                "Neutral prior",
                "Neighbor smooth",
                "Rank corr.",
                "Boundary ARI",
            ],
            sm,
            "lrYYYYY",
        )
        + caption(
            "Each percentage is disjoint-cue recovery. Rank correlation includes ties. Boundary agreement is a single-draw comparison within the designated repetition. Direct unrestricted generation gave the following named-rectangle mass. "
            + val
        ),
    )
    emit(
        "sampled_flows",
        table(
            [
                "Model",
                "Draws",
                "Edge cosine",
                "Block cosine",
                "Raw block − matched [95% CI]",
                "Prior-smoothed block − matched [95% CI]",
            ],
            sample_flows,
            "lrllYY",
        ),
    )
    emit(
        "single",
        table(
            ["Model", "Graph single %", "Non-network single %", "Vector single %", "Paired graph"],
            si,
        ),
    )
    emit(
        "single_rules",
        table(
            [
                "Model",
                "Single-query observer",
                "Correct % [95% CI]",
                "Paired gain over same-cue vector (pp)",
            ],
            single_rules,
            "lYYY",
        ),
    )
    emit(
        "single_budgets",
        table(["Model", "Draws per cue", "Graph single", "Same-cue vector single"], single_budgets),
    )
    matched_rows = []
    for m in MODELS:
        matched = ctrl[m]["controls"]["within"]["matched"]
        for label, keys, gain in (
            (
                "Order recovery (%)",
                ("blocked_accuracy", "within_accuracy"),
                "blocked_minus_within_accuracy",
            ),
            ("Total variation (%)", ("blocked_tv", "within_tv"), "blocked_minus_within_tv"),
        ):
            matched_rows.append(
                [
                    SHORT[m],
                    label,
                    len(matched["family_ids"]),
                    *[mean(matched[k], 1 if "accuracy" in k else 3, 100) for k in keys],
                    ci(matched[gain], 1 if "accuracy" in gain else 3, 100),
                ]
            )
    emit(
        "within_matched",
        table(
            [
                "Model",
                "Quantity",
                "Joint n",
                "Blocked",
                "Within topic",
                "Paired difference (pp) [95% CI]",
            ],
            matched_rows,
            "llrrrY",
        ),
    )
    text_stuff = ""
    for m in MODELS:
        ctl = ctrl[m]["controls"]
        f = ctl["text"]
        mat = ctl["material"]["phi"]
        text_stuff += para(
            f"{SHORT[m]} retained {mean(f['distant_remaining'], 1)} nonliteral, distant cues on average. Excluding Phi-judged related cues among the four screened probes gave {pct(mat['qualified_relation']['exclude_judged_related'])}. Subtracting the text model's fitted change from both wordings gave {pct(f['residual_recovery'])} recovery. A response-popularity-only perturbation gave {pct(ctl['marginals']['response_only'])}."
        )
    emit(
        "text_controls",
        table(
            [
                "Model",
                "Zero MSE ×10⁶",
                "Text MSE ×10⁶",
                "Text-only recovery",
                "Distant recovery",
                "Row/column removed",
            ],
            tx,
        )
        + text_stuff,
    )
    emit(
        "transfer",
        table(
            [
                "Target",
                "Joint n",
                "Own graph",
                "Other operator",
                "Other source + operator",
                "Reference ARI",
            ],
            tr,
        ),
    )
    emit(
        "representations",
        table(
            [
                "Model",
                "Depth",
                "Behavioral r",
                "Permuted r",
                "Order-change r [95% CI]",
                "Community ARI",
            ],
            rep,
            "llrrYr",
        )
        + reptxt,
    )
