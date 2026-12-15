"""The seventeen scientific conclusions and a compact numeric summary from recorded estimates."""

from phase7_report import *


def main():
    import csv

    p = read("primary")["models"]
    s = read("structure")["models"]
    se = read("semantics")["models"]
    pop = read("population")["models"]
    change = read("mechanisms_fresh")["models"]
    compress = read("compression_fresh")["rows"]
    transfer = read("transfer_fresh")["rows"]
    temp = read("temporal")["models"]
    budgets = read("bitmatched_fresh")["models"]
    maths = read("mathematics")
    get = lambda m, name, k: next(
        r
        for r in compress
        if r["model"] == m
        and r["method"] == name
        and r["k"] == k
        and r["lane"] == "same_cues"
    )
    dyn = lambda m, k: next(
        r for r in change[m]["rows"] if r["k"] == 8 and r["mechanism"] == k
    )
    xp = lambda m, r, k: next(
        q
        for q in transfer
        if q["source"] == m and q["regime"] == r and q["method"] == k
    )
    percent = lambda a: f"{100 * a:.1f}%"
    paired = lambda func: ", ".join(names[m] + " " + func(m) for m in mods)
    h1 = paired(
        lambda m: f'{100 * p[m]["natural"]["methods"]["population"]["accuracy"]["mean"]:.2f}%'
        + " ("
        + ("supported" if p[m]["natural"]["h1"]["supported"] else "unconfirmed")
        + ")"
    )
    h2 = paired(
        lambda m: ("supported" if p[m]["natural"]["h2"]["supported"] else "unconfirmed")
        + ", paired cosine gain over matched "
        + f"{p[m]['natural']['h2']['components']['matched']['angular_gain']['mean']:+.3f}"
    )
    typed = []

    def add(q, a):
        typed.append(dict(number=len(typed) + 1, question=q, assessment=a))

    add(
        "Are the association networks effectively sparse?",
        "Yes within the named support. Top-five responses account for "
        + paired(lambda m: percent(s[m]["stats"]["top5"]["mean"]))
        + " of conditional mass. The square captures "
        + paired(lambda m: percent(s[m]["stats"]["capture"]["mean"]))
        + " of all probability.",
    )
    add(
        "Are contextual changes sparse, low-rank or population-structured?",
        "Energy is concentrated. Ninety percent of square-root order energy takes "
        + paired(
            lambda m: f"{s[m]['concentration']['order_sqrt']['edges'][2]['mean']:.1f} edges, {s[m]['concentration']['order_sqrt']['singular_modes'][2]['mean']:.1f} modes"
        )
        + ". Fixed-role interactions explain a limited cross-wording component at eight roles.",
    )
    add(
        "Can statistically meaningful directed populations be identified?",
        "Yes as finite predictive approximations to the absolute conditional law. Mixed 16-group fits minimized archival validation squared Hellinger loss ("
        + paired(lambda m: val(pop[m]["selected"]["validation_h2"]))
        + "). Other assignments and resolutions can remain statistically compatible.",
    )
    add(
        "Do source and destination roles differ?",
        "For separate eight-role fits, source versus destination adjusted Rand was "
        + paired(lambda m: val(se[m]["groups"]["co_dc_8"]["role_agreement"]["ari"]))
        + ". A cue's position need not coincide with its generated-word role.",
    )
    add(
        "Do semantics or structural roles explain the groups?",
        "The populations are defined by outgoing or incoming profiles. Cue-role adjusted mutual information with the constructed semantic themes was "
        + paired(
            lambda m: val(
                se[m]["groups"]["co_dc_8"]["source"]["comparisons"]["thematic"]["ami"]
            )
        )
        + ". Held-neutral profile similarity and thematic or embedding overlap measure different contributions in this deliberately grouped vocabulary.",
    )
    add(
        "Do histories change roles or interactions?",
        "Cross-wording cosine at eight roles was "
        + "/".join(val(dyn(m, "A")["cos"]["mean"]) for m in mods)
        + " for changing interactions, "
        + "/".join(val(dyn(m, "B")["cos"]["mean"]) for m in mods)
        + " for changing memberships and "
        + "/".join(val(dyn(m, "D")["cos"]["mean"]) for m in mods)
        + " for changing propensities (Qwen/Phi). The residual edge contribution to cross-wording covariance was "
        + paired(lambda m: sci(change[m]["allocation"]["factors"]["edge_residual"]["covariance"]["mean"])
                 + " of " + sci(change[m]["allocation"]["total_cross_wording"]["mean"]))
        + ".",
    )
    add(
        "How much contextual information survives compression?",
        "From 4,096 to 64 dynamic coordinates, co-block same-cue recovery was "
        + paired(lambda m: percent(get(m, "co_dc", 8)["accuracy"]))
        + ". The prespecified five-point noninferiority margin was "
        + ", ".join(("met" if get(m, "co_dc", 8)["lower_one_sided"] >= -0.05 else "missed")
                    + " on " + names[m] for m in mods)
        + ". This is storage after full measurement.",
    )
    add(
        "Do populations beat conventional dimension reduction?",
        "At 64 dynamic coordinates, PCA recovered "
        + paired(lambda m: percent(get(m, "pca", 8)["accuracy"]))
        + " compared with the co-block estimates above. At the same 384 shared bits as eight hard roles, one training-selected response per cue retained "
        + paired(lambda m: percent(budgets[m]["methods"]["word_coordinate"]["accuracy"]))
        + " accuracy.",
    )
    add(
        "Can changes be predicted between subnetworks with no common words?",
        "Registered population recovery was "
        + h1
        + ". The matched word-level ridge reached "
        + paired(
            lambda m: percent(
                p[m]["natural"]["methods"]["conventional"]["accuracy"]["mean"]
            )
        )
        + ". These family orientation tasks aggregate many coupled edge changes.",
    )
    add(
        "Do genuine populations beat randomized controls?",
        "The registered conjunction was "
        + h2
        + ". Each decision also compares the word-level ridge and applies a positive practical margin.",
    )
    add(
        "Does compression improve cross-architecture transfer?",
        "Zero-shot raw recovery was "
        + paired(lambda m: percent(xp(m, "zero_shot", "raw_sqrt")["accuracy"]["mean"]))
        + " in source-to-other order. Neutral-aligned eight-role recovery was "
        + paired(
            lambda m: percent(xp(m, "neutral_alignment", "co_dc")["accuracy"]["mean"])
        )
        + ". Paired accuracy differences in percentage points versus raw transfer were "
        + paired(
            lambda m: "{mean:+.1f} [{lo:+.1f}, {hi:+.1f}]".format(
                **{k: 100*xp(m, "neutral_alignment", "co_dc")["difference_vs_raw"][k] for k in ("mean","lo","hi")}
            )
        )
        + ". Each interval resamples the same families across the two representations.",
    )
    add(
        "Are population-specific temporal dynamics reproducible?",
        "The rolling forecasts held out "
        + paired(lambda m: str(len(temp[m]["test"])))
        + " complete families. The paired four-state prediction-minus-persistence MSE was "
        + paired(
            lambda m: sci(
                temp[m]["forecast"]["state_space_4"]["paired_vs_persistence"]["mean"]
            )
        )
        + ". This cohort cannot establish a reliable population-specific relaxation law.",
    )
    add(
        "Which mathematical results are established?",
        "The hard co-block KL equals lost cue-response mutual information. A null-space condition characterizes identifiable withheld linear forecasts. Positive scales preserve normalized directions. Averaged telescoping factors conserve fitted change including cross terms. Absolute step kernels vanish in L1, and normalization alone does not yield uniform integrability.",
    )
    add(
        "How do the model networks relate to human association norms?",
        "Directed EAT edge-rank correlation was "
        + paired(lambda m: val(se[m]["human"]["qap_unrestricted"]["observed"]))
        + ". The within-theme permutation estimates test dependence beyond the purposefully selected themes. SWOW additionally supplies aggregate entropy and response-popularity comparisons. These are static external measures.",
    )
    add(
        "What is the strongest network-science contribution?",
        "A finite, row-constrained comparison of word and population representations under an endpoint-disjoint intervention, including a numerical audit showing that a degenerate control can manufacture apparent topology advantage.",
    )
    add(
        "Is there enough evidence for a strong conference paper?",
        "There is a defensible focused submission on the assay, representation comparison and controls. Its strength depends on presenting the competitive conventional and randomized results alongside the population findings. General population superiority warrants additional independent evidence.",
    )
    add(
        "What remains unsupported?",
        "Universal semantic populations, a dominant changing-block mechanism, general superiority of topology, cross-model or human psychological equivalence, permanent memory and a nontrivial vocabulary-size limit remain unsupported by this two-checkpoint instrument.",
    )
    pages = []
    for k, row in enumerate(typed):
        if k in (0, 6, 12):
            pages.append(
                r"\page{Scientific assessment}{"
                + (
                    "Structure and explanation"
                    if k == 0
                    else (
                        "Compression, prediction and transfer"
                        if k == 6
                        else "Mathematics, external validity and publication"
                    )
                )
                + "}"
            )
        pages.append(
            r"\subsection*{"
            + str(row["number"])
            + ". "
            + esc(row["question"])
            + "}\n"
            + esc(row["assessment"])
        )
    put("scientific_questions", "\n\n".join(pages))

    def write(path, rows):
        with path.open("w", newline="") as h:
            wr = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
            wr.writeheader()
            wr.writerows(rows)

    write(out / "tables/scientific_assessment.csv", typed)
    rows = []
    for m in mods:
        src = p[m]["natural"]
        sc = src["methods"]
        for k, v in sc.items():
            rows.append(
                dict(
                    subject=m,
                    experiment="endpoint_disjoint",
                    method=k,
                    n=src["n"],
                    mean=v["accuracy"]["mean"],
                    lo=v["accuracy"]["lo"],
                    hi=v["accuracy"]["hi"],
                    cosine=v["cos"]["mean"],
                )
            )
        same_cue = {k: get(m, k, size) for k, size in (("full_sqrt", 64), ("co_dc", 8), ("pca", 8))}
        same_cue["word_coordinate"] = budgets[m]["methods"]["word_coordinate"]
        for k, v in same_cue.items():
            rows.append(
                dict(
                    subject=m,
                    experiment="same_cue",
                    method=k,
                    n=v["n"],
                    mean=v["accuracy"],
                    lo=v["ci"][0],
                    hi=v["ci"][1],
                    cosine=v["cosine"],
                )
            )
    write(out / "tables/phase7_summary.csv", rows)


if __name__ == "__main__":
    main()
