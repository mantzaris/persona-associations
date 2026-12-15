"""Assemble numerical tables and the internal assessment from compact scientific analysis files."""

from .print_support import *


def literature():
    papers = read(DATA / "literature.json")
    details = read(DATA / "publication_details.json")
    assert {p["key"] for p in papers} == set(details)
    chunks = (papers[:4], papers[4:8], papers[8:12], papers[12:16], papers[16:])
    heads = (
        "Human association and retrieval",
        "Multilayer and language-model networks",
        "Geometry and directed communities",
        "Roles, nulls and graph reconstruction",
        "Context, associative memory and missing links",
    )
    implications = (
        (
            "From association strength to change",
            "For a cue such as key, lock may be a frequent response across many contexts. That frequency describes the neutral edge. The present outcome is the signed change in that edge when the same conversation turns change order. Matching its change across two wordings uses the same cue twice. Predicting it from other cue rows asks whether different parts of the network change together.",
        ),
        (
            "Using a shared response vocabulary",
            "A common word list lets the observed cue rows and hidden cue rows describe a change in the same response, such as music. A global increase in that word can yield correct order recovery even with unrelated cue neighbors. A destination-mean observer tests this account. Direct word sampling separately measures how much of the probability signal a finite list of responses can resolve.",
        ),
        (
            "Comparing levels of organization",
            "A matrix of distances between histories can repeat while different concept edges carry those distances in each wording. The disjoint-cue test retains the word labels. Community averages ask a second question about scale. Comparing genuine groups with groups of the same sizes and similar strengths tests how much agreement survives ordinary averaging.",
        ),
        (
            "Testing the graph prior",
            "Interpolation succeeds when the measured change varies sufficiently smoothly across the chosen links. The study compares that assumption with supervised regression and with the same interpolation rule on randomized links. A concept with high participation qualifies as an informative probe only to the extent that its prospective selection improves the measured forecast at a comparable budget.",
        ),
        (
            "What the observer must predict",
            "Each probe branches directly from its matched conversation. An earlier probe response cannot prime the next cue in the assay. The neutral links are already measured and most directed cells have positive mass. The unknown quantity is how a hidden row changes after reordering. Successful prediction would establish shared behavioral variation under visible context and leave its internal implementation open.",
        ),
    )
    text = ""
    for j, items in enumerate(chunks):
        text += page("Literature comparison", heads[j])
        rows = []
        for p in items:
            rows.append(
                [
                    (
                        p["authors"].split(",")[0] + " et al."
                        if "," in p["authors"]
                        else p["authors"]
                    )
                    + f" ({details[p['key']]['year']})",
                    p["representation"] + ". " + p["finding"],
                    p["limitation"],
                    p["test"],
                ]
            )
        text += table(
            [
                "Study",
                "Representation and evidence",
                "Scope limitation",
                "Falsifiable extension here",
            ],
            rows,
            "YYYY",
        )
        text += panel(*implications[j])
    emit("literature", text)
    refs = ""
    for i in range(0, len(papers), 10):
        refs += page("Original literature", "References" + (" continued" if i else ""))
        for p in papers[i : i + 10]:
            ref = details[p["key"]]
            date = str(ref["year"])
            if "online_year" in ref:
                date += f", online {ref['online_year']}"
            refs += (
                r"\textbf{"
                + esc(p["authors"] + " (" + date + ")")
                + "}. "
                + r"\href{"
                + p["url"]
                + "}{"
                + esc(ref["title"])
                + "}. "
                + r"\emph{"
                + esc(ref["venue"])
                + "}, "
                + esc(ref["location"])
                + "."
            )
            if "doi" in ref:
                refs += r" \textcolor{quiet}{\small DOI " + esc(ref["doi"]) + "}."
            refs += "\\par\n"
    emit("references", refs)


def development(d):
    cov = d["covariates"]
    st = d["structure"]
    pilot = []
    coverage = []
    screens = []
    selection = []
    powtext = ""
    for k in ("legacy64", "n64", "n128", "n256"):
        row = ["Legacy 64" if k == "legacy64" else k[1:]]
        rec = [read(OUT / "pilots" / m / (k + ".json")) for m in MODELS]
        row.extend(num(q["mean_mass"], 1, 100) for q in rec)
        row.extend(
            "—"
            if k == "legacy64"
            else num(cov[m]["matched_cue_coverage"][k[1:]]["common_cues_all_columns"], 1, 100)
            for m in MODELS
        )
        row.extend(num(q["seconds_per_history"], 1) for q in rec)
        pilot.append(row)
    emit(
        "pilots",
        table(
            [
                "Concepts",
                "Qwen mass %",
                "Phi mass %",
                "Qwen matched %",
                "Phi matched %",
                "Qwen secs",
                "Phi secs",
            ],
            pilot,
        ),
    )
    for m in MODELS:
        v = st[m]["coverage"]
        coverage.append(
            [
                SHORT[m],
                pct(v["square"]),
                pct(v["rectangle"]),
                pct(v["self"]),
                pct(cov[m]["top_named_stability"]),
            ]
        )
        js = read(OUT / "features" / ("screen_" + m + ".json"))["diagnostics"]
        for name, jsr in js.items():
            screens.append(
                [
                    "Qwen3" if m == "qwen" else "Phi",
                    name,
                    num(jsr["sensitivity"], 1, 100),
                    num(jsr["specificity"], 1, 100),
                    "Qualified" if jsr["qualified"] else "Diagnostic",
                ]
            )
        fit = read(OUT / "calibration" / (m + ".json"))
        ch = fit["choices"]
        for k in ("graph", "baseline", "null"):
            row = elem(fit["rows"], "key", ch[k])
            selection.append(
                [
                    SHORT[m],
                    k,
                    lab(ch[k]),
                    num(row["validation_accuracy"], 1, 100),
                    pval(row["tie_limit"]),
                ]
            )
        pw = fit["validation_power"]
        powtext += para(
            f"{SHORT[m]} had {fit['development_n']} eligible training and {fit['validation_n']} validation families. Validation discordance with the baseline and null was {100 * pw['paired']['baseline']['discordance']:.1f}% and {100 * pw['paired']['null']['discordance']:.1f}%."
        )
    bounds = fetch("coverage")
    observed = " ".join(
        f"{SHORT[m]} had {bounds[m]['assured_positive']} necessarily positive and {bounds[m]['assured_negative']} necessarily negative full-alphabet raw margins among {bounds[m]['conditional_n']} families under conservative residual-bin bounds."
        for m in MODELS
    )
    emit(
        "coverage",
        table(
            ["Model", "Square mass", "Rectangle mass", "Self probability", "Stable top named word"],
            coverage,
        )
        + caption(
            observed
            + " A same-cue vector comparison had rewrite order accuracy of "
            + " and ".join(
                SHORT[m] + " " + pct(bounds[m]["same_cue_vector"]["accuracy"]) for m in MODELS
            )
            + ". It pairs the same named rows across writers and therefore answers a different prediction question."
        ),
    )
    emit("screens", table(["Reviewer", "Task", "Sensitivity %", "Specificity %", "Use"], screens))
    emit(
        "development",
        table(["Model", "Role", "Frozen method", "Validation %", "Tie floor"], selection, "llYrr"),
    )
    cases = read(OUT / "calibration/power.json")
    sel = [r for r in cases if r["n"] == 160 and r["discordance"] == 0.25]
    line = ", ".join(f"{100 * r['power']:.1f}% for a {100 * r['gain']:.0f}-point gain" for r in sel)
    emit(
        "power",
        caption(
            "At 25% discordance, the single-comparison pilot gave "
            + line
            + ". Power for superiority over both competitors can be lower. "
            + powtext.replace("\n", " ").replace(r"\%", "%").strip()
        ),
    )


def primary(d):
    main = d["primary"]
    aud = d["independent_audit"]
    heads = []
    allrows = []
    err = []
    summary = []
    detail = []
    matched = []
    for m in MODELS:
        v = main[m]
        nat = v["populations"]["natural"]
        h1 = nat["h1"]
        h2 = nat["h2"]
        decisions = ["Supported" if h["supported"] else "Unsupported" for h in (h1, h2)]
        heads.append([SHORT[m], nat["n"], effect(nat["graph"]), decisions[0], decisions[1]])
        for k, method in [*v["choices"].items(), ("zero", "zero.raw")]:
            item = v["methods"][method]
            err.append(
                [
                    SHORT[m],
                    k,
                    mean(item["mse"], 3, 1e6),
                    mean(item["margin"], 3, 1e6),
                    mean(item["cosine"]) if k != "zero" else "—",
                    pct(item["direction"]) if k != "zero" else "—",
                ]
            )
        for candidate, controls in v["matched_graphs"].items():
            matched.append(
                [
                    SHORT[m],
                    lab(candidate),
                    pct(v["methods"][candidate]["accuracy"]),
                    effect(controls["strength_null_gain"]),
                    effect(controls["label_shuffle_gain"]),
                ]
            )
        summary.append(
            f"{SHORT[m]} recovered {pct(nat['graph'])} of natural families, compared with {pct(nat['baseline'])} for its independent non-network competitor and {pct(nat['null'])} for the strength-preserving null."
        )
        detail.extend(
            [
                [SHORT[m], "H1", pval(h1["p"]), pval(h1["adjusted_p"]), decisions[0]],
                [SHORT[m], "H2", pval(h2["p"]), pval(h2["adjusted_p"]), decisions[1]],
            ]
        )
        for k in ("baseline", "null"):
            t = h2[k]
            allrows.append(
                [
                    SHORT[m],
                    k,
                    effect(nat[k + "_gain"]),
                    f"{t['positive']}/{t['negative']}/{t['ties']}",
                    pval(t["p"]),
                ]
            )
    both = [main[m]["populations"]["natural"]["h2"]["supported"] for m in MODELS]
    conclusion = (
        "Both architectures met the full topology-superiority criterion."
        if all(both)
        else "One architecture met the full topology-superiority criterion. The incremental result is architecture-dependent."
        if any(both)
        else "Neither architecture met the registered criterion for a practically meaningful advantage of genuine topology over both controls."
    )
    emit(
        "executive",
        para(
            "Each reference graph was built from independently measured neutral histories. We hid half the cue nodes and used observed changes in a different wording to predict the missing rows. The unit of inference was a new conversation topic family."
        )
        + para(" ".join(summary))
        + panel("Incremental contribution", conclusion)
        + para(
            "The direction of an individual withheld edge change was predicted correctly on "
            + " and ".join(
                SHORT[m] + " " + pct(main[m]["methods"][main[m]["choices"]["graph"]]["direction"])
                for m in MODELS
            )
            + " of coordinates. Many weak forecasts can support the aggregate order decision."
        ),
    )
    emit(
        "decisions",
        table(
            ["Model", "Eligible / 160", "Graph % [95% CI]", "H1 over chance", "H2 over both"],
            heads,
            "lrYll",
        ),
    )
    emit(
        "primary_detail",
        table(["Subject", "Test", "Raw p", "Holm p", "Decision"], detail)
        + table(
            [
                "Subject",
                "Graph vs.",
                "Paired gain (pp) [95% CI]",
                "Wins / losses / ties",
                "Component p",
            ],
            allrows,
            "llYlr",
        ),
    )
    emit(
        "operator_controls",
        table(
            [
                "Model",
                "Transport rule",
                "Accuracy",
                "Gain vs. same rule on strength null (pp)",
                "Gain vs. shuffled concepts (pp)",
            ],
            matched,
            "lYlYY",
        ),
    )
    emit(
        "magnitude",
        table(["Model", "Observer", "MSE ×10⁶", "Margin ×10⁶", "Cosine", "Direction correct"], err)
        + para(
            "Direction correct requires a matching coordinate sign. The zero forecast supplies a squared-error reference and makes no directional prediction. Qwen's fitted graph modestly lowered error relative to zero change. On Phi the graph often recovered orientation while producing larger squared error than a zero forecast."
        ),
    )
    txt = ""
    for m in MODELS:
        natural, supplied = (main[m]["populations"][k] for k in ("natural", "supplied"))
        counts = natural["accuracy_counts"]
        loo = natural["graph"]["loo"]
        errors = aud["models"][m]["max_margin_error"]
        gain = natural["paired_other_metrics"]["baseline"]["mse"]
        txt += para(
            f"{SHORT[m]} recovered {counts['correct']} families, reversed {counts['reversed']} and tied {counts['tie']}. "
            f"Accuracy was {pct(supplied['graph'])} on all {supplied['n']} families with the anchor supplied, "
            f"and ranged from {100 * loo[0]:.1f}% to {100 * loo[1]:.1f}% when each eligible family was omitted in turn. "
            f"Baseline minus graph squared error ×10⁶ was {ci(gain, 4, 1e6)}. "
            f"Independent margin calculations agreed within {max(errors.values()):.2g}."
        )
    emit("independent", txt)
    return conclusion


def write_primary_tables(main):
    from persona_associations.io import write_rows
    from .common import CFG

    decisions, effects = [], []
    for model, result in main.items():
        natural = result["populations"]["natural"]
        choices = result["choices"]
        for h in ("h1", "h2"):
            record = natural[h]
            decisions.append(
                dict(
                    model=SHORT[model],
                    hypothesis=h.upper(),
                    eligible_families=natural["n"],
                    graph_rule=choices["graph"],
                    unadjusted_p=record["p"],
                    holm_p=record["adjusted_p"],
                    practical_threshold_fraction=CFG["practical_" + h],
                    passed_practical=record["practical"],
                    passed_minimum_n=record["minimum_n"],
                    supported=record["supported"],
                )
            )
        for comp, key in (
            ("chance", "graph"),
            ("baseline", "baseline_gain"),
            ("null", "null_gain"),
        ):
            absolute = comp == "chance"
            vote = natural["h1"] if absolute else natural["h2"][comp]
            estimate = natural[key]
            counts = natural["accuracy_counts"]
            effects.append(
                dict(
                    model=SHORT[model],
                    hypothesis="H1" if absolute else "H2",
                    estimand="graph recovery" if absolute else "paired accuracy gain",
                    graph_rule=choices["graph"],
                    comparator="chance" if absolute else choices[comp],
                    eligible_families=natural["n"],
                    graph_accuracy=natural["graph"]["mean"],
                    comparator_accuracy=0.5 if absolute else natural[comp]["mean"],
                    estimate_fraction=estimate["mean"],
                    ci95_low=estimate["lo"],
                    ci95_high=estimate["hi"],
                    favorable=counts["correct"] if absolute else vote["positive"],
                    unfavorable=counts["reversed"] if absolute else vote["negative"],
                    tied=counts["tie"] if absolute else vote["ties"],
                    one_sided_p=vote["p"],
                )
            )
    write_rows(OUT / "tables/confirmatory_decisions.csv", decisions)
    write_rows(OUT / "tables/confirmatory_effects.csv", effects)


def run(args, device):
    records = {
        n: fetch(n)
        for n in (
            "primary",
            "independent_audit",
            "structure",
            "temporal",
            "finite",
            "controls",
            "robustness",
            "covariates",
            "mesoscale",
        )
    }
    literature()
    development(records)
    write_primary_tables(records["primary"])
    conclusion = primary(records)
    from .report_secondary import populate
    from .atlas_text import atlas
    from .assessment import complete

    populate(records)
    atlas(records)
    complete(records, conclusion)
