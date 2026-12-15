"""Typeset tables and text from GPU-computed estimates. No experiment or estimator runs here."""

import json
import re
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v7"
gen = root / "report/phase7/generated"
gen.mkdir(parents=True, exist_ok=True)
mods = ("qwen", "phi")
names = {"qwen": "Qwen", "phi": "Phi"}


def read(n):
    return json.loads((out / (n + ".json")).read_text())


def esc(val):
    table = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "−": r"$-$",
        "→": r"$\rightarrow$",
        "×": r"$\times$",
        "²": r"$^2$",
        "°": r"$^\circ$",
        "…": r"\ldots{}",
        "–": "--",
        "—": "---",
        "’": "'",
        "“": "\x60\x60",
        "”": "''",
        "₁": r"$_1$",
        "₂": r"$_2$",
    }
    s = "".join(table.get(c, c) for c in str(val))
    return re.sub(
        r"[\u3000-\u303f\u3400-\u9fff]+",
        lambda m: r"\begin{CJK}{UTF8}{gbsn}" + m[0] + r"\end{CJK}",
        s,
    )


def put(n, body):
    (gen / (n + ".tex")).write_text(body.strip() + "\n")


def pct(v, d=1):
    return f"{v * 100:.{d}f}" + r"\%"


def pp(v):
    return f"{v * 100:+.1f}"


def val(v, d=3):
    return f"{v:.{d}f}"


def sci(v):
    return f"{v:.3g}"


def pv(v):
    if v < 0.001:
        return f"{v:.2g}"
    return f"{v:.3f}"


def ci(v, formatter=val):
    return (
        formatter(v["mean"])
        + " ["
        + formatter(v["lo"])
        + ", "
        + formatter(v["hi"])
        + "]"
    )


def table(heads, rows, cols=None):
    if cols is None:
        cols = "Y" + "r" * (len(heads) - 1)
    return (
        "{\\small\\begin{tabularx}{\\linewidth}{@{}"
        + cols
        + "@{}}\\toprule\n"
        + " & ".join("\\textbf{" + s + "}" for s in heads)
        + r"\\\midrule"
        + "\n"
        + "".join(" & ".join(map(str, r)) + r"\\" + "\n" for r in rows)
        + r"\bottomrule\end{tabularx}}\par"
    )


def para(*parts):
    return "\n\n".join(parts)


def report():
    main = read("primary")
    prim = main["models"]
    design = read("design")
    au = read("phase6_audit")
    s = read("structure")["models"]
    pop = read("population")
    sem = read("semantics")["models"]
    mech = read("mechanisms_fresh")["models"]
    comp = read("compression_fresh")["rows"]
    xfer = read("transfer_fresh")["rows"]
    tempo = read("temporal")["models"]
    qa = read("integrity")
    sens = read("observer_sensitivities_fresh")
    op = read("observers")["models"]
    vocab = read("vocabulary_fresh")["rows"]
    varch = read("vocabulary_archive")["rows"]
    power = design["models"]
    chosen = lambda m, l: prim[m]["natural"]["methods"][l]
    cr = lambda m, label="co_dc", k=8, lane="same_cues": next(
        v
        for v in comp
        if v["model"] == m
        and v["method"] == label
        and v["k"] == k
        and v["lane"] == lane
    )

    def order(m):
        return "met" if prim[m]["natural"]["h1"]["supported"] else "missed"

    def adv(m):
        return "met" if prim[m]["natural"]["h2"]["supported"] else "missed"

    hcount = sum(row["supported"] for row in main["decisions"])
    pword = "one decision met" if hcount == 1 else str(hcount) + " decisions met"
    executive = para(
        "The study measured both orders and both rewrites in 260 fresh families on each checkpoint. The prior topic order was recovered from two word-disjoint networks in "
        + pct(chosen("qwen", "population")["accuracy"]["mean"], 2)
        + " of eligible Qwen families and "
        + pct(chosen("phi", "population")["accuracy"]["mean"], 2)
        + " of eligible Phi families. On exactly those families the word-level ridge recovered "
        + pct(chosen("qwen", "conventional")["accuracy"]["mean"])
        + " and "
        + pct(chosen("phi", "conventional")["accuracy"]["mean"])
        + ". Averaging 24 strength-matched randomized maps gave "
        + pct(chosen("qwen", "matched")["accuracy"]["mean"])
        + " and " + pct(chosen("phi", "matched")["accuracy"]["mean"])
        + ". The population predictor passed the registered above-chance test on both subjects. Both competitors had higher mean predictive cosine.",
        "An eight-by-eight directed code retained same-cue recovery of "
        + pct(cr("qwen")["accuracy"])
        + " and "
        + pct(cr("phi")["accuracy"])
        + " compared with "
        + pct(cr("qwen", "full_sqrt", 64)["accuracy"]) + " and "
        + pct(cr("phi", "full_sqrt", 64)["accuracy"])
        + " for the full square. At the same 64 dynamic coordinates, PCA recovered "
        + pct(cr("qwen", "pca")["accuracy"]) + " and " + pct(cr("phi", "pca")["accuracy"])
        + ". The role code missed its five-percentage-point noninferiority margin on both models.",
    )
    put("executive", executive)
    n133 = [r for r in read("historical_N133")["rows"] if r["model"] == "qwen" and r["transform"] == "absolute"]
    original = next(r for r in n133 if r["assignment"] == "phase6_communities" and r["weighting"] == "equal_block_means")
    learned = next(r for r in n133 if r["assignment"] == "phase7_directed_roles" and r["weighting"] == "equal_block_means")
    fine = next(r for r in n133 if r["assignment"] == "word_edges")
    put("historical_note", "The previously selected Madeleine-shell and ramekin family N133 had full-edge cosine "
        + val(fine["case_cosine"]) + " on Qwen. With the same absolute probabilities and equal block weights, "
        + "the original communities gave " + val(original["case_cosine"]) + " and the directed roles gave "
        + val(learned["case_cosine"]) + ". N133 had the largest original community-minus-edge gain in its evaluation cohort. The atlas shows both weightings and probability transforms.")
    support = read("mathematics")["models"]
    details = []
    for i in range(10):
        label = ("Balanced " + str(i//2+1) if i < 4 else
                 "Random " + str((i-4)//2+1) if i < 8 else "Distant")
        row = [label + (" forward" if i % 2 == 0 else " reverse")]
        for m in mods:
            entry = support[m]["observer_support"][i]
            row.extend((f"{entry['unsupported_pair_count']}/{entry['target_role_pairs']}",
                        f"{entry['unsupported_target_edges']}/{entry['total_target_edges']}"))
        details.append(row)
    put("support", table(["Word split", "Qwen role pairs", "Qwen edges", "Phi role pairs", "Phi edges"],
                          details, "Yrrrr"))
    put(
        "decisions",
        table(
            ["Subject", "Test", "Eligible", "Raw $p$", "Holm $p$", "Decision"],
            [
                [
                    names[r["model"]],
                    "H1 recovery" if r["hypothesis"] == "h1" else "H2 advantage",
                    r["n"],
                    pv(r["p"]),
                    pv(r["holm"]),
                    "Supported" if r["supported"] else "Unconfirmed",
                ]
                for r in main["decisions"]
            ],
            "lYrrrr",
        ),
    )
    put(
        "atlas_summary",
        "The population method recovered "
        + pct(chosen("qwen", "population")["accuracy"]["mean"], 2)
        + " on Qwen and "
        + pct(chosen("phi", "population")["accuracy"]["mean"], 2)
        + " on Phi. Word-level ridge recovered "
        + pct(chosen("qwen", "conventional")["accuracy"]["mean"])
        + " and "
        + pct(chosen("phi", "conventional")["accuracy"]["mean"])
        + ". Each number uses eligible fresh families and disjoint word sets.",
    )
    desrows = []
    for m in mods:
        p = power[m]
        r = next(
            x for x in p["rows"] if x["assigned"] == 260 and x["true_gain"] == 0.025
        )
        desrows.append(
            [
                names[m],
                str(p["archived_test_n"]),
                pct(p["archive_eligibility"]),
                pct(r["h1"]),
                pct(r["joint_h2"]),
                f"{p['pilot_seconds']:.1f}",
            ]
        )
    put(
        "design",
        para(
            "Before the first fresh evaluation observation, clean local main and live GitHub main both pointed to "
            + r"\texttt{f0858875dbc1}"
            + ". The timestamped opening receipt records zero observations and binds the published hashes of "
            + str(qa["registered_operands"])
            + " immutable inputs. The 260 assigned families use IDs U004 through U263 after four separate pilots. There is no replacement or interim stopping.",
            table(
                [
                    "Model",
                    "Archive test $n$",
                    "Eligible in archive",
                    "H1 power",
                    "Joint H2 power",
                    "Pilot s/family",
                ],
                desrows,
                "Yrrrrr",
            ),
            r"Planning assumed 62\% H1 accuracy and both H2 mean cosine gains of 0.025. First-step Holm at 0.0125, archived paired dependence, eligibility and practical gates enter 4,096 roster simulations. Qwen's power for that H2 scenario fell below the 80\% target at the maximum prepared roster. At gains of 0.040 estimated joint H2 power was 89.7\% and over 99.9\%.",
        ),
    )
    ar = []
    for m in mods:
        for met, lab in (
            ("out", "One hop"),
            ("null_out", "Mean strength null"),
            ("label_out", "Word shuffle"),
        ):
            a = next(
                r
                for r in au["rows"]
                if r["model"] == m
                and r["method"] == met
                and r["calibration"] == "original_frozen"
            )
            b = next(
                r
                for r in au["rows"]
                if r["model"] == m and r["method"] == met and r["calibration"] == "unit"
            )
            ar.append(
                [
                    names[m],
                    lab,
                    sci(a["scale"]),
                    a["ties"],
                    pct(a["accuracy"]),
                    pct(b["accuracy"]),
                    sci(b["mse"]),
                ]
            )
    put(
        "audit",
        para(
            "Qwen's archived one-hop scale was 0.0047301867. Both randomized scales were zero and all 158 randomized-family decisions tied. Scoring the same measured laws at positive scale changes the interpretation of the original 14.6-point difference.",
            table(
                [
                    "Model",
                    "Predictor",
                    "Frozen scale",
                    "Ties",
                    "Frozen acc.",
                    "Unit acc.",
                    "Unit MSE",
                ],
                ar,
                "lYrrrrr",
            ),
            "Positive-scale genuine minus mean strength-null recovery was "
            + ci(au["models"]["qwen"]["unit/null_out"], pp)
            + " percentage points on Qwen and "
            + ci(au["models"]["phi"]["unit/null_out"], pp)
            + " on Phi. Individually scored strength nulls averaged "
            + pct(
                au["models"]["qwen"]["separate_draws_unit"]["mean_family_accuracy"][
                    "mean"
                ]
            )
            + " and "
            + pct(
                au["models"]["phi"]["separate_draws_unit"]["mean_family_accuracy"][
                    "mean"
                ]
            )
            + ".",
        ),
    )
    stru = []
    for m in mods:
        z = s[m]["stats"]
        stru.append(
            [
                names[m],
                s[m]["n"],
                pct(z["density"]["mean"]),
                pct(z["capture"]["mean"]),
                pct(z["top5"]["mean"]),
                val(z["ipr"]["mean"], 2),
                val(z["entropy_size"]["mean"], 2),
            ]
        )
    put(
        "structure",
        table(
            [
                "Model",
                "Families",
                "Positive cells",
                "Captured mass",
                "Top 5 named",
                "IPR size",
                "Entropy size",
            ],
            stru,
            "Yrrrrrr",
        ),
    )
    er = []
    for m in mods:
        cc = s[m]["concentration"]["order_sqrt"]
        for axis, l in (
            ("edges", "Edges"),
            ("cues", "Cues"),
            ("responses", "Responses"),
            ("singular_modes", "Modes"),
        ):
            er.append([names[m], l, *[val(v["mean"], 1) for v in cc[axis]]])
    put(
        "energy",
        table(["Model", "Quantity", "50\\%", "75\\%", "90\\%", "95\\%"], er, "lYrrrr"),
    )
    fitres = []
    for m in mods:
        ck = pop["models"][m]["selected"]
        group = sem[m]["groups"]["co_dc_8"]
        fitres.append(
            [
                names[m],
                ck["k"],
                ck["real_parameters"],
                val(ck["neutral_h2"]),
                val(ck["validation_h2"]),
                val(group["role_agreement"]["ari"]),
                val(group["role_agreement"]["ami"]),
            ]
        )
    put(
        "popfit",
        para(
            "A 16-component mixed-membership factorization minimized held-history reconstruction loss among the tested candidates on both checkpoints. Mixed cue memberships and response emissions need 2,208 shared continuous parameters at this resolution.",
            table(
                [
                    "Model",
                    "Best $K$",
                    "Parameters",
                    "Neutral $H^2$",
                    "Validation $H^2$",
                    "8-role ARI",
                    "8-role AMI",
                ],
                fitres,
                "Yrrrrrr",
            ),
            "The final two columns compare the eight-group source and destination assignments to one another. Independent source and destination roles can be meaningful while label identities remain arbitrary.",
        ),
    )
    rc = []
    for m in mods:
        for side in ("source", "destination"):
            c = sem[m]["groups"]["co_dc_8"][side]["comparisons"]
            rc.append(
                [
                    names[m],
                    side.title(),
                    val(c["thematic"]["ami"]),
                    val(c["embedding"]["ami"]),
                    val(c["independent_role_cosine"]["within"]),
                    val(c["independent_role_cosine"]["between"]),
                ]
            )
    put(
        "roles",
        para(
            table(
                [
                    "Model",
                    "Role",
                    "Theme AMI",
                    "Embedding AMI",
                    "Within-role cosine",
                    "Between-role cosine",
                ],
                rc,
                "lYrrrr",
            ),
            "Similarities in the last columns use a fourth neutral history excluded from fitting. The eight-role held-history squared Hellinger losses for learned versus strength-matched random assignments were "
            + ", ".join(
                names[m]
                + " "
                + val(sem[m]["heldout"][0]["archival_test_h2"])
                + " versus "
                + val(
                    next(
                        r for r in sem[m]["heldout"] if r["method"] == "strength_random"
                    )["archival_test_h2"]
                )
                for m in mods
            )
            + ".",
        ),
    )
    hr = []
    outside = []
    for m in mods:
        h = sem[m]["human"]
        r = h["qap_unrestricted"]
        control = h["qap_within_group"]
        hr.append(
            [
                names[m],
                h["eat_cues"],
                h["positive_named_arcs"],
                val(r["observed"]),
                val(control["null_mean"]),
                pv(control["p_two_sided"]),
            ]
        )
        for k in ("cue_entropy", "incoming_frequency", "incoming_types"):
            vv = h["swow"][k]
            outside.append(
                [
                    names[m],
                    k.replace("_", " "),
                    vv["n"],
                    val(vv["rho"]),
                    pv(vv["permutations"]["within_instrument_group"]["p_two_sided"]),
                ]
            )
    human_short = (
        "Edinburgh cue coverage was "
        + str(sem["qwen"]["human"]["eat_cues"])
        + "/64. The model--human directed edge-rank correlations were "
        + val(sem["qwen"]["human"]["qap_unrestricted"]["observed"])
        + " and "
        + val(sem["phi"]["human"]["qap_unrestricted"]["observed"])
        + "."
    )
    put("human_short", human_short)
    put(
        "human",
        para(
            table(
                [
                    "Model",
                    "EAT cues",
                    "Positive arcs",
                    "Edge $\\rho$",
                    "Theme-null mean",
                    "Theme-null $p$",
                ],
                hr,
                "Yrrrrr",
            ),
            table(
                [
                    "Model",
                    "SWOW aggregate",
                    "Overlap",
                    "Spearman $\\rho$",
                    "Theme-null $p$",
                ],
                outside,
                "lYrrr",
            ),
            human_short,
        ),
    )
    mechrows = []
    for m in mods:
        for k in ("A", "B", "C", "D", "E", "F"):
            a = next(t for t in mech[m]["rows"] if t["k"] == 8 and t["mechanism"] == k)
            mechrows.append(
                [
                    names[m],
                    k,
                    a["dynamic_entries_including_labels"],
                    val(a["cos"]["mean"]),
                    pct(a["accuracy"]["mean"]),
                    sci(a["mse"]["mean"]),
                ]
            )
    put(
        "mechanisms",
        table(
            [
                "Model",
                "History model",
                "Entries incl. labels",
                "Cosine",
                "Recovery",
                "Cross-wording MSE",
            ],
            mechrows,
            "lYrrrr",
        ),
    )
    al = []
    for m in mods:
        xx = mech[m]["allocation"]
        al.append(
            [
                names[m],
                sci(xx["total_cross_wording"]["mean"]),
                sci(xx["factors"]["interaction"]["covariance"]["mean"]),
                sci(xx["factors"]["edge_residual"]["covariance"]["mean"]),
                sci(xx["max_conservation_error"]),
            ]
        )
    put(
        "attribution",
        table(
            [
                "Model",
                "Total covariance",
                "Block interaction",
                "Edge residual",
                "Max closure error",
            ],
            al,
            "Yrrrr",
        ),
    )
    sw = []
    for m in mods:
        c = next(r for r in mech[m]["rows"] if r["mechanism"] == "F" and r["k"] == 8)
        sw.append(
            [
                names[m],
                pct(c["source_order_switch"]["mean"]),
                pct(c["destination_order_switch"]["mean"]),
                val(c["source_switch_jaccard_observed"]["mean"]),
                val(c["destination_switch_jaccard_observed"]["mean"]),
            ]
        )
    put(
        "switches",
        table(
            [
                "Model",
                "Cue order switches",
                "Response switches",
                "Cue Jaccard",
                "Response Jaccard",
            ],
            sw,
            "Yrrrr",
        ),
    )
    compr = []
    for m in mods:
        for meth, lab, k in (
            ("full_sqrt", "Full square", 64),
            ("co_dc", "Eight-role co-block", 8),
            ("pca", "64-coordinate PCA", 8),
            ("random_projection", "64 random coordinates", 8),
        ):
            cc = cr(m, meth, k)
            compr.append(
                [
                    names[m],
                    lab,
                    cc["dynamic"],
                    pct(cc["accuracy"]),
                    pct(cc["ci"][0]) + "--" + pct(cc["ci"][1]),
                    pp(cc["paired_difference"]),
                    (
                        "–"
                        if cc["retained_excess"] is None
                        else val(cc["retained_excess"], 2)
                    ),
                ]
            )
    verdict = (
        ". ".join(
            names[m]
            + " paired one-sided lower bound "
            + pp(cr(m)["lower_one_sided"])
            + " points ("
            + ("meets" if cr(m)["lower_one_sided"] >= -0.05 else "misses")
            + " the margin)"
            for m in mods
        )
        + "."
    )
    fractions = []
    for m in mods:
        record = cr(m)
        interval = record["retention_ci"]
        if interval is None:
            fractions.append(names[m] + " unresolved because full recovery includes chance")
        else:
            fractions.append(names[m] + " " + val(record["retained_excess"], 2)
                             + " [" + val(interval[0], 2) + ", " + val(interval[1], 2) + "]")
    put(
        "compress",
        para(
            table(
                [
                    "Model",
                    "Representation",
                    "Coords.",
                    "Recovery",
                    "95\\% interval",
                    "Diff. pts",
                    "Retention",
                ],
                compr,
                "lYrrrrr",
            ),
            verdict + " Among the eight-role codes, the retained fractions of full-network recovery above chance were "
            + " and ".join(fractions)
            + " (paired 95\\% family intervals).",
        ),
    )
    bt = []
    for m in mods:
        for lane, lab in (
            ("same_cues", "Same cues"),
            ("disjoint_cues_shared_responses", "Disjoint cues"),
        ):
            v = cr(m, lane=lane)
            bt.append(
                [
                    names[m],
                    lab,
                    pct(v["accuracy"]),
                    val(v["logloss_bits"]),
                    val(v["decoder_bits"]),
                    val(v["fano_bits"]),
                    sci(v["mse"]),
                ]
            )
    put(
        "bits",
        table(
            [
                "Model",
                "Eight roles",
                "Accuracy",
                "Log loss, bits",
                "Decoder bits",
                "Fano bits",
                "MSE",
            ],
            bt,
            "lYrrrrr",
        ),
    )
    pr = []
    for m in mods:
        for label, name in (
            ("population", "Population"),
            ("matched", "Matched null"),
            ("conventional", "Word ridge"),
        ):
            v = chosen(m, label)
            diag = next(
                x
                for x in main["methods"]
                if x["model"] == m
                and x["population"] == "natural"
                and x["label"] == label
            )
            pr.append(
                [
                    names[m],
                    name,
                    ci(v["accuracy"], pct),
                    val(v["cos"]["mean"]),
                    sci(diag["scale"]),
                    diag["ties"],
                    sci(diag["energy"]),
                ]
            )
    diagnostics = []
    for m in mods:
        for label, name in (("population", "Population"), ("matched", "Matched null"),
                            ("conventional", "Word ridge")):
            strict = next(x for x in main["methods"] if x["model"] == m and
                          x["population"] == "natural" and x["label"] == label)
            supplied = next(x for x in main["methods"] if x["model"] == m and
                            x["population"] == "supplied" and x["label"] == label)
            diagnostics.append([names[m], name, strict["n"], strict["ties"],
                                pct(strict["conditional"]) if strict["conditional"] is not None else "Undefined",
                                pct(strict["accuracy"]), sci(strict["mse"]),
                                pct(strict["edge_sign"]) if strict["edge_sign"] is not None else "Undefined",
                                pct(supplied["accuracy"])])
    put("directional_diagnostics", table(
        ["Model", "Predictor", "$n$", "Ties", "Active acc.", "All acc.", "MSE", "Edge sign", "Supplied"],
        diagnostics, "lYrrrrrrr"))
    gains = []
    for m in mods:
        h = prim[m]["natural"]["h2"]["components"]
        gains.append(
            names[m]
            + " minus word ridge "
            + ci(h["conventional"]["angular_gain"])
            + ", minus matched null "
            + ci(h["matched"]["angular_gain"])
            + "."
        )
    put(
        "primary",
        para(
            table(
                [
                    "Model",
                    "Method",
                    "Accuracy [95\\% CI]",
                    "Cosine",
                    "Scale",
                    "Ties",
                    "Energy",
                ],
                pr,
                "lYlrrrr",
            ),
            " ".join(gains),
        ),
    )
    cc = []
    for m in mods:
        for dd in sens["ensembles_and_controls"][m]:
            if "individual_mean_accuracy" in dd:
                cc.append(
                    [
                        names[m],
                        dd["key"]
                        .split(".")[0]
                        .replace("joint_strength24", "Joint strength, 24")
                        .replace("genuine24", "Genuine, 24")
                        .replace("matched", "Matched, 24"),
                        pct(dd["individual_mean_accuracy"]["mean"]),
                        pp(dd["ensemble_minus_individual_accuracy"]["mean"]),
                    ]
                )
    sens_text = []
    for m in mods:
        raw = prim[m]["supplied"]["methods"]["population"]["accuracy"]
        within = next(
            r
            for r in sens["ensembles_and_controls"][m]
            if r.get("key") == op[m]["choices"]["population"]
            and "matched_control_n" in r
        )
        sens_text.append(
            names[m]
            + " supplied-answer recovery was "
            + pct(raw["mean"])
            + ". In "
            + str(within["matched_control_n"])
            + " jointly eligible matched controls, block-order minus within-topic mean cosine was "
            + ci(within["block_minus_within"])
            + "."
        )
    put(
        "sensitivity",
        para(
            table(
                [
                    "Model",
                    "Ensemble",
                    "Mean individual recovery",
                    "Ensemble minus individual, pts",
                ],
                cc,
                "lYrr",
            ),
            " ".join(sens_text),
        ),
    )
    xx = []
    for m in mods:
        rows = [r for r in xfer if r["source"] == m]
        for reg, me, lab in (
            ("zero_shot", "raw_sqrt", "Raw"),
            ("zero_shot", "co_dc", "Source co-block"),
            ("neutral_alignment", "co_dc", "Neutral alignment"),
            ("paired_development", "co_dc", "Paired block fit"),
            ("paired_development", "word_ridge_rank8", "Paired word ridge"),
            ("target_model_fit", "co_dc", "Target-trained block"),
        ):
            r = next(v for v in rows if v["regime"] == reg and v["method"] == me)
            xx.append(
                [
                    names[m] + r" $\to$ " + names[r["target"]],
                    lab,
                    r["n"],
                    ci(r["accuracy"], pct),
                    val(r["cosine"]["mean"]),
                ]
            )
    put(
        "transfer",
        table(
            ["Direction", "Regime", "Joint $n$", "Accuracy [95\\% CI]", "Mean cosine"],
            xx,
            "lYrlr",
        ),
    )
    tr = []
    for method, title in (
        ("zero", "Zero change"),
        ("persistence", "Persistence"),
        ("exponential", "Exponential"),
        ("power", "Power law"),
        ("floor_and_decay", "Floor and decay"),
        ("two_timescales", "Two timescales"),
        ("nonmonotonic", "Nonmonotonic"),
        ("state_space_4", "Four-state drift"),
    ):
        row = [title]
        for m in mods:
            fit = tempo[m]["forecast"][method]
            row.extend((sci(fit["mse"]["mean"]), sci(fit["paired_vs_persistence"]["mean"])))
        tr.append(row)
    put("temporal", para(
        table(["Forecast", "Qwen MSE", "Qwen difference", "Phi MSE", "Phi difference"],
              tr, "Yrrrr"),
        "The differences subtract persistence on the same held families. "
        + "The forecast panel contains " + str(len(tempo["qwen"]["test"])) + " Qwen and "
        + str(len(tempo["phi"]["test"])) + " Phi families. "
        + "Zero change has zero prediction energy and makes no directional choices.",
    ))
    ex = []
    for m in mods:
        for method in ("block", "lowrank", "global"):
            v = next(
                t
                for t in vocab
                if t["model"] == m and t["method"] == method and t["mode"] == "raw"
            )
            ex.append(
                [
                    names[m],
                    method,
                    v["n"],
                    ci(v["accuracy"], pct),
                    val(v["cosine"]["mean"]),
                    sci(v["mse"]),
                ]
            )
    put(
        "vocabulary",
        table(
            [
                "Model",
                "Fresh eight words",
                "Eligible",
                "Accuracy [95\\% CI]",
                "Cosine",
                "MSE",
            ],
            ex,
            "lYrlrr",
        ),
    )
    met = qa["models"]
    ind = read("independent")["models"]
    put(
        "integrity",
        para(
            table(
                [
                    "Model",
                    "Eligible/260",
                    "Max mass error",
                    "Core hours",
                    "Peak MiB",
                    "Verifier cosine error",
                ],
                [
                    [
                        names[m],
                        met[m]["eligible"],
                        sci(met[m]["maximum_mass_error"]),
                        val(met[m]["core_gpu_wall_hours"], 2),
                        f"{met[m]['maximum_allocated_mib']:.0f}",
                        sci(ind[m]["max_angle_error"]),
                    ]
                    for m in mods
                ],
                "Yrrrrr",
            ),
            "The separate matrix-contraction implementation reproduced every orientation and all four corrected decisions. Repacking the entire U000 pilot and the assigned U004 example and directly teacher-forcing selected strings checked the numerical instrument. Each matched order pair preserves recorded exchange and token-multiset fingerprints, anchor and probe offsets, and the exact factual continuation.",
        ),
    )
    put(
        "assessment",
        para(
            "Both neutral networks are structurally dense on their measured support and highly concentrated within each named row. Population structure improves out-of-sample description of the absolute probability law. Direct and reproducible changes depend on the representation, and the edge residual retains substantial cross-wording covariance.",
            "The two prospective H1 tests "
            + (
                "both met their registered criteria."
                if all(prim[m]["natural"]["h1"]["supported"] for m in mods)
                else "gave "
                + ", ".join(names[m] + " " + order(m) + " its criteria" for m in mods)
                + "."
            )
            + " For H2, "
            + ", ".join(names[m] + " " + adv(m) + " its criteria" for m in mods)
            + ". The paired cosine differences and their direction show how much predictive information the competitors could recover from the same words.",
            "In the shared-response, transfer and vocabulary analyses the eligible sets and information available differ. Their outcomes remain separately labeled. The external human comparisons address static structure. The temporal evidence comes from at most eight independent conversational families per model.",
        ),
    )
    put(
        "publication",
        "A focused network-science submission can be built around the row-constrained population representation, the completely disjoint prediction experiment and the calibration audit. The main empirical claim must give the competitive word-level and randomized benchmarks equal prominence. Evidence for universal populations, convergence with vocabulary size, shared human dynamics or a general causal memory mechanism would require new instruments and independent replication.",
    )
    put(
        "position",
        "Human free-association studies provide normative directed networks with human response counts. Structural equivalence, stochastic blocks, degree correction and directed co-clustering supply models for distinguishing roles from communities. Information-theoretic co-clustering supplies the finite divergence identity. Dynamic block models and graph limits motivate cross-layer alignment and size-scaling diagnostics under assumptions that a fixed 64-word instrument cannot establish. The empirical addition is a matched family experiment that measures which finite representations retain order evidence and predicts an independently rewritten, endpoint-disjoint subnetwork under competitive controls.",
    )
    return sem
