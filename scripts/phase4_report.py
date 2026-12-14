"""Typeset the internal quantitative report and atlas from verified Phase 4 measurements."""

import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v4"
doc = root / "report/phase4"
gen = doc / "generated"
gen.mkdir(exist_ok=True)


def read(name):
    return json.loads((out / name).read_text())


def write(name, body):
    (gen / (name + ".tex")).write_text(body.strip() + "\n")


def records(name):
    with (out / name).open(newline="") as f:
        return list(csv.DictReader(f))


def tex(s):
    swaps = {
        "\\": r"\textbackslash{}",
        "%": r"\%",
        "_": r"\_",
        "&": r"\&",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "→": r"$\to$",
        "×": r"$\times$",
        "≥": r"$\geq$",
        "≤": r"$\leq$",
        "−": "$-$",
        "½": r"$1/2$",
        "¼": r"$1/4$",
        "¾": r"$3/4$",
    }
    return "".join(swaps.get(c, c) for c in str(s))


def table(head, rows, align=None):
    align = align or "l" + "r" * (len(head) - 1)
    line = lambda values: " & ".join(str(x) for x in values) + r" \\"
    return "\n".join(
        [
            r"\begin{center}\small\setlength{\tabcolsep}{5pt}",
            r"\sbox{\measuretable}{\begin{tabular}{" + align + r"}\toprule",
            line(head),
            r"\midrule",
            *(line(row) for row in rows),
            r"\bottomrule\end{tabular}}",
            r"\ifdim\wd\measuretable>\linewidth\resizebox{\linewidth}{!}{\usebox{\measuretable}}\else\usebox{\measuretable}\fi\end{center}",
        ]
    )


def pct(x, d=1):
    return f"{100 * x:.{d}f}" + r"\%"


def fmt(x, d=3):
    return f"{x:.{d}f}" if x is not None else "n/a"


def prob(x):
    return "$<0.0001$" if x < 0.0001 else f"{x:.4f}"


def ci(s, k=1, d=2):
    return f"{s['mean'] * k:.{d}f} [{s['lo'] * k:.{d}f}, {s['hi'] * k:.{d}f}]" if s["n"] else "n/a"


def val(s, k=1, d=2):
    return fmt(s["mean"] * k, d) if s and s["n"] else "n/a"


def methods(s):
    if s == "zero":
        return "zero"
    if s == "damp_two_1_8":
        return "two-scale damping (1, 8)"
    if s == "damp_exp_1":
        return "one-turn damping"
    if s == "power_2.0":
        return "power law (2)"
    return tex(s)


F, S, D = read("findings.json"), read("secondary_findings.json"), read("network_diagnostics.json")
Cal = read("calibration.json")
C = Cal["models"]
G = read("networks/graph_summary.json")
Q = read("independent_verification.json")
paired_architectures = read("architecture_pairs.json")["qwen_phi"]
cases = read("cases.json")
cards = read("figure_catalog.json")
M = ("qwen", "phi", "nemo")
P = M[:2]
L = dict(qwen="Qwen", phi="Phi", nemo="NeMo")


def met(m, k):
    return F[m]["metrics"][k]


def passed(m, h):
    return F[m]["decisions"][h]["qualified"]


def supported(h):
    yes = [L[m] for m in P if passed(m, h)]
    return " and ".join(yes) if yes else "neither primary architecture"


def small_message(h):
    n = sum(passed(m, h) for m in P)
    if n == 2:
        return "both primary models met the registered criteria"
    if n == 1:
        return supported(h) + " met the registered criteria"
    return "neither primary model met the registered criteria"


def info(s):
    return r"\captext{" + s + "}"


def output_count(m):
    return f"{F[m]['exact_cells']:,}/{F[m]['total_cells']:,}"


summary = f"Across the two primary architectures, {sum(F[m]['exact_cells'] for m in P):,} of {sum(F[m]['total_cells'] for m in P):,} held-out history cells generated the required factual digit and termination. The lower bound on blocked-order TV after eight neutral exchanges averaged {val(met('qwen', 'block_tv'), 100)} percentage points for Qwen and {val(met('phi', 'block_tv'), 100)} for Phi. After subtracting the matched within-topic rearrangement, the mean excesses were {val(met('qwen', 'excess'), 100)} and {val(met('phi', 'excess'), 100)} pp. Across writers, order was recovered in {pct(met('qwen', 'correct')['mean'], 1)} and {pct(met('phi', 'correct')['mean'], 1)} of families, respectively."
write("summary", summary + " None of the six registered hypotheses passed Holm correction.")
write(
    "decisions",
    table(
        ["Architecture", "Question", "Eligible families", "Holm $p$", "Decision"],
        [
            [
                L[m],
                h,
                str(F[m]["H3_components"][0]["n"] if h == "H3" else F[m]["eligible"]),
                prob(F[m]["decisions"][h]["holm_p"]),
                "Supported" if passed(m, h) else "Did not pass",
            ]
            for m in P
            for h in ("H1", "H2", "H3")
        ],
        "llrrl",
    ),
)
write(
    "cohort",
    table(
        [
            "Model",
            "Natural families",
            "All exact factual cells",
            "Family wall min",
            "Peak allocated GiB",
        ],
        [
            [
                L[m],
                f"{F[m]['eligible']}/{F[m]['families']}",
                output_count(m),
                fmt(
                    sum(
                        json.loads(p.read_text())["seconds"]
                        for p in (out / "cohorts" / m).glob("F*.json")
                        if int(p.stem[1:]) >= 10
                    )
                    / 60,
                    1,
                ),
                fmt(
                    max(
                        json.loads(p.read_text())["peak_mib"]
                        for p in (out / "cohorts" / m).glob("F*.json")
                        if int(p.stem[1:]) >= 10
                    )
                    / 1024,
                    2,
                ),
            ]
            for m in M
        ],
    )
    + info(
        "Times and peaks cover held-out family acquisition. Model loading, developmental calibration, dense networks and separate interventions are additional. Excluded natural primary families: "
        + tex("; ".join(L[m] + " " + (", ".join(F[m]["excluded"]) or "none") for m in M))
        + "."
    ),
)
write(
    "ranks",
    table(
        [
            "Model",
            "Named top-1 stable",
            "Top-1 fixed / open",
            "Top-3 fixed / open",
            "Incoming sign, open",
        ],
        [
            [
                L[m],
                pct(met(m, "stable_top1")["mean"]),
                pct(met(m, "top1_fixed")["mean"]) + " / " + pct(met(m, "top1_open")["mean"]),
                pct(met(m, "top3_fixed")["mean"]) + " / " + pct(met(m, "top3_open")["mean"]),
                f"{D[m]['open_strength_signs_certified']}/{D[m]['targets']}",
            ]
            for m in M
        ],
    )
    + info(
        "Top-rank rates average the primary cue cells. Fixed/open refers to new labels only versus unseen spellings also supplementing a named label. Incoming sign counts refer to all elicited sources in the first illustrated square. Values use measured probabilities before any extra numerical gap buffer."
    ),
)
write(
    "precision",
    table(
        [
            "Model",
            "Repeat max",
            "Independent direct max",
            "Max edge",
            "TV excess allowance",
            "BF16/FP32 sign",
        ],
        [
            [
                L[m],
                fmt(C[m]["precision"]["repeat_max"], 7),
                fmt(C[m]["precision"]["sparse_direct_max"], 7),
                fmt(C[m]["precision"]["per_edge_max"], 7),
                fmt(F[m]["allowance"], 7),
                pct(C[m]["precision"]["BF16_relative_to_FP32"]["signed_agreement_above_floor"])
                if m in P
                else "unavailable",
            ]
            for m in M
        ],
    )
    + info(
        "Errors are fractions of absolute probability. The last column is directional agreement for development edges above the FP32 edge floor. NeMo’s family-level allowance exceeds 1; its BF16 results are descriptive."
    ),
)
write(
    "order",
    table(
        [
            "Model",
            "Block TV (pp)",
            "Control TV (pp)",
            "Uncentered excess, 95\\% CI (pp)",
            "Above floor + 0.2 pp",
        ],
        [
            [
                L[m],
                val(met(m, "block_tv"), 100),
                val(met(m, "control_tv"), 100),
                ci(met(m, "excess"), 100),
                pct(F[m]["H1_centered"]["positive"]),
            ]
            for m in M
        ],
    )
    + f"For H1, {small_message('H1')}. Only {round(F['qwen']['H1_centered']['n'] * F['qwen']['H1_centered']['positive'])} of {F['qwen']['eligible']} Qwen families and {round(F['phi']['H1_centered']['n'] * F['phi']['H1_centered']['positive'])} of {F['phi']['eligible']} Phi families cleared the prespecified excess. A positive mean can coexist with this degree of family heterogeneity. The supplied-answer excess was {val(F['qwen']['supplied']['excess'], 100)} pp on Qwen and {val(F['phi']['supplied']['excess'], 100)} pp on Phi. A secondary two-one-sided median equivalence check within $\\pm$0.2 pp, retaining the numerical allowance, gave $p$ {prob(D['qwen']['median_equivalence_p'])} and {prob(D['phi']['median_equivalence_p'])}.",
)
write(
    "power",
    "At true above-threshold family probabilities of 0.65 and 0.80, the analytic powers at the first Holm cutoff were "
    + " and ".join(
        pct(next(z["analytic"] for z in Cal["power"] if z["n"] == 32 and z["positive_probability"] == p))
        for p in (0.65, 0.8)
    )
    + ".",
)
write(
    "matching",
    table(
        [
            "Model",
            "Correct / eligible",
            "Mean $M$, 95\\% CI ($\\times10^3$)",
            "Signed cosine",
            "Generic correct",
        ],
        [
            [
                L[m],
                f"{met(m, 'correct')['mean'] * F[m]['eligible']:g}/{F[m]['eligible']}",
                ci(F[m]["H2_matching"], 1000, 3),
                val(met(m, "signed_cosine"), 1, 3),
                pct(met(m, "generic_margin")["positive"]),
            ]
            for m in M
        ],
    )
    + f"For H2, {small_message('H2')}. Nominal one-sided sign-test $p$ values were {prob(F['qwen']['raw_p'][1])} and {prob(F['phi']['raw_p'][1])}, before the six-test adjustment. Applying the conservative all-completion bounds certified a positive margin in {D['qwen']['all_output_positive_matches_certified']} Qwen and {D['phi']['all_output_positive_matches_certified']} Phi families. Those sufficient bounds allow different pairwise extremal completions and can be loose.",
)
write(
    "stability",
    f"Mean named top-choice stability was {pct(met('qwen', 'stable_top1')['mean'])} on Qwen and {pct(met('phi', 'stable_top1')['mean'])} on Phi. Cross-writer signed edge correlations averaged {val(met('qwen', 'signed_correlation'), 1, 3)} and {val(met('phi', 'signed_correlation'), 1, 3)}. Development selected {tex(', '.join(C['qwen']['sensitive_cues']))} on Qwen and {tex(', '.join(C['phi']['sensitive_cues']))} on Phi. Their held-out excess over the other cues was {ci(met('qwen', 'sensitive_minus_other'), 100)} and {ci(met('phi', 'sensitive_minus_other'), 100)} pp, respectively.",
)
write(
    "coverage",
    table(
        ["Model", "Initial mass", "Adaptive mass", "Mean words", "Reached 80\\%", "Full dictionary$^*$"],
        [
            [
                L[m],
                pct(S[m]["coverage"]["mean_initial"]),
                pct(S[m]["coverage"]["mean_adaptive"]),
                fmt(S[m]["coverage"]["mean_words"], 1),
                pct(S[m]["coverage"]["fraction_above_target"]),
                pct(S[m]["coverage"]["full_mass_mean"]),
            ]
            for m in M
        ],
    )
    + info(
        "$^*$The full-dictionary mean uses key and chef only, across two families and two orders. The initial/adaptive columns cover all twelve cues. Development-selected model-specific and shared equal-budget comparisons are in network\\_diagnostics.json."
    ),
)
write(
    "sampling",
    table(
        [
            "Model",
            "Predicted mass",
            "Exact panel hits",
            "Hit minus prediction, CI (pp)",
            "Original dictionary hits",
        ],
        [
            [
                L[m],
                pct(S[m]["sampling"]["panel_pred"]["mean"]),
                pct(S[m]["sampling"]["panel_hit"]["mean"]),
                ci(S[m]["sampling"]["hit_minus_pred"], 100),
                pct(S[m]["sampling"]["organic_exact"]["mean"]),
            ]
            for m in M
        ],
    ),
)
write(
    "temporal",
    table(
        ["Model", "Families at 16", "0 turns (pp)", "8 turns (pp)", "16 turns (pp)", "64 turns (pp)"],
        [
            [L[m], str(F[m]["lag"]["16"]["n"]), *(val(F[m]["lag"][str(l)], 100) for l in (0, 8, 16, 64))]
            for m in M
        ],
    )
    + info(
        "Unsigned lower bounds on the naturally matched dense temporal subcohort. Neutral lags consume different native token counts. At 64 turns, Qwen spans "
        + str(D["qwen"]["token_range"]["64"][0])
        + "--"
        + str(D["qwen"]["token_range"]["64"][1])
        + " intervening tokens."
    ),
)
write(
    "h3",
    table(
        [
            "Model",
            "16-turn adjusted excess (pp)",
            "Gain vs copy$^*$",
            "Gain vs schedule$^*$",
            "Joint raw $p$",
        ],
        [
            [
                L[m],
                ci(F[m]["H3_components"][0], 100),
                ci(F[m]["H3_components"][1], 10000, 3),
                ci(F[m]["H3_components"][2], 10000, 3),
                prob(F[m]["raw_p"][2]) if m in P else "descriptive",
            ]
            for m in M
        ],
    )
    + info(
        "$^*$Mean paired MSE reduction multiplied by 10,000, with family bootstrap intervals. For H3, "
        + small_message("H3")
        + "."
    ),
)
frows = []
for m in M:
    own = F[m]["forecasts"][m]
    src = "phi" if m == "qwen" else "qwen"
    trans = F[m]["forecasts"][src]
    frows.append(
        [
            L[m],
            methods(own["selected"]["schedule"]),
            methods(own["selected"]["checkpoint"]),
            *(val(own["losses"]["checkpoint_state" + str(k)], 10000, 3) for k in (2, 4, 8)),
            val(own["losses"]["checkpoint_" + own["selected"]["checkpoint"]], 10000, 3),
            val(trans["losses"]["checkpoint_" + trans["selected"]["checkpoint"]], 10000, 3),
        ]
    )
write(
    "forecasts",
    table(["Target", "Schedule", "Checkpoint", "2D", "4D", "8D", "Own", "Transfer"], frows)
    + info(
        "Numbers are mean full-vector MSE times 10,000. The final columns compare the selected own and transferred checkpoint method. The selected damping rule transfers identically between the primary models. Moving from two to eight fitted state coordinates worsened held-out MSE on both. The two-coordinate transfer losses were "
        + val(F["qwen"]["forecasts"]["phi"]["losses"]["checkpoint_state2"], 10000, 3)
        + " for Qwen and "
        + val(F["phi"]["forecasts"]["qwen"]["losses"]["checkpoint_state2"], 10000, 3)
        + " for Phi."
    ),
)
write(
    "shapes",
    f"The common two-coordinate development projection retained {pct(D['qwen']['joint_2d_energy'])} of held-out squared path energy for Qwen, {pct(D['phi']['joint_2d_energy'])} for Phi and {pct(D['nemo']['joint_2d_energy'])} for NeMo. The two primary validation sets selected a two-scale damping update with fixed grid values of 1 and 8 turns. This selects a predictor; short series, heterogeneous signs, overlapping curves and family-limited validation leave a unique physical half-life unresolved. The longer neutral suffix changed eight-turn TV by {ci(S['qwen']['temporal_minus_standard']['long'], 100)} pp on Qwen and {ci(S['phi']['temporal_minus_standard']['long'], 100)} pp on Phi.",
)
methods_access = [
    ("full", "Full access"),
    ("remove", "Remove"),
    ("neutral_replace", "Neutral replacement"),
    ("suffix_only", "Blocked during suffix"),
    ("probe_only", "Blocked at probe"),
    ("both", "Blocked at both"),
    ("equal_early_probe", "Count-matched early keys"),
    ("unrelated_probe", "Count-matched unrelated keys"),
]
if any(S[m]["access"] for m in P):
    write(
        "access",
        table(
            ["Intervention", "Qwen TV, 95\\% CI (pp)", "Phi TV, 95\\% CI (pp)"],
            [
                [
                    lab,
                    *[
                        (ci(S[m]["access"][k], 100, 3) + f" (n={S[m]['access'][k]['n']})")
                        if k in S[m]["access"]
                        else "gate closed"
                        for m in P
                    ],
                ]
                for k, lab in methods_access
            ],
        )
        + info(
            "Validated families with a natural factual match under full access: "
            + ", ".join(L[m] + " " + str(S[m]["access"].get("full", {}).get("n", 0)) + "/8" for m in P)
            + ". Rows use families with exact factual digits in the method and full access. All validated supplied-digit results remain available separately."
        ),
    )
    write("access_figure", r"\plate{access_routes}{.285}")
    write(
        "patch",
        table(
            ["Replacement", "Qwen gain, CI (pp)", "Phi gain, CI (pp)"],
            [
                [
                    label,
                    *[
                        ci(S[m]["access"][k], 100, 4) if k in S[m]["access"] else "gate closed"
                        for m in P
                    ],
                ]
                for k, label in (
                    ("patch_identity", "Identity"),
                    ("patch_donor", "Opposite order"),
                    ("patch_random", "Random, equal norm"),
                    ("patch_control_position", "Unrelated position"),
                )
            ],
        )
        + info(
            "Positive values bring the response distribution closer to the opposite-order donor. These eight-family comparisons are exploratory."
        ),
    )
else:
    write("access", "Neither architecture passed the frozen intervention gate.")
    write("access_figure", "")
    write("patch", "The activation-replacement stage was ineligible under the frozen gate.")
write(
    "layers",
    table(
        [
            "Model",
            "First / last answer RMS",
            "First / last probe RMS",
            "Last answer RSA",
            "Last probe RSA",
        ],
        [
            [
                L[m],
                val(met(m, "answer_layer1_rms"), 1, 4) + " / " + val(met(m, "answer_layer4_rms"), 1, 4),
                val(met(m, "probe_layer1_rms"), 1, 4) + " / " + val(met(m, "probe_layer4_rms"), 1, 4),
                val(met(m, "answer_layer4_RSA"), 1, 3),
                val(met(m, "probe_layer4_RSA"), 1, 3),
            ]
            for m in M
        ],
    ),
)
write(
    "networks",
    table(
        [
            "Model",
            "Nonself edges",
            "Above error, writer 1",
            "Same sign, both above",
            "Plotted",
            "Mean captured",
        ],
        [
            [
                L[m],
                G[m]["nonself"],
                G[m]["above_floor"],
                G[m]["same_sign_both_above_floor"],
                G[m]["display_edges"],
                pct(G[m]["mean_mass"]),
            ]
            for m in M
        ],
    )
    + info(
        "Error filter requires twice the calibrated edge discrepancy. The display further retains the two strongest minimum changes per source. These counts are descriptive in one family. Source-conditional probabilities and the residual mass are available for every illustrated edge."
    ),
)


def edge(z):
    p = z["cells"]
    ma = z["mass"]
    word = tex(z["cue"]) + r"$\,\to\,$" + tex(z["target"])
    return f"{L[z['model']]}, {z['family']}, {word}. In the first wording AB/BA probabilities were {pct(p[0], 3)} / {pct(p[1], 3)}. In the second they were {pct(p[2], 3)} / {pct(p[3], 3)}. The cue panel captured {pct(min(ma), 2)} to {pct(max(ma), 2)} over the four cells."


write(
    "case_text",
    "\n\n".join(
        r"\textbf{" + tex(z["selection"].replace("post hoc ", "").capitalize()) + r".} " + edge(z)
        for z in cases
        if z["selection"].startswith("post hoc")
    ),
)
Rtxt = " and ".join(val(met(m, "block_R"), 100, 3) for m in P)
blo = " and ".join(val(met(m, "block_prefix_tv"), 100, 3) for m in P)
bhi = " and ".join(val(met(m, "block_upper"), 100, 3) for m in P)
conclusion = [
    r"\textbf{Reproducible measurement.} "
    + f"The same frozen assay and two independent arithmetic paths detected changes after identical outcomes on two full FP32 cohorts. Mean two-sided named redistribution was {Rtxt} pp on Qwen and Phi. Native residual partitions raised their mean lower bounds to {blo} pp. Their compatible upper endpoints were {bhi} pp. The useful contribution is an auditable measurement with explicit scope, ranking certificates and missing-mass bounds.",
    r"\textbf{Across-model evidence.} For the block excess, "
    + small_message("H1")
    + ". For cross-wording matching, "
    + small_message("H2")
    + ". For the conjunction of persistence and forecasting, "
    + small_message("H3")
    + ". Both FP32 models showed a measurable response to earlier order after the common ending. Generic within-topic rearrangement produced effects of comparable size. Neither model established a practically reliable block-specific excess. The leading named answer usually stayed the same even when its numerical probability moved. "
    + f"Across the {paired_architectures['n']} common eligible topics, the signs of the two models’ matching margins agreed in {pct(paired_architectures['metrics']['matching_margin']['sign_agreement'])} and the margins had Pearson correlation {fmt(paired_architectures['metrics']['matching_margin']['pearson'], 2)}.",
    r"\textbf{Mechanism and publication scope.} The complete intervention matrix separates direct access to early keys from access through contextualized suffix representations. Its causal scope is the measured checkpoint, cues and manipulated token routes. There is no independent-memory or human-persona endpoint. A methods and visible-context paper can be drafted from the released experiments. For a stronger order-recovery claim, freeze that single endpoint on new topics with an independent third writer and an additional FP32 checkpoint. Distinguishing a persistent internal state from visible-context access would also require testing what survives removal of the original context and its cache.",
]
write("conclusion", "\n\n".join(conclusion))


write(
    "denominator",
    "Across the primary cue comparisons, converting absolute changes into within-menu proportions reversed the sign for "
    + " and ".join(
        f"{D[m]['denominator']['sign_reversed']:,} of {D[m]['denominator']['above_error']:,}" for m in P
    )
    + " calibrated edges on Qwen and Phi, respectively. These counts describe measured cells and do not supply independent tests.",
)


dictionary_rows = records("dictionary_method_audit.csv")
method_rows = []
for m in M:
    rr = [r for r in dictionary_rows if r["model"] == m]
    bad = [r for r in rr if r["failed_registered_mass_gate"] == "True"]
    method_rows.append(
        [
            L[m],
            len(rr),
            len(bad),
            pct(max(float(r["legacy_mass"]) for r in rr), 3),
            pct(max(float(r["shared_mass"]) for r in rr), 3),
            fmt(100 * max(float(r["raw_max_word_discrepancy"]) for r in rr), 4),
        ]
    )
offending = [r for r in dictionary_rows if r["failed_registered_mass_gate"] == "True"]
examples_invalid = ", ".join(
    f"{L[r['model']]} {r['family']} {r['arm']} ({tex(r['cue'])}, {pct(float(r['legacy_mass']), 3)})"
    for r in offending
)
write(
    "dictionary_methods",
    table(
        ["Model", "Reference rows", "Failed", "Old max mass", "Shared max mass", "Max edge gap (pp)"],
        method_rows,
    )
    + info(
        "Each reference row is a cue, topic family and order. The last column is the maximum absolute difference for any one of the 1,614 complete named events between implementations. Original rows exceeding the prespecified tolerance were "
        + examples_invalid
        + "."
    ),
)
example = next(
    r
    for r in read("adaptive_coverage.json")
    if r["model"] == "qwen" and r["family"] == "F10" and r["arm"] == "AB" and r["cue"] == "kitchen"
)
memory = next(
    r
    for r in read("adaptive_coverage.json")
    if r["model"] == "qwen" and r["family"] == "F10" and r["arm"] == "AB" and r["cue"] == "memory"
)
write(
    "dictionary_example",
    f"For Qwen’s first Recife wording in AB order, {example['initial_k']} kitchen responses captured {pct(example['initial_mass'], 2)}. At {example['scored_k']} responses they captured {pct(example['adaptive_mass'], 2)}. Even {memory['scored_k']} memory responses captured only {pct(memory['adaptive_mass'], 2)}. The unscored mass remains available explicitly for a worst-case completion in each context.",
)


def menu_detail(m):
    v = D[m]["equal_budget_dictionary_audit"]["chef"]
    return f"{L[m]} {pct(v['mean_own'])} versus {pct(v['mean_common'])} with {v['budget']} terms"


write(
    "menu_comparison",
    "For chef, restricting both candidate rankings to the original dictionary at equal budgets gave model-specific versus common coverage of "
    + ", and ".join(menu_detail(m) for m in P)
    + ". This comparison has four contexts per model.",
)
write(
    "cycles",
    "For the return cycle, the cosine with the ordinary signed eight-turn perturbation averaged "
    + " and ".join(ci(D[m]["exposure_direction"]["cycle"], 1, 2) for m in P)
    + " on Qwen and Phi. These family intervals measure directional alignment after changing exposure.",
)
write(
    "checks",
    "Independent reconstruction from the compact held-out arrays recovered every primary order contrast and matching margin within "
    + f"{max(v['independent_primary_max_error'] for v in Q['models'].values()):.2g} absolute probability units. All named events and their disjoint tails conserved mass within "
    + f"{max(v['maximum_probability_identity_error'] for v in Q['models'].values()):.2g} across the held-out cohorts.",
)


limits = ", ".join(
    f"{L[m]} {D[m]['largest_factual_answer_offset']:,}/{D[m]['native_position_capacity']:,}" for m in M
)
write(
    "position",
    "The largest measured factual-answer offset relative to the configured position capacity was "
    + limits
    + ". The experiment covers the early portion of each available context window.",
)


ranks = read("rank_verification.json")
write(
    "sampling_natural",
    "Retaining only exact natural-anchor draws left "
    + ", ".join(f"{L[m]} {S[m]['sampling_natural_draws']:,}" for m in M)
    + " draws. Their mean family-level hit-minus-prediction gaps were "
    + ", ".join(ci(S[m]["sampling_natural_gap"], 100, 2) for m in M)
    + " pp, respectively.",
)
write(
    "rank_fixture",
    f"A separate CUDA lattice check enumerated {ranks['total_allocation_comparisons']:,} admissible allocation and rank comparisons, including exact ties. Both fixed-event and open-label certificates agreed with the adverse completions.",
)
ordinary = [D[m]["material_sensitivity"]["ordinary_authored_pairs"]["excess"] for m in P]
write(
    "sensitivity",
    "Excluding families with a first-wording literary excerpt left mean excesses of "
    + " and ".join(ci(v, 100) for v in ordinary)
    + " pp on Qwen and Phi. Among naturally matched alternate factual anchors, signed perturbations correlated with the assigned anchor by cosine "
    + " and ".join(val(D[m]["alternate_natural_cosine"]["anchor"], 1, 2) for m in P)
    + ". Alternate elicitation prompts gave cosines "
    + " and ".join(val(D[m]["alternate_natural_cosine"]["probe"], 1, 2) for m in P)
    + ".",
)


wins = {m: [round(s["n"] * s["positive"]) for s in F[m]["H3_components"]] for m in P}
write(
    "h3_interpret",
    f"Copying the last observation lost to damping in {wins['qwen'][1]} of 16 Qwen families and {wins['phi'][1]} of 16 Phi families. Damping also beat the schedule-only baseline in {wins['qwen'][2]} and {wins['phi'][2]}. The limiting component in each H3 decision was persistence above the matched control at 16 turns.",
)
if all(S[m]["access"] for m in P):
    readout = (
        "Blocking direct probe access reduced mean two-cue TV from "
        + " and ".join(val(S[m]["access"]["full"], 100) for m in P)
        + " to "
        + " and ".join(val(S[m]["access"]["probe_only"], 100) for m in P)
        + " pp on Qwen and Phi, respectively. The additional reduction relative to blocking the same number of unrelated keys was "
        + " and ".join(
            ci(S[m]["paired_access"]["unrelated_probe_minus_equal_early_probe"], 100) for m in P
        )
        + " pp. Blocking both routes yielded numerical invariance."
    )
    patchtext = "Neither checkpoint showed a reliable positive donor gain over identity. Qwen’s donor point estimate moved away from the donor. A single middle-layer factual-answer replacement did not reproduce the order effect."
else:
    readout = "Interpretation is restricted to architectures clearing the numerical gate."
    patchtext = "Activation-replacement interpretation is restricted to validated families."
write("mechanism_readout", readout)
write("patch_readout", patchtext)


def atlas_document():
    fam = {f["id"]: f for f in json.loads((root / "data/phase4/families.json").read_text())}
    body = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[paperwidth=12.6in,paperheight=8.6in,left=.66in,right=.66in,top=.65in,bottom=.66in]{geometry}",
        r"\newcommand{\Doc}{Network atlas}",
        r"\input{style}",
        r"\begin{document}",
        r"\tagline{Network atlas \enspace / \enspace December 2026}\vspace{.24in}",
        r"{\sffamily\bfseries\fontsize{36}{39}\selectfont The associative network\\after a conversation}\par",
        r"\deck{A visual record of conversational order under matched factual answers}",
        r"\plate{net_pair_qwen}{.53}",
        info(
            "Qwen’s directed network following the same factual response. The two histories contain identical turns in different orders. The following plates examine the underlying probabilities, changes small enough to disappear in a dense graph, and the limits imposed by unmeasured words."
        ),
        r"\vfill\captext{Persona Associations internal research series \quad$\cdot$\quad Primary FP32 cohorts and independent BF16 comparison \quad$\cdot$\quad Frozen registration c67c551}",
    ]

    def page(cat, title):
        return r"\page{" + tex(cat) + "}{" + tex(title) + "}"

    body += [
        page("Reading these networks", "What each line represents"),
        r"\deck{A directed arrow from key to lock means that the elicited cue was key and the scored completed response was lock.}",
        r"\begin{minipage}[t]{.48\linewidth}\subsection*{How to compare two histories}Read the AB network and then the BA network without moving any nodes. The intervening turns and factual ending are the same. Width and opacity encode an absolute complete-response probability. A change plate instead uses teal for an AB increase and rust for an AB decrease. Curvature and arrowheads give direction. Node area tracks pooled measured incoming association strength. Colors denote the six groups in the pooled network, with the same assignment wherever the word reappears.",
        r"\subsection*{Words beyond the graph}An outgoing row need not sum to 100\%. Unmeasured words and other responses retain their probability. The complete square, native prefix buckets and every plate’s supporting records are available in the numerical release.\end{minipage}\hfill\begin{minipage}[t]{.47\linewidth}\subsection*{How to read an interval}Dots give family means unless a caption specifies a single family. The 95\% intervals resample independent topic families. Circles connected within a case show absolute probabilities from one family. Neither the number of edges drawn nor the number of generation samples is the number of independent topics.",
        r"\subsection*{Map of the atlas}First compare dense, signed, temporal and grouped networks. Next follow the family comparisons, response coverage, trajectories and intervention controls. The twelve familiar cue examples have four-cell probability tables and are followed by deliberately selected extremes. The final two plates are native Gephi renders.\end{minipage}",
        r"\vfill\captext{Online release: \href{https://github.com/mantzaris/persona-associations/tree/main/results/ada_associations_v4}{compact measurements and networks}. Probability in a table is always on the absolute scale unless a caption specifies a conditional statistic.}",
    ]
    for c in cards:
        name = c["file"]
        first_source = c["sources"][0]
        source_link = (
            r"\href{https://github.com/mantzaris/persona-associations/blob/main/"
            + first_source
            + r"}{Numerical source}"
        )
        body += [
            page(c["section"], c["title"]),
            r"\plate{" + name + "}{.70}",
            info(tex(c["caption"]) + r"\enspace " + source_link + "."),
        ]
        if name.startswith("case_"):
            fid = name.removeprefix("case_")
            if fid in fam:
                rr = [z for z in cases if z["family"] == fid and z["selection"].startswith("prospect")]
                a = fam[fid]
                title = " and ".join(v["topic"] for v in a["domains"])
                body += [
                    page(
                        "Four-cell ledger " + fid, "Absolute probabilities behind the " + fid + " plate"
                    ),
                    r"\deck{" + tex(title.capitalize()) + "}",
                ]
                for i, dom in enumerate(a["versions"][0]):
                    exch = dom[0]["qa"]
                    body.append(
                        r"\textbf{Topic "
                        + ("A" if i == 0 else "B")
                        + r".} "
                        + tex(exch[0])
                        + " "
                        + tex(exch[1])
                        + r"\par"
                    )
            else:
                rr = [z for z in cases if z["selection"].startswith("post hoc")]
                body += [page("Post hoc ledger", "What the three extremes actually measured")]
            if fid in fam:
                for model in M:
                    z = next(z for z in rr if z["model"] == model)
                    misses = [
                        f"{lab} ({tex(word)})"
                        for lab, word, ok in zip(
                            ("AB1", "BA1", "AB2", "BA2"), z["answers"], z["natural_anchor"]
                        )
                        if not ok
                    ]
                    if misses:
                        body.append(
                            info(
                                L[model]
                                + " generated "
                                + ", ".join(misses)
                                + ". The corresponding association cells use the supplied canonical digit."
                            )
                        )
            head = [
                "Model and family",
                "Cue",
                "Response",
                "AB$_1$",
                "BA$_1$",
                "AB$_2$",
                "BA$_2$",
                "Captured mass (four cells)",
                "Error",
            ]
            body += [
                table(
                    head,
                    [
                        [
                            L[z["model"]] + " " + z["family"],
                            tex(z["cue"]),
                            tex(z["target"]),
                            *(fmt(x, 5) for x in z["cells"]),
                            ", ".join(fmt(x, 3) for x in z["mass"]),
                            fmt(z["error"], 6),
                        ]
                        for z in rr
                    ],
                    "lllrrrrlr",
                ),
                info(
                    "Probabilities and captured mass are fractions of one, in AB1, BA1, AB2, BA2 order. Error is the largest calibrated per-edge implementation difference. The support filter for a signed difference uses twice that value. All four greedy associations and naturally generated factual answers for the assigned examples are in cases.json."
                ),
            ]
    body += [r"\end{document}"]
    (doc / "Phase_4_Network_Atlas.tex").write_text("\n\n".join(body) + "\n")


atlas_document()
print("Wrote both document inputs,", len(cards), "registered and exploratory figure plates.")
