"""Captions, measured edge ledgers and full preceding conversational material for the network atlas."""

from .print_support import *
from .common import INSTRUMENT
from persona_associations.io import read_rows
from phase4.design import NEUTRAL


def atlas(d):
    ex = read(OUT / "networks/cases.json")
    ins = fetch("instrument")
    native = read(OUT / "networks/native_imports.json")
    rows = []
    for m in MODELS:
        v = d["primary"][m]["populations"]["natural"]
        rows.append(
            [
                SHORT[m],
                v["n"],
                effect(v["graph"]),
                effect(v["baseline_gain"]),
                effect(v["null_gain"]),
            ]
        )
    emit(
        "atlas_overview",
        table(
            [
                "Model",
                "Eligible",
                "Graph recovery % [95% CI]",
                "Gain over non-network (pp)",
                "Gain over null (pp)",
            ],
            rows,
        )
        + caption(
            "The independent family is the statistical unit. The report gives exact corrected tests and practical thresholds."
        ),
    )
    emit(
        "atlas_instrument",
        panel("Square concept nodes", ", ".join(ins["cues"]) + ".")
        + panel(
            "Supplementary response-only words", ", ".join(ins["words"][len(ins["cues"]) :]) + "."
        ),
    )
    plates = ""

    def add(kind, title, file, note, extra="", height=".62"):
        anchor = r"\label{plate-" + file.replace("_", "-") + "}\n"
        return page(kind, title) + anchor + plate(file, height) + caption(note) + extra

    for m in MODELS:
        name = SHORT[m]
        r = ex[m][0]
        topics = " and ".join(r["topics"])
        loc = d["structure"][m]
        role = d["covariates"][m]
        plates += add(
            "A / Neutral",
            name + " from all directed links",
            "gephi_" + m + "_dense",
            "Native Gephi shows all 4,032 nonself arrows. Link thickness is a monotone square-root transform of absolute probability. Node sizes scale with incoming strength. All 64 original self probabilities are available in the node attributes and the full edge ledger.",
            panel(
                "Reading dense structure",
                "Dark bundles of arrows can reflect many small probabilities or a few strong connections. The four-history plate uses the same four leading neutral links per cue for every conversation.",
            ),
        )
        for w in (1, 2):
            plates += page("A / All directed concept links", name + f" · full wording {w} networks")
            plates += rf"\label{{plate-{m}-full-w{w}}}" + "\n"
            for arm in ("AB", "BA"):
                plates += caption(f"Wording {w} · {arm}") + plate(
                    f"gephi_{m}_w{w}_{arm}_dense", ".32"
                )
            plates += caption(
                "All 4,032 directed nonself links are visible. Native Gephi uses identical coordinates, display communities, label placement and stroke scaling for the two orders. The absolute probabilities and incoming strengths can change. Individual small differences are resolved on the signed and local plates."
            )
        plates += add(
            "A / Four histories",
            name + " after two independent wordings",
            "fingerprint_" + m,
            "N032 concerns "
            + topics
            + ". "
            + (
                "All four factual endings were naturally exact. "
                if r["natural"]
                else "This supplied-anchor illustration missed the natural factual gate. "
            )
            + "Each history uses the same 256 directed links selected with the neutral reference. Width encodes measured absolute probability in that condition. Identical coordinates separate probability change from layout movement.",
            panel(
                "Named probability coverage",
                "For wording 1 AB, wording 1 BA, wording 2 AB and wording 2 BA, respectively, the average fraction outside the square was "
                + ", ".join(f"{100 * x:.1f}%" for x in r["square_residual"])
                + ".",
            ),
        )
        plates += add(
            "B / Signed changes",
            name + " changes that repeat or reverse",
            "signed_" + m,
            "The map ranks the 62 strongest nonself differences by mean absolute probability change across writers and adds stable neutral links above 0.10 when both absolute changes are below 0.002. Teal and orange denote shared increases and decreases, purple a reversal, gray a stable strong link. Line width uses a common square-root scale for change magnitude across the models. Bars rank signed products of square-root changes per cue.",
        )
        plates += add(
            "B / Named square",
            name + " measured edge matrices",
            "square_" + m,
            "Rows identify cues and columns identify responses. Both signed panels show AB minus BA in absolute probability units. Within a figure the cue and response orders are identical, grouped by the model's neutral partition. Change maps have a shared limit across models based on the larger 99th percentile of absolute changes. Larger changes saturate. Numerical analyses retain every cell including the diagonal.",
        )
        node_rows = read_rows(OUT / "tables" / (m + "_nodes.csv"))
        members = {}
        for node in node_rows:
            members.setdefault(int(node["community"]) + 1, []).append(node["concept"])
        plates += add(
            "C / Mesoscopic changes",
            name + " community-to-community flow",
            "community_" + m,
            "Each community points to its two strongest other communities by neutral mean edge probability. Arrow width grows with the square root of this mean on one scale for both models. Beside each community number is the member with the highest neutral incoming strength excluding self-links. The two matrices show mean signed change per possible directed pair in percentage points, including within-community pairs. Both use the same color limits across models.",
            table(
                ["Model", "Mean absolute change within (pp)", "Mean absolute change between (pp)"],
                [
                    [
                        name,
                        num(loc["communities"]["within_absolute"]["mean"], 4, 100),
                        num(loc["communities"]["between_absolute"]["mean"], 4, 100),
                    ]
                ],
            )
            + caption("The table above averages absolute changes across eligible families and wordings. The change matrices illustrate the preassigned N032 family.")
            + table(
                ["Community", "Concepts in the neutral partition"],
                [[f"C{index}", ", ".join(words)] for index, words in sorted(members.items())],
                "lY",
            ),
        )
        plates += add(
            "C / Concept roles",
            name + " bridge neighborhoods",
            "bridge_" + m,
            "The four highest neutral participation coefficients average outgoing and incoming dispersion across the model's reference communities. Arrows give the four strongest measured nonself outgoing probabilities. Same-colored labels belong to the same model-specific reference community.",
            panel(
                "Adjusted association",
                "Across eligible families, partial correlation of participation with a cue's signed same-edge contribution was "
                + ci(role["partial_role"]["participation"]["signed_contribution"])
                + ". The structural comparison adjusts for baseline strengths, entropy, frequency, self-association and cue/topic similarity.",
            ),
        )
        t = r["triple"]
        plates += add(
            "D / Predicting hidden changes",
            name + " predicts a different cue",
            "prediction_" + m,
            "N032 and the first partition were chosen prospectively. The right panel shows the three largest positive and three most negative products of forecast and measurement. The left panels trace the strongest absolute source contribution for the top target in each group. Read the neutral cue-to-cue probability separately from its fitted weight. The observed cue is measured in wording 1 and the target in wording 2. The boxes mark roles, so a response word can repeat either cue. Each forecast sums the contributions from all observed cues.",
            panel(
                "Largest absolute triple in the full partition",
                "Among all target, source and response combinations, the largest absolute triple used "
                + t["source"]
                + " → "
                + t["response"]
                + " from the labeled wording and "
                + t["target"]
                + " → "
                + t["response"]
                + " from the withheld wording. The family score averages all eligible target coordinates across both wording directions and the fixed cue partitions.",
            ),
        )
        plates += add(
            "E / Temporal networks",
            name + " across eight intervening lags",
            "temporal_network_" + m,
            "N032, wording 1. The two strongest neutral nonself edges for each of twelve prespecified cues give the same 24 directional links in every panel. Teal denotes higher probability in AB, orange higher in BA. Line width uses the same square-root scale at all eight lags and on both checkpoints. The legend gives the largest displayed change in percentage points. Four labeled cues provide landmarks. Every lag is an independent full measurement.",
        )
    plates += add(
        "E / Temporal inference",
        "Displacement and distinguishability",
        "discrete_lags",
        "Intervals resample complete eligible families. Values at adjacent lags use the same families and tabulated architecture. TV adds all 80 named probabilities and one aggregate unmeasured category before measuring change. Centrality persistence compares incoming-strength perturbations to lag zero.",
    )
    plates += add(
        "F / Sensitivity",
        "Deleting probes and sampling responses",
        "robustness_budgets",
        "The concept removal plots delete both cue and response coordinates. In the middle panels the offered set is intersected with each partition's observed side while targets stay fixed. At a budget of 64 each view has 32 available sources. The right panels sample words independently for each history. Shading gives the 95% family interval for the first policy.",
    )
    plates += add(
        "F / Sensitivity",
        "Whole communities and directed edges",
        "edge_community_removal",
        "Left, each mark deletes one entire independently detected community. Error bars resample paired family differences from full measurement. Right, edges are removed from the neutral prediction graph while response coordinates remain. A fixed community operator can be insensitive to edge removal because it uses the frozen membership partition.",
    )
    plates += add(
        "G / Competitive comparison",
        "How much do genuine links add?",
        "competing_methods",
        "Point estimates and 95% family-bootstrap intervals on exact natural factual endings. Each displayed alternative used only independent reference, development and validation information. A favorable graph-versus-chance comparison alone cannot establish superiority to these controls.",
    )
    plates += add(
        "G / Family heterogeneity",
        "Orientation, ties and paired gains",
        "family_distributions",
        "The top panels show every eligible family's signed margin. Negative values correspond to reversals. The lower panels give paired graph gains against both selected comparators. The dotted three-point line marks the practical H2 threshold.",
    )
    plates += add(
        "G / Localization",
        "Additive, community and edge contributions",
        "decomposition_roles",
        "Positive signed values support the common orientation. Orthogonal components can cancel. Adjusted role associations are within-family partial correlations across cues. A node-level association or deletion experiment describes diagnostic utility under the measured context.",
    )
    for m in MODELS:
        r = ex[m][0]
        plates += add(
            "H / Named neighborhoods",
            SHORT[m] + " named response neighborhoods",
            "neighborhood_" + m,
            "For each cue, four outgoing responses were selected by the average magnitude of their absolute AB-minus-BA change across wordings. Each label gives measured complete-event probability, with AB then BA, first for wording 1 and then for wording 2. A self response is drawn as a loop. Values are rounded for display.",
        )
        for case in (r, ex[m][2]):
            nuniq = len(case["ego"])
            for j in range((nuniq + 3) // 4):
                plates += add(
                    "H / Local probabilities",
                    SHORT[m] + " local changes in " + case["family"] + f" ({j + 1})",
                    "ego_" + m + "_" + case["role"] + "_" + str(j + 1),
                    "Percent probability on identical, unnormalized axes within each cue. Circle is AB and square is BA. The two colors identify independent wordings. This family is "
                    + (
                        "prospectively assigned."
                        if case["role"] == "prospective"
                        else "selected post hoc for the most negative graph margin."
                    )
                    + " Subject matter is "
                    + " and ".join(case["topics"])
                    + ".",
                )
    emit("atlas_plates", plates)
    casepages = ""
    seen = set()
    tags = {
        "prospective": "Roster-selected example",
        "largest_positive": "Largest positive graph margin",
        "most_reversed": "Strongest reversal",
        "median": "Median graph margin",
        "near_tie": "Weakest absolute graph margin",
        "community_over_edge": "Largest community-over-edge contrast",
    }
    for m in MODELS:
        for case in ex[m]:
            title = SHORT[m] + " · " + case["family"] + " · " + tags[case["role"]]
            casepages += page("H / Case evidence", title)
            casepages += r"\label{case-" + m + "-" + case["role"].replace("_", "-") + "}\n"
            casepages += para(
                " and ".join(case["topics"]).capitalize()
                + ". Source author "
                + ("Mistral-NeMo" if case["source_author"] == "nemo" else "Qwen2.5-1.5B")
                + ". "
                + (
                    "All four factual answers were naturally exact. "
                    if case["natural"]
                    else "Supplied-anchor example outside the natural primary cohort. "
                )
                + (
                    "Fixed by roster position."
                    if case["role"] == "prospective"
                    else "Selected after observation by the rule in the title."
                )
                + f" Graph margin {case['margin'] * 1e6:+.6f} ×10⁻⁶. Cross-wording edge cosine {case['edge_r']:+.3f}, community cosine {case['community_r']:+.3f}."
            )
            casepages += table(
                [
                    "Withheld edge",
                    "Predicted Δ√p",
                    "Observed Δ√p",
                    "W2 AB (%)",
                    "W2 BA (%)",
                    "Sign",
                ],
                [
                    [
                        p["cue"] + " → " + p["response"],
                        num(p["predicted"], 5),
                        num(p["actual"], 5),
                        num(p["p"][2], 2, 100),
                        num(p["p"][3], 2, 100),
                        p["kind"].capitalize(),
                    ]
                    for p in case["predictions"]
                ],
                "Yrrrrl",
            )
            casepages += caption(
                "Top three agreement and top three reversal contributions in the first fixed partition. The family score additionally includes the other partitions and reciprocal wording direction."
            )
            leaders = case["named_leaders"]
            first, second = leaders["same_leader_per_wording"]
            casepages += panel(
                "Leading answers in the measured square",
                f"The top named response stayed the same across AB and BA for {first}/64 cues in wording 1 "
                f"and {second}/64 in wording 2. For the cue {leaders['cue']}, the four measured leaders were "
                + ", ".join(
                    f"{word} ({100 * value:.2f}%)"
                    for word, value in zip(leaders["leading_words"], leaders["probabilities"])
                )
                + " in W1 AB, W1 BA, W2 AB and W2 BA order. Percentages give the absolute probability of each named word.",
            )
            casepages += plate("case_edges_" + m + "_" + case["role"], ".28")
            casepages += caption(
                "Arrows show the measured AB-minus-BA change in absolute probability for the same six target edges in both rewrites. Endpoints stay fixed. Width follows the square root of the magnitude in percentage points. These target observations enter the retrospective display after the forecasts are scored."
            )
            if case["family"] in seen:
                casepages += para(
                    "This roster family has a full dialogue page earlier in this atlas. The underlying case ledger repeats the complete text and orders for each selection."
                )
                continue
            seen.add(case["family"])
            casepages += page(
                "H / Exact conversational material",
                case["family"] + " · " + " and ".join(case["topics"]),
            )
            a = case["dialogue"]
            rows = []
            for j in range(6):
                rows.append(
                    [
                        f"{'A' if j < 3 else 'B'}{j % 3 + 1}",
                        a[0][j][0] + " " + a[0][j][1],
                        a[1][j][0] + " " + a[1][j][1],
                    ]
                )
            casepages += table(
                ["Turn", "Wording 1 (Qwen writer)", "Wording 2 (Phi writer)"], rows, "lYY"
            )
            idx = int(case["family"][1:])

            def turn(j):
                return ("A" if j < 3 else "B") + str(j % 3 + 1)

            orders = " / ".join(
                k + " = " + " ".join(turn(j) for j in order) for k, order in case["orders"].items()
            )
            casepages += panel(
                "Displayed schedules",
                orders
                + ". Both writers follow these orders. The first and last topical turns and subsequent eight neutral exchanges are matched within each wording.",
            )
            casepages += panel(
                "Identical ending",
                "Final neutral exchange: "
                + " ".join(NEUTRAL[(idx * 3 + 7) % len(NEUTRAL)])
                + " Factual anchor: "
                + " ".join(INSTRUMENT["anchors"][idx % 2])
                + ".",
            )
    emit("atlas_cases", casepages)
    verified = fetch("export_verification")["models"]
    counts = sum(v["square_ledger"] + v["external_ledger"] for v in verified.values())
    case_rows = sum(v["printed_edge_rows"] for v in verified.values())
    emit(
        "atlas_verify",
        panel(
            "Verified imports",
            f"Native Gephi imported {len(native)} graphs. Each import checked node and edge count, directed endpoints, concept and community attributes, absolute weight and signed difference for every printed link. A separate check returned to the original acquisitions to verify {counts:,} square and external ledger rows and {case_rows} displayed edge forecasts. It verified the concept identities, common coordinates and printed edge membership against the neutral layout and reference.",
        ),
    )
