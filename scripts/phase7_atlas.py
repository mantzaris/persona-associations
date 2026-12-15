"""Generate the complete role dictionaries, cases, literal dialogues, linked references and report tables."""

from phase7_report import *


def comparison_sources():
    refs = json.loads((root / "data/phase7/literature.json").read_text())
    outp = []
    for j, r in enumerate(refs):
        if j in (5, 14):
            outp.append(
                r"\page{Literature}{"
                + (
                    {
                        5: "Block models, signal compression and graph limits",
                        14: "Context and comparative association networks",
                    }[j]
                )
                + "}"
            )
        title = esc(r["title"])
        auth = esc(r["authors"])
        url = r["url"].replace("%", r"\%")
        outp.append("{\\small ")
        outp.append(
            r"\textbf{"
            + auth
            + " ("
            + r["year"]
            + r").} \studyref{"
            + url
            + "}{"
            + title
            + "}. "
            + esc(r["finding"])
            + " "
            + esc(r["extension"])
            + r"}\par"
        )
    put("references", "\n".join(outp))


def make_role_pages(sem):
    pages = []
    for m in mods:
        cfg = read("observers")["models"][m]
        basis = cfg["methods"][cfg["choices"]["population"].split(".")[0]]["basis_key"]
        for fit, label in (
            ("co_dc_8", "Eight-group directed co-blocks"),
            (basis, "Registered predictor roles"),
            ("mixed_16", "Mixed memberships at the best reconstruction size"),
        ):
            info = sem[m]["groups"][fit]
            for side in ("source", "destination"):
                v = info[side]
                lines = []
                for g in v["members"]:
                    words = ", ".join(map(esc, g["words"]))
                    dest = ", ".join(map(esc, g["typical_counterparts"]))
                    lines.append(
                        [
                            g["group"] + 1,
                            words,
                            dest,
                            esc(g["strongest_topic"])
                            + " ("
                            + str(g["topic_members"])
                            + ")",
                        ]
                    )
                role = "Cue" if side == "source" else "Response"
                pages.append(
                    r"\page{C \enspace / \enspace Population dictionary}{"
                    + names[m]
                    + " "
                    + role.lower()
                    + " roles}"
                )
                pages.append(r"\subsection*{" + label + "}")
                pages.append(
                    table(
                        [
                            "Role",
                            "Member concepts by role-profile centrality",
                            "Characteristic "
                            + ("responses" if side == "source" else "cues"),
                            "Most common instrument theme",
                        ],
                        lines,
                        "rYYY",
                    )
                )
                pages.append(
                    r"\captext{Each list orders members by similarity to its centroid in a fourth neutral history. Characteristic counterparts are the three largest held-neutral aggregate "
                    + (
                        "responses to these cues"
                        if side == "source"
                        else "cue contributions to these responses"
                    )
                    + ". The theme column counts the most represented theme. Machine-readable records include its adjusted enrichment probability. All assignments and the continuous mixed weights are released.}"
                )
                pages.append(r"\plate{C_themes_" + m + "_" + fit + "_" + side + r"}{.27}")
                pages.append(r"\captext{Cell labels count words in a role and an instrument theme. An asterisk marks one-sided hypergeometric enrichment at a Benjamini--Hochberg adjusted $q\leq0.05$ over all role-by-theme cells of this fit and direction. Blank cells contain zero words.}")
                if fit == "mixed_16":
                    pages.append(
                        r"\smaller{Mixed memberships are continuous. The dictionary displays each word under its largest coefficient. A group with no hard maximum may still carry positive probability.}"
                    )
                elif (
                    cfg["methods"][cfg["choices"]["population"].split(".")[0]].get(
                        "basis_key"
                    )
                    == fit
                    and "tied" in fit
                ):
                    pages.append(
                        r"\smaller{This predictor ties cue and response membership. The characteristic counterpart column still measures a different direction in each role.}"
                    )
    put("role_dictionary", "\n\n".join(pages))


def print_cases():
    d = read("networks/cases")
    pg = []
    summary = []
    families = {}
    role_text = {
        "assigned": "Assigned before evaluation",
        "largest_positive": "Largest positive",
        "median": "Median eligible",
        "most_reversed": "Largest reversal",
        "historically_selected": "Selected in Phase 6",
    }
    for m in mods:
        for c in d[m]:
            fid = c["id"]
            families.setdefault(fid, c)
            summary.append(
                [
                    names[m],
                    role_text[c["type"]],
                    esc(fid),
                    esc(" and ".join(c["topics"])),
                    val(c["angle"]),
                ]
            )
            pg.append(
                r"\page{I \enspace / \enspace "
                + names[m]
                + "}{"
                + esc(fid)
                + " "
                + role_text[c["type"]].lower()
                + "}"
            )
            pg.append(r"\deck{" + esc(" and ".join(c["topics"])) + "}")
            pg.append(
                "The endpoint-disjoint family cosine was "
                + val(c["angle"])
                + ". The same-cue cross-wording cosine was "
                + val(c["samecue_edge_cos"])
                + " at the edge level and "
                + val(c["samecue_role_cos"])
                + " in the eight-group representation. The conversation "
                + ("met" if c["eligible"] else "missed")
                + " exact factual eligibility. "
                + r"\goto{transcript-"
                + fid
                + r"-1}{First wording}\quad\goto{transcript-"
                + fid
                + "-2}{Second wording}."
            )
            notable = []
            for ex in c["examples"]:
                notable.append(
                    [
                        esc(" to ".join(ex["source"])),
                        esc(" to ".join(ex["target"])),
                        sci(ex["strongest_source_contribution"]),
                        sci(ex["predicted_sqrt"]),
                        sci(ex["actual_sqrt"]),
                    ]
                )
            pg.append(
                r"\subsection*{A concrete observed contribution to a withheld edge}"
            )
            pg.append(
                table(
                    [
                        "Observed edge",
                        "Withheld edge",
                        "One contribution",
                        "Total forecast",
                        "Measured",
                    ],
                    notable,
                    "YYrrr",
                )
            )
            pg.append(
                r"\captext{For the first frozen concept split and wording direction, each row chooses one measured target and its largest absolute source-edge contribution. The other observed terms can reinforce or oppose that contribution. Choices illustrate one agreeing and one reversing edge, where available.}"
            )
            pg.append(r"\subsection*{Actual named-event probabilities}")
            lines = []
            for w in c["concepts"]:
                lines.append(
                    [
                        esc(w["cue"]),
                        esc(w["response"]),
                        *[sci(t) for t in w["probabilities"]],
                    ]
                )
            pg.append(
                table(
                    ["Cue", "Response", "W1 AB", "W1 BA", "W2 AB", "W2 BA"],
                    lines,
                    "lYrrrr",
                )
            )
            pg.append(
                r"\captext{For each fixed cue the displayed nonself destination maximizes the absolute product of the two wording changes within this family. These local illustrations were selected retrospectively. Both wordings retain their signs in the numerical release.}"
            )
            if c["type"] in ("assigned", "most_reversed"):
                pg.append(r"\plate{I_concepts_" + m + "_" + c["type"] + "}{.24}")
            if c["type"] == "historically_selected":
                study = [v for v in read("historical_N133")["rows"] if v["model"] == m]
                definitions = []
                for label, assign, weighting in (
                    ("Full edges", "word_edges", "full"),
                    ("Earlier communities, means", "phase6_communities", "equal_block_means"),
                    ("Earlier communities, edge weights", "phase6_communities", "edge_weighted_projection"),
                    ("Directed roles, means", "phase7_directed_roles", "equal_block_means"),
                    ("Directed roles, edge weights", "phase7_directed_roles", "edge_weighted_projection"),
                ):
                    vv = [next(row for row in study if row["transform"] == tr and
                               row["assignment"] == assign and row["weighting"] == weighting)
                          for tr in ("absolute", "square_root")]
                    definitions.append([label, *[val(row["case_cosine"]) for row in vv],
                                        *[val(row["other_mean_cosine"]["mean"]) for row in vv]])
                pg.append(r"\subsection*{Replaying the originally selected contrast}")
                pg.append(table(["Coordinate weights", "N133, abs.", "N133, sqrt",
                                 "Others, abs.", "Others, sqrt"], definitions, "Yrrrr"))
                pg.append(r"\captext{Cosines compare the two rewrites. Other values average the remaining eligible Phase 6 evaluation families. Equal-block means weight each aggregate equally. The orthogonal projection weights each pair by the number of underlying edges. The Qwen case was selected for its extreme absolute-probability, equal-community-mean result.}")
                pg.append(
                    r"\smaller{N133 was an earlier selected example. Its same-cue representation comparison is descriptive and does not enter the fresh cohort.}"
                )
    put(
        "case_index",
        table(
            ["Model", "Selection", "Family", "Topics", "Disjoint cosine"],
            summary,
            "ll lYr".replace(" ", ""),
        ),
    )
    for fid, c in families.items():
        for i, w in enumerate(c["wordings"]):
            pg.append(
                r"\page{I \enspace / \enspace Verbatim materials}{"
                + esc(fid)
                + " wording "
                + str(i + 1)
                + r"}\label{transcript-"
                + fid
                + "-"
                + str(i + 1)
                + "}"
            )
            pg.append(r"\deck{" + esc(" and ".join(c["topics"])) + "}")
            pg.append(
                "Both orders contain the same six exchanges. Their canonical exchange numbers are shown below. AB uses "
                + ", ".join(str(x + 1) for x in c["order_ab"])
                + ". BA uses "
                + ", ".join(str(x + 1) for x in c["order_ba"])
                + "."
            )
            lines = [[j + 1, esc(q), esc(a)] for j, (q, a) in enumerate(w)]
            pg.append(table(["Exchange", "User", "Assistant"], lines, "rYY"))
            if i == 0:
                pg.append(r"\subsection*{Eight common exchanges after either order}")
                pg.append(
                    table(
                        ["Turn", "User", "Assistant"],
                        [
                            [j + 1, esc(q), esc(a)]
                            for j, (q, a) in enumerate(c["common_followup"])
                        ],
                        "rYY",
                    )
                )
            else:
                pg.append(
                    r"\smaller{The eight identical following exchanges are printed with this family's \goto{transcript-"
                    + fid
                    + "-1}{first wording}.}"
                )
            pg.append(r"\subsection*{Identical final factual exchange}")
            pg.append(
                r"\textbf{User}\quad "
                + esc(c["factual"][0])
                + r"\par\textbf{Assistant}\quad "
                + esc(c["factual"][1])
            )
    put("case_pages", "\n\n".join(pg))


def main():
    sem = report()
    comparison_sources()
    make_role_pages(sem)
    print_cases()
    import phase7_assessment

    phase7_assessment.main()
    import phase7_cost_tables
    phase7_cost_tables.run()
    files = read("networks/index")
    native = read("networks/native_imports")
    assert len(native) == len(files)
    put(
        "atlas_exports",
        para(
            "The release contains "
            + str(len(native))
            + " native-verified GEXF networks. Complete word graphs contain 64 labeled nodes, 4,096 directed weights and 64 self-loops. Each checkpoint also has a directed 16-node bipartite population graph. Complete edge tables include absolute and signed values, with lossless gzip compression and deterministic timestamps.",
            r"\texttt{results/ada\_associations\_v7/networks/} contains the shared word coordinates, node attributes, both source and destination labels, absolute directed tables, signed graphs, cases and native read-back receipts. The population parameter archives contain all resolutions, hard and mixed assignments, interaction matrices and emissions. The figure metadata archive records the plotted numerical curves.",
            r"\studyref{https://github.com/mantzaris/persona-associations}{Project repository}\quad\studyref{https://github.com/mantzaris/persona-associations/commit/f0858875dbc1f3c77c23c5035ba02ada7f334fcc}{Frozen prospective registration}.",
        ),
    )
    print("Generated", len(list(gen.glob("*.tex"))), "TeX inputs")


if __name__ == "__main__":
    main()
