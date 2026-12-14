"""Captions, quantitative legends and the absolute probability ledgers for the atlas."""

from .reporting import puttex, esc, table, phrase, num, pct, ci
from .common import *
from .design import PRIMARY, order


def atlas(ledgers, main, sec, cal, fs, ctrl):
    pages = []

    def page(section, title, figure, caption, body="", height=".61"):
        pages.append(
            r"\page{"
            + esc(section)
            + "}{"
            + esc(title)
            + "}\n"
            + body
            + "\n"
            + (r"\plate{" + figure + "}{" + height + "}\n" if figure else "")
            + r"\captext{"
            + esc(caption)
            + "}"
        )

    page(
        "Reading guide",
        "One history generates a family of directed probabilities",
        "primary",
        "Green and rust identify Qwen and Phi here. The square symbol uses another eligible family with the same schedule. A positive raw RDM correlation can come from that common schedule.",
        "Read a cue-to-response arrow from left to right. Its probability includes the registered native spellings and the end-of-message token. Other responses share a residual bin. A matched pair of writers supplies four networks for the binary task and eight for the four-history task. Each row of a matrix describes a different elicited cue. The model receives these probes in independent branches.",
        ".42",
    )
    for fid, (f, ledger, topic, margin) in ledgers.items():
        m = "qwen" if fid in ("F31", "P016") else "phi"
        old = fid.startswith("F")
        case_type = (
            "Phase 4 exploratory case"
            if old
            else "Prospectively assigned Phase 5 example"
        )
        page(
            case_type,
            fid + " · " + topic,
            "fingerprint_" + m + "_" + fid,
            "Four aligned panels use the same coordinates and probability scale. Each displays two pooled leading named targets per cue, with the absolute probability printed beside the response. The full edge ledger preserves the other measured targets.",
            r"\deck{"
            + esc(
                m.title()
                + " · "
                + ("Correct" if margin > 0 else "Reversed" if margin < 0 else "Tied")
                + " six-cue pairing · signed margin "
                + num(margin, 6)
            )
            + "}",
            ".57",
        )
        page(
            case_type,
            "Contributions and the exchanges behind " + fid,
            "contributions_" + m + "_" + fid,
            "The left panel ranks terms by the absolute product of square-root changes. Green and blue show reproducible increases and decreases in AB. Rust marks opposing directions. The right panel shows the change in percentage points in each wording. The table includes the other-response mass for the highlighted cue.",
            r"\textbf{Wording 1.} "
            + phrase(f, 0)
            + r"\quad\textbf{Wording 2.} "
            + phrase(f, 1)
            + "\n"
            + ledger,
            ".43",
        )
    # Selection after observation illustrates success, failure and ambiguity.
    from .figures import retrospective_cases, textrows

    all_edges = textrows(OUT / "tables/edges.csv.gz")
    catalogue = []
    for label, row in retrospective_cases(read_rows(OUT / "tables/families.csv")):
        model, fid = row["model"], row["family"]
        f = next(item for item in fs if item["id"] == fid)
        observed = [e for e in all_edges if e["model"] == model and e["family"] == fid]
        named = [e for e in observed if e["response"] != "<other>"]
        edge = named[
            int(tensor([float(e["contribution"]) for e in named]).abs().argmax())
        ]
        other = next(
            e
            for e in observed
            if e["response"] == "<other>" and e["cue"] == edge["cue"]
        )
        ledger = table(
            ["Complete event", "AB 1", "BA 1", "AB 2", "BA 2", "Signed product / 6"],
            [
                [
                    e["cue"] + " / " + e["response"].replace("<other>", "other"),
                    *[num(float(e[k]), 5) for k in ("AB1", "BA1", "AB2", "BA2")],
                    num(float(e["contribution"]), 7),
                ]
                for e in (edge, other)
            ],
        )
        excerpt = [phrase(f, r) for r in (0, 1)]
        page(
            "Post hoc example · " + model.title(),
            fid + " · " + label,
            "contributions_" + model + "_" + fid,
            "The example was identified after measuring the eligible cohort. The ledger gives the largest absolute named contribution and the residual for the same cue. Each cell is an absolute probability on a zero-to-one scale.",
            r"\textbf{"
            + esc(" and ".join(f["topics"]))
            + r".} Six-cue margin "
            + num(float(row["margin"]), 7)
            + ", four-condition correlation "
            + num(float(row["rdm_r"]))
            + r". \textbf{Wording 1.} "
            + excerpt[0]
            + r" \textbf{Wording 2.} "
            + excerpt[1]
            + "\n"
            + ledger,
            ".42",
        )
        catalogue.append(
            dict(
                model=model,
                family=fid,
                selection=label,
                margin=float(row["margin"]),
                rdm_r=float(row["rdm_r"]),
                topics=f["topics"],
                edge=edge,
                residual=other,
                first_exchange=[f["versions"][r][0][0]["qa"] for r in (0, 1)],
            )
        )
    put(OUT / "tables/illustrative_ledgers.json", catalogue)
    for m in ("qwen", "phi"):
        page(
            "Measured square network",
            m.title() + " · four complete-response networks",
            "square_" + m,
            "The same 64 measured concepts appear in all panels. A common top-two-neighbor display mask uses the four-cell mean. The saved complete graph contains all 4,032 directed nonself pairs. Node coordinates and sizes are shared across architectures. A common log display scale with a 0.005 probability reference makes low-probability links visible.",
            height=".75",
        )
        page(
            "Signed network",
            m.title() + " · strengthening, weakening and opposing changes",
            "signed_network_" + m,
            "Arrows show the 26 largest absolute named nonself products on the P016 square. Green indicates reproducible strengthening in AB, blue reproducible weakening, rust contradictory directions and gray any edge with a change at or below twice the larger development direct or cache discrepancy in either wording. Node size follows absolute cue contribution. The bars include self and residual coordinates.",
            height=".70",
        )
        page(
            "Native Gephi · P016",
            m.title() + " · measured neighborhoods and bridge concepts",
            "gephi_" + m + "_preview",
            "The native Gephi Toolkit rendered four pooled leading outgoing named neighbors per node. All 64 nodes and 256 directed links were independently reimported. Color follows the shared spectral partition. The print weight is 0.30 plus 1.55 times the square root of pooled probability. Labels use collision suppression. The complete GEXF retains every name and signed edge attribute.",
            height=".76",
        )
        page(
            "Relational geometry",
            m.title() + " · family match against the same schedule",
            "rdm_" + m,
            "Cells are squared Hellinger distances averaged across the six original cues, multiplied by 1,000. Colors and annotations have the same scale on all three matrices. Each of the six off-diagonal pairs enters the correlation once. W0 and W1 are the displacement-matched within-topic permutations.",
            height=".60",
        )
        page(
            "History correspondence",
            m.title() + " · a four-history reconstruction",
            "projection_" + m,
            "On the left, eight networks share principal axes in square-root probability space. Green circles and rust squares denote the two wordings. The right-hand assignment uses the full network and independently permuted query identifiers. Green lines are correct after unblinding. Rust lines identify assignment errors.",
            height=".63",
        )
    page(
        "Matching performance",
        "How the difficulty changes with the number of histories",
        "multiway",
        "D1 predicts each query on its own. D2 assigns all queries jointly. D3 receives only the internal distances. The dashed line shows individual chance performance. A two-history RDM has an exact swap symmetry. Bands are pointwise whole-family intervals.",
    )
    page(
        "Stability and geometry",
        "Corresponding edges can disagree while distances agree",
        "edge_geometry",
        "Horizontal position measures correlation between signed named edge changes across the two wordings. Vertical position measures RDM correlation. Each point is one naturally eligible family. Colors show correct or reversed blocked-order matching.",
    )
    page(
        "Magnitude and identification",
        "Which displacements identify the earlier order?",
        "displacement_recovery",
        "Left, naturally eligible families are ranked into quartiles by mean AB–BA total variation within each checkpoint. Bars are pointwise family-bootstrap intervals conditional on those groups. Right, each dot compares the two wordings of one labeled pair of orders in a prospectively assigned family. Teal squares identify AB–BA, rust diamonds identify W0–W1 and gray circles show the other four pairs. The dotted diagonal marks equal squared Hellinger distances.",
    )
    page(
        "Cue population",
        "Recovery on the independent expanded cue battery",
        "cue_count",
        "The 128-cue development pool supplied a frozen 64-cue battery. Curves compare subsets of measured cues ordered by an independent development statistic. The opposite architecture supplies the transfer ranking. Results use the eligible subset of 32 assigned evaluation families.",
    )
    page(
        "Contribution concentration",
        "How much of the observed score can a few cues supply?",
        "cumulative",
        "Cues are ordered within each family by absolute contribution. The absolute curve reaches one by construction. The signed curve retains cancellation. Ranking after measurement describes the family and cannot select cues prospectively.",
    )
    page(
        "Sensitivity",
        "Effects of removal, entropy and perturbation size",
        "cue_diagnostics",
        "Left, remove the largest absolute contributors from the six-cue score. Middle, each point is one development-selected cue tested on new families. Right, total variation and geometric agreement are different measurements of the same family. PP denotes percentage points.",
    )
    page(
        "Information",
        "Lower bounds from one query or an anonymous pair",
        "information_cues",
        "A query and a jointly decoded pair supply different observations. Both targets here have two equiprobable labels. Zero is included wherever the accuracy interval crosses chance. A near-zero lower bound leaves the actual mutual information unresolved.",
    )
    page(
        "Common endings",
        "Displacement, recovery and geometry across elapsed exchanges",
        "temporal",
        "The same finite set of assigned families is observed at eight lags. Natural eligibility can change with the lag. The complete-family subset and cross-lag results are available in the report and tables.",
        height=".70",
    )
    page(
        "Information over time",
        "Four-order query and permutation bounds by lag",
        "information_lag",
        "The possible labels are four for a single query and 24 for the full assignment. Bands propagate the whole-family accuracy interval through the error bound. The curves refer to the indicated fixed reference protocol.",
    )
    page(
        "Architecture transfer",
        "Cross-model matching after independent rewriting",
        "architecture",
        "The scatter compares the two within-architecture margins on common eligible families. The curves use references from one architecture and anonymous queries from the other. The common features are measured named concepts and the aggregate residual.",
    )
    page(
        "Alternative explanations",
        "Result sensitivity to cues, history and factual content",
        "controls",
        "The natural registered sample is the starting point. Strict cues pass the adjudicated relatedness and literal-word filters. A separately fitted model removes the text-predicted square-root contrast out of sample. Intervals resample whole families.",
    )
    page(
        "Computational access",
        "Changing attention to the earlier conversation",
        "access",
        "The horizontal coordinate is mean absolute total variation in percentage points. The matched early and unrelated restrictions remove equally many keys during each probe. The shared neutral replacement preserves native positions.",
    )
    page(
        "Internal representations",
        "Recovery at the factual question, digit and probe",
        "internal",
        "Layer numbers refer to each architecture. The query-content and prediction positions are distinct in the native chat template. All comparisons of hidden directions stay within one architecture. These projected measurements are separate from output-network classification.",
    )
    puttex("atlas", "\n\n".join(pages))
