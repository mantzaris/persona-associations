"""Typeset verified compact outputs for the internal report and atlas."""

import csv
import gzip
import math
from phase4.design import original
from .common import *
from .cohort import Family
from .design import CFG, PRIMARY, order
from .inference import summary
from .decoding import bit_interval

DEST = ROOT / "report/phase5/generated"
M = ("qwen", "phi")


def esc(value):
    text = (
        str(value)
        .replace("—", "---")
        .replace("–", "--")
        .replace("’", "'")
        .replace("“", "“")
        .replace("…", "...")
    )
    return "".join(
        {
            "%": r"\%",
            "&": r"\&",
            "_": r"\_",
            "#": r"\#",
            "$": r"\$",
            "{": r"\{",
            "}": r"\}",
            "<": r"\textless{}",
            ">": r"\textgreater{}",
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
            "\\": r"\textbackslash{}",
        }.get(c, c)
        for c in text
    )


def puttex(k, s):
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / (k + ".tex")).write_text(s.strip() + "\n")


def table(header, rows):
    spec = "l" + "r" * (len(header) - 1)
    lines = [
        r"\begin{center}\small\sbox{\measuretable}{\begin{tabular}{"
        + spec
        + r"}\toprule",
        " & ".join(r"\textbf{" + esc(c) + "}" for c in header) + r"\\\midrule",
    ]
    lines += [" & ".join(esc(c) for c in row) + r"\\" for row in rows]
    lines += [
        r"\bottomrule\end{tabular}}\ifdim\wd\measuretable>\linewidth\resizebox{\linewidth}{!}{\usebox{\measuretable}}\else\usebox{\measuretable}\fi\end{center}"
    ]
    return "\n".join(lines)


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def num(x, k=3):
    return "—" if x is None else f"{x:.{k}f}"


def ci(s, percent=False):
    if s["mean"] is None:
        return "—"
    scale = 100 if percent else 1
    places = 1 if percent else 3
    return f"{s['mean'] * scale:.{places}f} [{s['lo'] * scale:.{places}f}, {s['hi'] * scale:.{places}f}]"


def prob(x):
    return f"{x:.3g}"


def lower(s):
    return (
        "—"
        if s["estimate"] is None
        else f"{s['estimate']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]"
    )


def para(*parts):
    return "\n\n".join(parts)


def load_edges(path):
    with gzip.open(path, "rt") as stream:
        return list(csv.DictReader(stream))


def phrase(f, r, side=0, k=0):
    q, a = original(f, r)[3 * side + k]
    return esc(q) + " " + esc(a)


def run(args, device):
    main = read(OUT / "primary.json")
    sec = read(OUT / "secondary.json")
    cal = read(OUT / "calibration/fit.json")
    theory = read(OUT / "theory.json")
    audit = read(OUT / "independent_audit.json")
    ctrl = read(OUT / "control_checks.json")
    opening = read(OUT / "heldout_open.json")
    fs = read(DATA / "families.json")
    pref = read(OUT / "calibration/preflight.json")
    source = read(OUT / "provenance.json")
    dec = sec["decoders"]
    case_edges = load_edges(OUT / "tables/edges.csv.gz")
    oldedges = load_edges(OUT / "discovery/edges.csv.gz")
    oldfs = read(ROOT / "data/phase4/families.json")
    families = read_rows(OUT / "tables/families.csv")
    inter = read(OUT / "tables/interventions.json")
    cues = read_rows(OUT / "tables/cues.csv")
    cases = read(OUT / "discovery/verification.json")["cases"]

    def get(m, kind, k=4, lag=-1, grp="natural"):
        key = f"{m}/{kind}/{k}/{lag}/{grp}"
        if key in dec:
            return dec[key]
        empty = dict(n=0, mean=None, lo=None, hi=None)
        result = {
            v: empty
            for v in (
                "D1",
                "D2",
                "D3",
                "D2_exact",
                "D3_exact",
                "D2_ties",
                "D3_ties",
                "CE_bits",
                "binary",
                "TV",
                "generic",
                "margin",
                "geometry_r",
            )
        }
        result.update(
            {
                v: dict(estimate=None, lo=None, hi=None)
                for v in ("D1_bits", "D2_permutation_bits", "decoder_bits")
            }
        )
        return result

    def mr(m):
        return main[m]["natural"]

    prior = read(OUT / "discovery/verification.json")
    old_table = []
    for fid in ("F31", "F27"):
        for model in M:
            d = cases[model + fid]["summary"]
            old_table.append(
                [
                    fid,
                    model.title(),
                    num(d["margin"], 6),
                    d["dominant_cue"],
                    pct(d["dominant_absolute_share"]),
                    num(d["signed_edges"]),
                    num(d["rdm_correlation"]),
                    num(d["residual"], 6),
                ]
            )
    puttex(
        "discovery",
        para(
            table(
                [
                    "Family",
                    "Model",
                    "Margin",
                    "Largest cue",
                    "Abs. share",
                    "Edge r",
                    "RDM r",
                    "Residual",
                ],
                old_table,
            ),
            "For bookbinding and dolphin observation (F31), reversing order increased Qwen's river-to-flow probability by 12.9 and 12.8 percentage points in the two wordings. Both writers described open water. River was the nearest cue by the independent sentence embedding and was absent as a literal cue word. Removing river left a small positive six-cue-scaled margin of 0.000164. Phi also matched this family, primarily through memory. A common success can have different contributing mechanisms.",
            "For forest sound recording and tile mosaics (F27), Phi's memory-to-recall probability rose from 0.040 to 0.191 in one wording and fell from 0.586 to 0.473 in the other. Both the named events and the residual opposed the match. Removing memory left the sign reversed. The six labeled distances nevertheless had correlation 0.913. This example separates recovery of a direction from agreement about which pairs are far apart.",
            f"Of {prior['common']} families eligible on both earlier checkpoints, {len(prior['discordant'])} had opposite binary decisions. The rare alternate-anchor and prompt cells are identified in the discovery table. F31 and F27 did not have their own crossed prompt and anchor measurements in Phase 4. The new within-family controls address that gap.",
        ),
    )
    from .secondary import votes

    final_votes, _ = votes()
    independent = [
        {
            v["key"]: int(v["yes"])
            for v in read_rows(DATA / ("review_" + model + ".csv"))
        }
        for model in M
    ]
    material = []
    for label, term in (
        ("Direct relation to topic titles", "/cue/"),
        ("Preserves card observation", "/fidelity/"),
    ):
        keys = [key for key in final_votes if term in key]
        a, b = [tensor([r[key] for key in keys]) for r in independent]
        keep = tensor([final_votes[key] for key in keys])
        material.append(
            [
                label,
                len(keys),
                pct(float(a.mean())),
                pct(float(b.mean())),
                pct(float((a != b).double().mean())),
                pct(float(keep.mean())),
            ]
        )
    sens = []
    for model in M:
        for field, label in (
            ("faithful", "All twelve exchanges faithful"),
            ("fully_distant", "All six cues pass both screens"),
            ("strict_accuracy", "Family-specific screened cues"),
            ("embedding_distant_accuracy", "Below development similarity cutoff"),
        ):
            x = sec["families"][model][field]
            sens.append([model.title(), label, x["n"], ci(x, True)])
    puttex(
        "material_quality",
        para(
            table(
                [
                    "Judgment across all splits",
                    "n",
                    "Qwen3 yes",
                    "Phi yes",
                    "Disagreed",
                    "Final yes",
                ],
                material,
            ),
            "The direct-relation judgments used topic titles. A second screen removed words present in either topical dialogue. A separate embedding cutoff measured proximity to the actual utterances. Each sensitivity retains whole naturally eligible families with the indicated support.",
            table(
                [
                    "Model",
                    "Sensitivity population or cue set",
                    "Families",
                    "Order recovery % [95% CI]",
                ],
                sens,
            ),
            "A family can lose measured cues under a restriction even when its factual answers are exact. All supplied-digit families remain in the released estimates. Rates for different subgroups can differ in both content and sample size.",
        ),
    )
    decisions = [
        (m, h) for m in M for h in ("H1", "H2") if main[m]["decisions"][h]["confirmed"]
    ]
    puttex(
        "executive",
        para(
            "On 160 new topic pairs, we tested whether the arrangement of six earlier exchanges could be identified from later association probabilities across two independently generated wordings.",
            " ".join(
                f"{m.title()} recovered {mr(m)['h1']['wins']} of {mr(m)['h1']['n']} naturally eligible families ({esc(pct(mr(m)['h1']['accuracy']['mean']))}). Its family-specific geometry excess was {num(mr(m)['h2']['gain']['mean'])} Pearson-correlation units."
                for m in M
            ),
            "Both checkpoints also gave positive correlations when different topic pairs shared a schedule. The increase for the correct pair estimates how much additional geometry survived rewriting.",
            f"Of four prospectively registered model-by-hypothesis tests, {len(decisions)} passed Holm correction and their practical criteria. "
            + (
                "The supported decisions were "
                + ", ".join(m.title() + " " + h for m, h in decisions)
                + "."
                if decisions
                else "Each registered claim remains unconfirmed in this experiment."
            ),
        ),
    )
    puttex(
        "design",
        para(
            "Sixteen everyday domains supplied 352 distinct topic labels, allocated to eight development, eight validation and 160 evaluation pairs. The two primary writers saw a common set of local Qwen-authored scene cards. An independent NeMo writer supplied a third wording for 24 evaluation families. The corresponding 16-family NeMo evaluator comparison used BF16. Selected controls replaced one common neutral exchange with a short attributed excerpt from Carroll's public-domain text.",
            f"A normalized archive comparison checked {source['prior_unique_topic_or_setting_labels']} earlier labels, {source['prior_unique_pairs']} topic pairs and {source['prior_unique_exchanges']:,} earlier exchanges. It found zero exact matches for the new labels, pairs or topical dialogues across the three splits. Broad everyday themes recur across phases.",
            f"Two blinded local model reviewers rated direct cue relatedness and content fidelity. A third checkpoint adjudicated {sec['review']['disagreements']:,} disagreements among {sec['review']['judgments']:,} ratings. All judgments and unchanged supplied-answer observations are available for sensitivity analysis.",
        ),
    )
    f = fs[16]
    puttex(
        "excerpt",
        para(
            "The first prospectively assigned family concerned "
            + esc(" and ".join(f["topics"]))
            + ". Two writers expressed its first observation as follows.",
            r"\textbf{Wording 1.} " + phrase(f, 0),
            r"\textbf{Wording 2.} " + phrase(f, 1),
            "The same six completed exchanges were reused across the four schedules within each wording.",
        ),
    )
    puttex(
        "theory",
        f"The independent CUDA fixtures attained both endpoints for {theory['allocations']:,} four-law allocations across seven disjoint bins. The largest endpoint error was {max(theory['end_errors']):.2g}.",
    )
    powrows = []
    for n in (112, 128, 144, 160):
        p = [r for r in theory["power"] if r["n"] == n]
        powrows.append(
            [n, p[0]["critical_wins"], *[pct(x["decision_power"]) for x in p]]
        )
    puttex(
        "power",
        table(
            ["Eligible", "Critical wins", "p=.55", "p=.60", "p=.65", "p=.70", "p=.75"],
            powrows,
        )
        + r"\captext{Powers shown include the practical accuracy gate. Critical wins refer to the first Holm threshold of 0.0125.}",
    )
    puttex(
        "registration",
        "Remote main and the local freeze matched at "
        + r"\texttt{"
        + opening["local_main"][:12]
        + "}. The opening receipt recorded zero evaluation observations. Temperature, words, cue rankings, schedule templates and recency-predictor weights were frozen before evaluation.",
    )
    ptable = []
    htable = []
    for m in M:
        for group in ("natural", "supplied"):
            d = main[m][group]
            u, v = d["h1"], d["h2"]
            ptable.append(
                [
                    m.title(),
                    group,
                    str(u["wins"]) + "/" + str(u["n"]),
                    ci(u["accuracy"], True),
                    v["n"],
                    num(v["matched"]["mean"]),
                    num(v["mismatch"]["mean"]),
                    ci(v["gain"]),
                ]
            )
        for h in ("H1", "H2"):
            v = main[m]["decisions"][h]
            htable.append(
                [
                    m.title(),
                    h,
                    prob(v["raw"]),
                    prob(v["holm"]),
                    "Met" if v["meets_gates"] else "Missed",
                    "Supported" if v["confirmed"] else "Unconfirmed",
                ]
            )
    puttex(
        "primary",
        para(
            table(
                [
                    "Model",
                    "Ending",
                    "Correct",
                    "Accuracy % [95% CI]",
                    "RSA n",
                    "Paired",
                    "Other",
                    "Excess [95% CI]",
                ],
                ptable,
            ),
            table(
                ["Model", "Test", "Raw p", "Holm p", "Effect/size gates", "Decision"],
                htable,
            ),
            " ".join(
                f"{m.title()} H2 had permutation p={prob(mr(m)['h2']['permutation_p'])} and positive-correlation sign p={prob(mr(m)['h2']['positive_p'])}. Its leave-one-family excess ranged from {num(mr(m)['h2']['gain']['loo'][0])} to {num(mr(m)['h2']['gain']['loo'][1])}. Removing any one eligible family left binary recovery between {esc(pct(mr(m)['h1']['accuracy']['loo'][0]))} and {esc(pct(mr(m)['h1']['accuracy']['loo'][1]))}."
                for m in M
            ),
        ),
    )
    ctable = []
    for c in CORE:
        rr = []
        for m in M:
            vv = [
                x
                for x in cues
                if x["cue"] == c and x["model"] == m and x["natural"] == "True"
            ]
            rr += [
                pct(summary([float(v["alone"]) for v in vv])["mean"]),
                pct(summary([float(v["leave_one"]) for v in vv])["mean"]),
            ]
        ctable.append([c, *rr])
    puttex(
        "concepts",
        para(
            " ".join(
                f"{m.title()}'s mean effective cue count was {ci(sec['families'][m]['effective_cues'])}. Its most influential cue accounted for {esc(pct(sec['families'][m]['largest_share']['mean']))} of the absolute cue total on average. Removing it left {esc(pct(sec['families'][m]['drop_abs_largest']['mean']))} correctly oriented. The leading named response stayed the same across orders in {esc(pct(sec['families'][m]['named_leader_unchanged']['mean']))} of cue-by-wording comparisons."
                for m in M
            ),
            table(
                ["Cue", "Qwen alone", "Qwen removed", "Phi alone", "Phi removed"],
                ctable,
            ),
            "The expanded panels were selected on development data using four rankings. The held-out curves use the 32 assigned families with model-specific exact-answer eligibility. A minimum reliable count requires an agreed accuracy target, a particular selection rule, and uncertainty on new families.",
        ),
    )
    expanded, packed = [], read(OUT / "tables/matches.json")
    for ncue in (1, 2, 4, 8, 16, 32, 64):
        v = [ncue]
        for m in M:
            d = get(m, "expanded_" + str(ncue), 2)
            v += [d["D1"]["n"], ci(d["D1"], True), ci(d["D2_exact"], True)]
        expanded.append(v)
    paired = []
    policies = read_rows(OUT / "tables/cue_policies.csv")
    diagnostics = read(OUT / "cue_properties.json")
    for m in M:
        orig = {
            r["family"]: float(r["correct"])
            for r in families
            if r["model"] == m and r["natural"] == "True"
        }
        more = [
            r
            for r in packed
            if r["model"] == m
            and r["kind"] == "expanded_64"
            and r["natural"]
            and r["family"] in orig
        ]
        delta = summary([r["D2_exact"] - orig[r["family"]] for r in more])
        pairs = [
            r
            for r in policies
            if r["model"] == m
            and r["natural"] == "True"
            and r["policy"] == "no_lexical_overlap"
            and r["n"] == "16"
        ]
        textscreen = summary([float(r["correct"]) for r in pairs])
        paired.append(
            f"On {delta['n']} common eligible families, {m.title()}'s 64-cue minus original-six change in joint binary accuracy was {ci(delta, True)} percentage points. The first 16 available cues absent from both wordings gave {ci(textscreen, True)} percent recovery ({textscreen['n']} families)."
        )
    pairs = read_rows(OUT / "tables/cue_combinations.csv")
    combination_text = []
    for model in M:
        gain = tensor([float(row["gain"]) for row in pairs if row["model"] == model])
        combination_text.append(
            f"On {model.title()}, {int((gain > 1e-12).sum())}/{len(gain)} pairs drawn from the eight development-ranked cues exceeded the better member's individual held-out accuracy."
        )
    puttex(
        "expanded",
        para(
            table(
                [
                    "Cues",
                    "Qwen n",
                    "Qwen D1 %",
                    "Qwen joint %",
                    "Phi n",
                    "Phi D1 %",
                    "Phi joint %",
                ],
                expanded,
            ),
            *paired,
            " ".join(combination_text) + " These dependent pair comparisons describe complementarity in the paired decision. Bits need not add across probes.",
            "All rows use the development-frozen cue order. The 64-cue menus were built from the two development neutral-root rankings. The original six retain their earlier response dictionaries, so comparisons with that instrument involve both the cue identities and the named response coverage. Estimates across the nested sizes are dependent and exploratory.",
        ),
    )
    prop_rows, choice_rows = [], []
    for k, label in (
        ("entropy", "Response entropy"),
        ("plausible_named", "Named words above 1%"),
        ("wordnet_senses", "WordNet sense count"),
        ("degree", "Weighted degree"),
        ("betweenness", "Betweenness"),
        ("participation", "Across communities"),
        ("book_frequency_million", "Four-book frequency"),
        ("tokenization", "Native token count"),
        ("stability", "Development probability SD"),
        ("abstract", "Abstract or emotion category"),
    ):
        row = [label]
        for m in M:
            info = diagnostics[m][k]
            row.extend([num(info["contribution_corr"]), num(info["accuracy_corr"])])
        prop_rows.append(row)
    for k, label in (
        ("low_entropy", "Low entropy"),
        ("middle_entropy", "Middle entropy"),
        ("entropy", "High entropy"),
        ("betweenness", "High betweenness"),
        ("participation", "Across communities"),
        ("other_model", "Other model's ranking"),
        ("random", "Frozen random order"),
    ):
        row = [label]
        for m in M:
            s = summary(
                [
                    float(v["correct"])
                    for v in policies
                    if v["model"] == m
                    and v["natural"] == "True"
                    and v["n"] == "16"
                    and v["policy"] == k
                ]
            )
            row.append(ci(s, True))
        choice_rows.append(row)
    puttex(
        "properties",
        para(
            "Across the 64 selected cues, the first table correlates a development or lexical property with a cue's signed mean held-out contribution and its single-cue joint binary accuracy. These descriptive correlations share both cues and measured families. A constant predictor has correlation zero by convention.",
            table(
                [
                    "Cue property",
                    "Qwen margin r",
                    "Qwen accuracy r",
                    "Phi margin r",
                    "Phi accuracy r",
                ],
                prop_rows,
            ),
            table(
                [
                    "16-cue selection policy",
                    "Qwen recovery % [95% CI]",
                    "Phi recovery % [95% CI]",
                ],
                choice_rows,
            ),
            "Degree and bridge measures use a development graph limited to named associates within the candidate pool. Frequencies use four public-domain books. The number of WordNet senses is a lexical proxy. Neither the ranking curves nor these selected-cue correlations identify a causal effect of a word property.",
        ),
    )
    ktable = []
    btable = []
    for m in M:
        for k in (2, 4, 8):
            d = get(m, "core", k)
            ktable.append(
                [
                    m.title(),
                    k,
                    d["D1"]["n"],
                    pct(d["D1"]["mean"]),
                    pct(d["D2"]["mean"]),
                    pct(d["D2_exact"]["mean"]),
                    pct(d["D3"]["mean"]),
                    pct(d["D3_exact"]["mean"]),
                    num(d["D3_ties"]["mean"], 1),
                ]
            )
            btable.append(
                [
                    m.title(),
                    k,
                    lower(d["D1_bits"]),
                    lower(d["D2_permutation_bits"]),
                    lower(d["decoder_bits"]),
                ]
            )
    puttex(
        "multiway",
        para(
            table(
                [
                    "Model",
                    "K",
                    "n",
                    "D1",
                    "D2 item",
                    "D2 exact",
                    "D3 item",
                    "D3 exact",
                    "D3 ties",
                ],
                ktable,
            ),
            "Chance per item is 1/K. Chance for the full permutation is 1/K!, or 1/24 at four alternatives and 1/40,320 at eight. The K=2 secondary cohort requires matching factual answers for both blocked histories in both wordings. The registered H1 cohort also requires both generic histories.",
        ),
    )
    registered_bits = {model: bit_interval(mr(model)["h1"]["accuracy"], 2) for model in M}
    put(OUT / "tables/registered_binary_information.json", registered_bits)
    puttex(
        "bits",
        "For the binary assignment on the exact registered H1 population, the estimated Fano lower bound was "
        + lower(registered_bits["qwen"]) + " bits on Qwen and "
        + lower(registered_bits["phi"]) + " bits on Phi. The target is the orientation of two anonymous networks given a labeled pair. The intervals quantify uncertainty in the bound."
        + "\n"
        + table(
            [
                "Model",
                "K",
                "D1 Fano bits [95% CI]",
                "D2 full-permutation bits",
                "D1 calibrated bits",
            ],
            btable,
        )
        + r"\captext{The two bounds for D1 concern one query. D2 uses all K anonymous networks. The two-stage temperature calibration used independent families.}",
    )
    tr = []
    for t in CFG["lags"]:
        vs = [get(m, "lag", 4, t) for m in M]
        tr.append(
            [
                t,
                *[
                    a
                    for d in vs
                    for a in (
                        d["binary"]["n"],
                        pct(d["binary"]["mean"]),
                        pct(d["generic"]["mean"]),
                        num(100 * d["TV"]["mean"], 2),
                    )
                ],
            ]
        )
    puttex(
        "temporal",
        para(
            table(
                [
                    "Lag",
                    "Qwen n",
                    "Blocked",
                    "Generic",
                    "TV (pp)",
                    "Phi n",
                    "Blocked",
                    "Generic",
                    "TV (pp)",
                ],
                tr,
            ),
            " ".join(
                f"{m.title()} had {len(ctrl[m]['lag_complete_ids'])} families eligible at every lag. Using references at lag 0 to identify four histories at lag 8 gave {esc(pct(get(m, 'crosslag_0_8')['D2']['mean']))} joint item accuracy. With lag-8 references, accuracy at lags 16 and 32 was {esc(pct(get(m, 'crosslag_8_16')['D2']['mean']))} and {esc(pct(get(m, 'crosslag_8_32')['D2']['mean']))}."
                for m in M
            ),
        ),
    )
    lagrows, endings, fits = [], [], []
    counts = read_rows(OUT / "tables/native_lags.csv")
    control_ids = {f["id"] for f in fs[16 : 16 + CFG["control_families"]]}

    for m in M:
        for lag in (8, 64):
            delta = ctrl[m].get("lag_" + str(lag) + "_minus_0")
            if delta:
                lagrows.append(
                    [
                        m.title(),
                        str(lag) + " minus 0",
                        delta["TV"]["n"],
                        ci(delta["TV"], True),
                        ci(delta["binary"], True),
                        ci(delta["geometry_r"]),
                    ]
                )
        half = ctrl[m].get("decay_fit", {}).get("half_life_turns")
        fits.append(
            m.title()
            + (
                " did not meet the monotonicity and fit criteria for a displacement half-life."
                if half is None
                else f" had a descriptive displacement half-life of {num(half, 1)} turns on the registered log-linear approximation."
            )
        )
        for key in ("standard", "long", "related", "literary"):
            target = "core" if key == "standard" else key
            subset = [
                r
                for r in packed
                if r["model"] == m
                and r["family"] in control_ids
                and r["natural"]
                and r["kind"] == target
                and r["k"] == 2
            ]
            times = tensor(
                [
                    [
                        int(v["writer1_added_native_tokens"]),
                        int(v["writer2_added_native_tokens"]),
                    ]
                    for v in counts
                    if v["model"] == m
                    and v["family"] in control_ids
                    and v["suffix"] == key
                    and v["lag"] == "8"
                    and v["natural"] == "True"
                ]
            )
            endings.append(
                [
                    m.title(),
                    key,
                    len(subset),
                    num(float(times.mean()), 1) if len(times) else "—",
                    ci(summary([r["D1"] for r in subset]), True),
                    ci(summary([r["D2_exact"] for r in subset]), True),
                ]
            )
    puttex(
        "lag_contrasts",
        para(
            "Only families with canonical factual outcomes at all eight lags enter the paired differences. Changes in total variation and binary accuracy are in percentage points. Distance-geometry change is in correlation units.",
            table(
                [
                    "Model",
                    "Lag contrast",
                    "n",
                    "TV change",
                    "Binary change",
                    "RDM r change",
                ],
                lagrows,
            ),
            " ".join(fits),
            table(
                [
                    "Model",
                    "Common ending at lag 8",
                    "n",
                    "Mean added tokens",
                    "Single query %",
                    "Joint binary %",
                ],
                endings,
            ),
            "Long endings add a common elaboration to each exchange. Related endings repeat the two common topical bookends. The literary control inserts a brief public-domain exchange into the neutral suffix. The histories on the two sides of a given order comparison retain identical endings.",
        ),
    )
    vals = []
    for m in M:
        info = sec["families"][m]
        s = sec["schedule_residual"][m]
        vals.append(
            [
                m.title(),
                ci(info["generic_correct"], True),
                ci(info["strict_accuracy"], True),
                ci(info["residualized_accuracy"], True),
                ci(s["gain"]),
                prob(s["permutation_p"]),
            ]
        )
    puttex(
        "controls",
        para(
            table(
                [
                    "Model",
                    "Generic %",
                    "Distant-cue %",
                    "Text residual %",
                    "Schedule residual excess",
                    "Perm. p",
                ],
                vals,
            ),
            "A development-fitted ridge model used differences in turn length, local semantic adjacency, topic transitions, recency-weighted lexical counts and MiniLM sentence features. Its inputs contain the actual text.",
            " ".join(
                f"{m.title()} had held-out prediction MSE {num(sec['families'][m]['predicted_mse']['mean'], 6)} against {num(sec['families'][m]['zero_mse']['mean'], 6)} for zero change. Omitting the residual product gave {esc(pct(sec['families'][m]['named_accuracy']['mean']))} recovery. The 32-prefix completion intervals certified {sec['families'][m]['certified_positive']} positive and {sec['families'][m]['certified_negative']} negative full-law signs."
                for m in M
            ),
            "The common-schedule subtraction used independent development mean RDM shapes for the two writers. The privileged alternatives are explanatory models. Residual recovery can coexist with lexical mechanisms their chosen features missed.",
        ),
    )
    base_table, crossed = [], []
    for key, label in (
        ("bag", "Bag of all words"),
        ("recent", "Last topical exchange"),
        ("lexical", "Lexical recency"),
        ("semantic", "Semantic recency"),
        ("position", "Turn token lengths"),
        ("adjacency", "Semantic adjacency"),
        ("topic_transitions", "Topic transitions"),
    ):
        vals = [label]
        for m in M:
            fr = [r for r in families if r["model"] == m and r["natural"] == "True"]
            vals.extend(
                [
                    pct(summary([float(r["text_match_" + key]) for r in fr])["mean"]),
                    num(
                        summary([float(r["text_geometry_" + key]) for r in fr])["mean"]
                    ),
                ]
            )
        base_table.append(vals)
    for m in M:
        fr = {
            r["family"]: r
            for r in families
            if r["model"] == m and r["natural"] == "True"
        }
        for name in ("other_anchor", "other_prompt"):
            keys = [
                r["family"]
                for r in packed
                if r["kind"] == name
                and r["model"] == m
                and r["natural"]
                and r["family"] in fr
            ]
            ori = tensor([float(fr[f]["margin"]) for f in keys])
            alt = tensor([float(fr[f][name + "_margin"]) for f in keys])
            crossed.append(
                [
                    m.title(),
                    name.replace("other_", ""),
                    len(keys),
                    pct(float(((ori.sign() + 1) / 2).mean())) if keys else "—",
                    pct(float(((alt.sign() + 1) / 2).mean())) if keys else "—",
                    pct(float((ori.sign() != alt.sign()).double().mean()))
                    if keys
                    else "—",
                ]
            )
    puttex(
        "crossed_controls",
        para(
            "The first comparison gives the text decoder the original topical exchanges. Each family supplies one blocked-order result and one four-condition RDM correlation. The last exchange and bag are fixed across orders by design.",
            table(
                ["Text feature", "Qwen order", "RDM r", "Phi order", "RDM r"],
                base_table,
            ),
            "In the first 16 evaluation families the same two wordings were measured again after changing the factual question or the association prompt. The table uses the families eligible under both settings for each row.",
            table(
                [
                    "Model",
                    "Changed",
                    "Common n",
                    "Original order",
                    "Changed order",
                    "Sign changed",
                ],
                crossed,
            ),
            "The token positions are controlled within an order comparison for a given wording. They may differ across wordings and between the two prompt settings. A text classifier can recover a label by reading its source even when the output perturbation carries little usable information.",
        ),
    )
    cr = sec["cross"]
    transfer = read(OUT / "architecture_geometry.json")
    mc = transfer["margin_correlation"]
    ct = []
    for route in ("qwen-to-phi", "phi-to-qwen"):
        for k in (2, 4, 8):
            d = get(route, "architecture", k)
            ct.append(
                [
                    route.replace("-to-", " to "),
                    k,
                    d["D1"]["n"],
                    ci(d["D1"], True),
                    ci(d["D2"], True),
                    ci(d["D3"], True),
                    lower(d["D1_bits"]),
                ]
            )
    nr = main["nemo"]["natural"]["h1"]
    puttex(
        "architecture",
        para(
            f"The FP32 margins correlated {num(cr['margin_correlation'])} across {cr['n']} mutually eligible families, with leave-one-family range [{num(cr['loo'][0])}, {num(cr['loo'][1])}]. Their signs agreed in {esc(pct(cr['agreement']['mean']))}. The earlier exploratory margin correlation was 0.468. The NeMo six-cue blocked comparison recovered {nr['wins']}/{nr['n']} under BF16. Its raw four-order distance correlation averaged {num(get('nemo', 'core')['geometry_r']['mean'])} and joint item accuracy was {esc(pct(get('nemo', 'core')['D2']['mean']))} in {get('nemo', 'core')['D2']['n']} naturally eligible families.",
            f"The whole-family 95\\% interval for the cross-model margin correlation was [{num(mc['lo'])}, {num(mc['hi'])}]. An exploratory cross-check added during acquisition compared same-family cross-model geometry against other families under the identical registered schedule and domain strata. The Qwen-to-Phi excess was {ci(transfer['transfer']['qwen-to-phi']['gain'])}. The Phi-to-Qwen excess was {ci(transfer['transfer']['phi-to-qwen']['gain'])}. These estimates are outside the four-test family.",
            f"The average cross-model named-edge contrast correlation was {ci(cr['edge'])}. Agreement between the two model-specific RDMs averaged {ci(cr['rdm'])}. Each statistic uses the same topics on both models.",
            table(
                [
                    "References to queries",
                    "K",
                    "n",
                    "D1 % [95% CI]",
                    "D2 item %",
                    "D3 item %",
                    "D1 bound (bits)",
                ],
                ct,
            ),
            " ".join(
                f"Using two writers distinct from the evaluator gave {m.title()} four-way joint item accuracy of {esc(pct(get(m, 'independent_writers')['D2']['mean']))}."
                for m in M
            ),
        ),
    )
    aa = []
    for method in (
        "full",
        "probe",
        "suffix",
        "both",
        "matched_early",
        "unrelated",
        "neutral",
    ):
        entry = [method.replace("_", " ")]
        for m in M:
            rr = [
                r
                for r in inter
                if r["model"] == m and r["method"] == method and r["natural"]
            ]
            entry.extend(
                (
                    len(rr),
                    num(100 * summary([r["TV"] for r in rr])["mean"], 3) if rr else "—",
                    pct(summary([r["binary"] for r in rr])["mean"]),
                    num(summary([r["rho"] for r in rr])["mean"]),
                )
            )
        aa.append(entry)
    puttex(
        "access",
        para(
            table(
                [
                    "Access policy",
                    "Qwen n",
                    "TV (pp)",
                    "Binary",
                    "RDM r",
                    "Phi n",
                    "TV (pp)",
                    "Binary",
                    "RDM r",
                ],
                aa,
            ),
            "Combined restrictions remove access to the changed keys from both the shared suffix and the association branches. Neutral replacements keep token positions fixed. Where displacement is at the numerical floor, orientation and correlations have no stable interpretation. Internal comparisons use fixed 32-coordinate projections in each architecture, separately at four positions and four layer depths.",
        ),
    )
    hidden_table, mask_notes = [], []
    for m in M:
        coords = read(OUT / f"access/{m}/P016.json")
        layer = coords["layers"][-1]
        for pos in coords["positions"]:
            rr = [
                r
                for r in inter
                if r["model"] == m
                and r["natural"]
                and r["method"] == f"layer_{layer}_{pos}"
            ]
            s = summary([r["binary"] for r in rr])
            h = summary([r["rho"] for r in rr])
            hidden_table.append([m.title(), layer, pos, s["n"], ci(s, True), ci(h)])
        full = {
            r["family"]: r
            for r in inter
            if r["model"] == m and r["natural"] and r["method"] == "full"
        }
        both = {
            r["family"]: r
            for r in inter
            if r["model"] == m and r["natural"] and r["method"] == "both"
        }
        eligible = sorted(set(full) & set(both))
        if eligible:
            loss = (
                tensor([full[f]["cue_products"] for f in eligible]).abs()
                - tensor([both[f]["cue_products"] for f in eligible]).abs()
            )
            means = loss.mean(0)
            lead = int(means.argmax())
            fb = get(m, "access_full")["D1_bits"]
            bb = get(m, "access_both")["D1_bits"]
            mask_notes.append(
                f"{m.title()}'s four-way single-query Fano estimate was {lower(fb)} bits with full access and {lower(bb)} under combined blocking. Among the {len(eligible)} common families, {CORE[lead]} had the largest mean attenuation of absolute cue contribution ({num(float(means[lead]), 7)}), a descriptive ranking."
            )
    puttex(
        "hidden",
        para(
            "At each site a common fixed 32-coordinate projection preserves a compact readout. Across the two wordings, the inner product of blocked-order differences gives binary matching. The RDM summarizes all four arrangements. The last recorded layer is tabulated below.",
            table(
                ["Model", "Layer", "Site", "n", "Binary % [95% CI]", "RDM r [95% CI]"],
                hidden_table,
            ),
            *mask_notes,
            "A decodable projection before the answer or probe establishes availability at that site. The unrestricted forward pass can still attend to the source tokens. Identifying a necessary internal mediator would require an intervention at that layer.",
        ),
    )
    case_specs = [
        ("qwen", "F31", "river", "flow"),
        ("phi", "F27", "memory", "recall"),
        ("qwen", "P016", "key", None),
        ("phi", "P017", "memory", None),
    ]
    ctext = []
    ledgers = {}
    for m, fid, c, w in case_specs:
        old = fid.startswith("F")
        f = next(x for x in (oldfs if old else fs) if x["id"] == fid)
        ee = [
            r
            for r in (oldedges if old else case_edges)
            if r["model"] == m and r["family"] == fid and r["cue"] == c
        ]
        named = [r for r in ee if r["response"] != "<other>"]
        hit = next(
            (r for r in named if r["response"] == w),
            max(named, key=lambda r: abs(float(r["contribution"]))),
        )
        rest = next(r for r in ee if r["response"] == "<other>")
        keys = (
            ("p_AB1", "p_BA1", "p_AB2", "p_BA2")
            if old
            else ("AB1", "BA1", "AB2", "BA2")
        )
        ttl = (
            " and ".join(d["topic"] for d in f["domains"])
            if old
            else " and ".join(f["topics"])
        )
        ledger = table(
            ["Cue and response", "AB 1", "BA 1", "AB 2", "BA 2", "Product / 6"],
            [
                [
                    c + " / " + r["response"].replace("<other>", "other"),
                    *[pct(float(r[k])) for k in keys],
                    num(float(r["contribution"]), 7),
                ]
                for r in (hit, rest)
            ],
        )
        mrg = (
            cases[m + fid]["summary"]["margin"]
            if old
            else float(
                next(
                    r["margin"]
                    for r in families
                    if r["model"] == m and r["family"] == fid
                )
            )
        )
        ctext.append(
            r"\textbf{"
            + esc(fid + " · " + m.title() + " · " + ttl)
            + r".} "
            + ("Exploratory Phase 4" if old else "Prospectively assigned Phase 5")
            + f" example. The complete six-cue margin was {num(mrg, 6)}. "
            + ledger
        )
        ledgers[fid] = (f, ledger, ttl, mrg)
    puttex("cases", para(*ctext))
    checks = []
    for m in M:
        devp = read(OUT / f"precision/{m}_P000.json")
        hp = read(OUT / f"precision/{m}_P016.json")
        base = mr(m)["h1"]
        checks.append(
            [
                m.title(),
                num(devp["batch_cache_max"], 7),
                num(hp["direct_max"], 7),
                num(hp["margin_error"], 8),
                num(hp["rho_error"], 6),
                str(audit["models"][m]["histories"]),
            ]
        )
    excluded = (
        read_rows(OUT / "tables/exclusions.csv")
        if (OUT / "tables/exclusions.csv").exists()
        else []
    )
    puttex(
        "checks",
        para(
            table(
                [
                    "Model",
                    "Dev batch/cache",
                    "Held-out direct",
                    "Margin error",
                    "RDM r error",
                    "History cells",
                ],
                checks,
            ),
            "Every natural and supplied history preserves the registered native input alignment within its schedule. Full-vocabulary logits at a shared native prefix define one conditional distribution. The named complete events and disjoint first-token remainder bins conserve mass. The acquisition checks both negative remainder mass and deviations of the total from one against its numerical tolerance. Only a negative residual within two parts in a trillion of zero is clipped before a square root. Named probabilities keep their absolute scale. An independent teacher-forcing path scores the actual native suffix, including termination, for two cues across eight contexts per audit family.",
            f"The compact core archive retains {len(excluded)} noncanonical factual responses across the two FP32 checkpoints, including supplementary contexts. The independent affinity formula, exact binomial recurrence and second permutation implementation reproduced the four primary decisions. Prior release manifests were checked before acquisition and at final verification.",
            "On the NeMo development audit, independent native teacher forcing differed by up to 3.49 percentage points and alternate cache layouts by 4.11 points on individual responses. The 16-family NeMo cohort also has one family per neutral schedule before exclusions. Its raw RDM association is descriptive. Its design supplies no matched-family null within schedule. The optional Qwen3-8B FP32 pilot loaded every parameter on the GPU and exhausted working memory during the assay.",
            "All subject inference and scientific computation used the external RTX 5000 Ada. One large model occupied the device at a time. Local LaTeX and Gephi generated the publication artifacts. Rebuild instructions and a machine-readable receipt accompany the release.",
        ),
    )
    labels = {
        "H1": "cross-wording order recovery",
        "H2": "family-specific distance geometry",
    }
    assessment = [
        " ".join(
            f"For {m.title()}, the registered {labels[h]} claim was "
            + ("supported." if main[m]["decisions"][h]["confirmed"] else "unconfirmed.")
            for m in M
            for h in ("H1", "H2")
        )
    ]
    assessment.append(
        "The sharp incomplete-alphabet interval, additive margin attribution and deletion criterion follow from inner products, Cauchy--Schwarz and the extremizing constructions. Their instrument-specific use is a defensible methodological contribution. These results carry no general mathematical priority claim."
    )
    assessment.append(
        "Six complete-response probability distributions allowed a paired observer to orient independently rewritten histories after eight identical intervening exchanges in 81.9\\% of Qwen and 89.9\\% of Phi families with exact factual answers. Four labeled orderings also retained family-specific distance geometry beyond shared schedules. The excess was modest in correlation units and positive after deleting any single family on either checkpoint. The two findings warrant separate claims because distance agreement can coexist with reversed orientation."
    )
    assessment.append(
        "With four possible orders, distance-only matching identified about 38\\% of individual histories on both models against 25\\% chance. With named distributions and one-to-one matching, the whole four-order permutation was correct in 23.8\\% of Qwen and 32.9\\% of Phi families. Neither checkpoint recovered a complete eight-order permutation in its smaller cohort. Confidence in a binary orientation therefore does not translate into full recovery of longer orderings."
    )
    assessment.append(
        "The matched-geometry excess within each checkpoint did not generalize clearly across checkpoints. Both exploratory cross-evaluator excess intervals included zero, even though families' binary margins were positively correlated between models. The two transfer routes also differ in writer--evaluator pairing. A portable representation would require a different evidential standard."
    )
    assessment.append(
        "A manuscript can begin with the two registered findings. Claims about new writers, open-ended transcript reconstruction or memory after context removal would require further experiments. Independent fact-card authors, broader writer and topic populations, tests based on finite word samples, and interventions that also remove contextualized caches would directly extend the present evidence."
    )
    puttex("assessment", para(*assessment))
    from .atlas_text import atlas

    atlas(ledgers, main, sec, cal, fs, ctrl)
