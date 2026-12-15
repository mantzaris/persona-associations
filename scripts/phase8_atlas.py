"""Internal network atlas with native layouts and actual conversation and prediction records."""
from phase8_reports import *


def qatable(a,b):
    lines=[r"\begingroup\footnotesize\renewcommand{\arraystretch}{1.17}",
           r"\begin{tabularx}{\linewidth}{@{}p{1.4em}LL@{}}\toprule",
           r"& \textbf{Wording 1} & \textbf{Wording 2} \\\midrule"]
    for j,((q1,a1),(q2,a2)) in enumerate(zip(a,b,strict=True)):
        cell=lambda q,v:r"\textit{"+esc(q)+r"} \newline "+esc(v)
        lines.append(str(j+1)+" & "+cell(q1,a1)+" & "+cell(q2,a2)+r" \\[3pt]")
    lines.extend([r"\bottomrule\end{tabularx}\endgroup\par"])
    return "\n".join(lines)


def textpairs(qa):
    return "\n".join(entry(str(j+1)+".",q+"   "+a) for j,(q,a) in enumerate(qa))


def magnitude(v):
    if v==0:return "0"
    return f"{v:+.4f}" if abs(v)>=.0001 else f"{v:+.2e}"


def show_case(q,historical=False):
    a,b=q["source"],q["target"]
    rows=[]
    for z in (a,b):
        for w in range(2):
            rows.append([z["label"]+", W"+str(w+1),prob(z["probabilities"][2*w]),prob(z["probabilities"][2*w+1]),
                         magnitude(z["signed_probability"][w]),prob(z["absolute_probability"][w]),magnitude(z["root_change"][w])])
    selected={"assigned":"First full panel assigned before acquisition", "typical":"Median eligible signed cosine",
              "success":"Largest eligible signed cosine", "reversal":"Smallest eligible signed cosine"}[q["selection"]]
    note="This register selects the case retrospectively." if q["selection"]!="assigned" else "Family selection preceded evaluation. Its largest contribution was located afterward."
    native="met" if q["native_eligible"] else "did not meet"
    phase="Historical" if historical else "Fresh"
    return page("J   /   "+phase+" cases",N[q["subject"]]+"   "+q["family"]+"   "+q["selection"],
        para("Topics are "+" and ".join(q["topics"])+". "+selected+". "+note+" This family "+native+" the native-answer criterion."),
        qatable(*q["source_wordings"]),
        label("Each column contains the two topic cards in canonical order. AB and BA use the same first and last exchanges and swap the order of the two interior topic blocks."),
        grid(["Association and wording","AB P","BA P","Signed ΔP","|ΔP|","Δ√P"],rows,True),
        para(f"The model used {a['label']} from wording 1 to contribute {magnitude(q['one_link_prediction'])} to its forecast of {b['label']} in wording 2. The total forecast was {magnitude(q['target_prediction'])} and the measured target change was {magnitude(b['root_change'][1])}. The link contributed {magnitude(q['one_link_margin'])} to a signed family cosine of {magnitude(q['all_links_margin'])}. Opposing contributions can make an individual term larger than the net score."),
        label("Exact turns in both schedules, the eight subsequent neutral exchanges and the factual anchor are in the matching examples JSON."))


def atlas(d):
    pages=[]
    c=d["coupling"]["models"];p=d["primary"]["models"];info=d["evidence_fresh"]["models"]
    plots=read("networks/gephi_verification")
    def add(k,title,*body):pages.append(page(k,title,*body))
    add("Phase 8   /   Internal network atlas","From words to a network of associations",
        para("Reading the arrow river → water as one node allows a new question. Does its probability change with the probability of another directed association when the conversation is reordered? The ordinary network, its change, and the network of relationships between changes use different units. Each plate names its cohort and measurement."),
        plate("C_two_levels_fresh.pdf",".41\\textheight"),
        h("Reading the atlas"),
        grid(["Groups","Contents"],[["A–C","Measured word networks, signed association networks and one withheld target"],
            ["D–F","Static communities, influential coordinates and self-association controls"],
            ["G–H","Random projections, supervised transfer and their limits"],
            ["I–J","Anonymous family identification and audited conversational examples"]],True),
        label("Colored links in B encode signed statistical coefficients. A directed arrow within an association label gives the original cue and response. Discovery, retrospective case selection and advance assignment are identified on every relevant plate."))
    for phase,word in (("historical","Historical"),("fresh","Fresh")):
        central=by(d,"evidence_"+phase,"qwen")["central"];q=central["association_diagram"]
        add("A   /   First-order word network",word+" word probabilities",
            para("The same words, positions and two neutral-selected external arrows per cue appear in each panel. Color indicates the neutral word community. The full native export retains all 4,096 named probabilities, including self-associations."),
            plate("A_first_order_"+phase+".pdf"),
            grid(["Measured row","AB probability","BA probability"],[[r["label"],prob(r["probabilities"][0]),prob(r["probabilities"][1])] for r in (q["source"],q["target"])],True),
            label(f"Qwen {q['family']} belongs to the {word.lower()} full panel. The table gives exact named probabilities for two illustrative edges in wording 1. A small arrow can carry too little probability to be visible at the display scale."))
        add("A   /   Named first-order edges",word+" familiar associations",plate("A_named_arrows_"+phase+".pdf"),
            para("These six pairs were named in the research brief. Each arrow points from the separately prompted cue to the measured named response. Each number refers to a full native event, so the six rows have different cue denominators and need not sum to one."))
    for m in MOD:
        g=c[m];obj=by(d,"panel_details_historical",m)["organization"]
        add("B   /   Native Gephi signed network",N[m]+"   ·   256 associations",
            plate(m+"_coupling_gephi.pdf",".58\\textheight"),
            para("Blue links indicate positive coupling and rust links indicate negative coupling. Node area increases with weighted discovery strength. Node color identifies the eight-module signed discovery partition. A common layout fixes the position of an association that appears in both models. Module colors refer to the partition of the displayed checkpoint."),
            grid(["Native import","Value"],[["Display nodes and links",f"{plots[m+'_coupling']['nodes']} and {plots[m+'_coupling']['edges']:,}"],["Positive links / endpoint-disjoint share",str(g["positive_edges"])+" of 1,600 / "+pct(g["disjoint_display"])],
                ["Absolute display weight incident to the strongest 32 nodes",pct(obj["core_weight_share"])]],True),
            label("The 1,600 discovery-ranked links form a display subset. The predictive operator and the 24 individually tested candidate pairs use separate selection rules."))
    add("B   /   Readable paths","Following individual links",
        plate("B_fixed_coordinate_paths.pdf",".37\\textheight"),plate("B_readable_coupling.pdf",".34\\textheight"),
        label("The first view preserves the dense graph coordinates and keys each retained node by letter. The ledger gives signed coefficients. Every link connects disjoint word sets. Repetition of a word inside one association, such as wave → wave, is a distinct property."))
    add("B   /   Endpoint incidence","Links with and without a shared word",
        plate("B_endpoint_classes.pdf"),
        para("The left view permits a shared cue, a shared response or one association's response appearing as the other's cue. The right view excludes all of these relations. The signed nodes and positions remain fixed. Both tests of the four-word omnibus template impose the additional restriction that each of the two associations must itself connect different words."),
        label("The signed-value, shared-word, held-value and stability attributes are carried in the interchange edge tables. Gephi's native weight is the absolute coefficient."))
    for phase,word in (("historical","Historical"),("fresh","Fresh")):
        o=by(d,"evidence_"+phase,"qwen")["central"];q=o["association_diagram"]
        add("C   /   Two network levels",word+" withheld association",
            plate("C_two_levels_"+phase+".pdf",".48\\textheight"),
            grid(["Measurement","Value"],[["Observed source and withheld target",o["source"]+"  /  "+o["target"]],
                ["Discovery / held-out pair correlation",number(o["train_correlation"])+" / "+number(o["held_correlation"])],
                ["Held-out full forecast versus target correlation",number(o["held_prediction_correlation"])],
                ["Assigned-case fitted link / full forecast",magnitude(q["one_link_prediction"])+" / "+magnitude(q["target_prediction"])],
                ["Assigned-case actual target in independent wording",magnitude(q["target"]["root_change"][1])]],True),
            para("At the first network level, a word is a node and an arrow has a probability. At the second, that entire arrow becomes a node. The sparse observer multiplies a source change by its coefficient and sums all incoming terms at the target. Across-family scatter and single-case agreement answer different questions."))
    add("D   /   Ordinary and contextual organization","Static semantic groups cross contextual modules",
        plate("D_module_crossings.pdf",".37\\textheight"),plate("D_population_geometry.pdf",".34\\textheight"),
        label("A matrix row describes a contextual module. Its spread across columns measures mixing of neutral roles. The second plate shows fitted populations on equal nominal dimensional and rank budgets. The twenty-four gray points are separate randomized partitions."))
    add("E   /   The weighted core","Where high-strength association nodes sit",
        plate("E_network_core.pdf",".45\\textheight"),
        grid(["Display stratum","Qwen links","Phi links"],[[lab,*[by(d,"panel_details_historical",m)["organization"]["display_strata"][j]["edges"] for m in MOD]]
            for j,lab in enumerate(("Both endpoints in core","One endpoint in core","Neither endpoint in core"))],True),
        para("The core is the 32 highest-strength association nodes of each discovery panel. The edge table retains adjacency even when the line is faint in this drawing. The position of an association is identical to its position on the dense signed plate."))
    for phase in ("historical","fresh"):
        add("E   /   Localization",phase.capitalize()+" perturbation energy and fixed probes",
            plate("E_localization_"+phase+".pdf",".42\\textheight"),
            grid(["First training-ranked associations","Qwen","Phi"],[[i+1,*[by(d,"evidence_"+phase,m)["nodes"]["top32_reproducible"][i] for m in MOD]] for i in range(6)],True),
            label("Ranks reflect training cross-wording repeatable energy. The left curve ranks separately within each held-out family after measurement. The right curve tests probe identities fixed before measurement."))
        ds=d["panel_details_"+phase]["models"];rows=[]
        for m in MOD:
            for i,g in enumerate(sorted(ds[m]["support"]["domain_counts"],key=lambda v:(-v["n"],v["domains"]))[:6]):
                rows.append([N[m]+" "+str(i+1)," / ".join(g["domains"]),g["n"]])
        support=[h("Average top-32 Jaccard between different families"),para("Within the same ordered topic-domain pair the means were "+", ".join(N[m]+" "+number(ds[m]["support"]["within_domain"]["mean"]) for m in MOD)+". Across different domain pairs the means were "+", ".join(N[m]+" "+number(ds[m]["support"]["outside_domain"]["mean"]) for m in MOD)+". Family and ordered topic category describe different levels of specificity.")]
        add("E   /   Topic support and deletion",phase.capitalize()+" support across topic groups",
            plate("E_support_deletion_"+phase+".pdf",".39\\textheight"),grid(["Domain code","WordNet topic-domain pair","Families"],rows,True),*support)
    add("F   /   Retraining","Where repetition helps an observer",
        plate("F_self_retraining.pdf",".45\\textheight"),
        para("Each of the four source-to-target restrictions gets its own fit. A diagonal coordinate records the probability that a cue elicits itself. Off-diagonal coordinates describe external words. A post-fit mask changes the input and output of a previously fitted unrestricted predictor. It therefore answers a different intervention question."),
        label("The intervals resample independent Phase 7 families. An external deletion matched on neutral probability provides a dimensionality control. The report includes the semantic and randomized population refits."))
    add("F   /   Experimental prompt intervention","Changing the cue instruction",
        plate("F_prompt_trajectories.pdf",".46\\textheight"),
        grid(["Paired intervention","Qwen","Phi"],[[name,*[fmt(by(d,"secondary_fresh",m)["paired_prompt_controls"]["different"][field]) for m in MOD]]
             for name,field,fmt in (("Eligible families","eligible",str),("Change in mean repetition probability","self_change",ci),("Change in graph cosine","difference",ci))],True),
        para("The highest neutral self-probability cues were selected independently of these families. Each blue external word is the most probable external neutral response for its cue. Other external words and unmeasured native responses remain possible."))
    for phase in ("historical","fresh"):
        add("G   /   Projection geometry",phase.capitalize()+" random projection tests",
            plate("G_gaussian_"+phase+".pdf",".35\\textheight"),plate("G_sign_reconstruction_"+phase+".pdf",".35\\textheight"),
            label("The family cosine determines the exact Gaussian sign probability under the projected inner product. Agreement with the unprojected sign can be high while almost all squared norm lies outside a small orthogonal subspace. A family is the unit resampled for uncertainty."))
    for phase in ("historical","fresh"):
        maps=d["diagnostics_"+phase]["cross_architecture"]
        add("H   /   Architecture alignment",phase.capitalize()+" transfer from paired training",
            plate("H_alignment_"+phase+".pdf",".4\\textheight"),
            grid(["Transfer and selected example","Family","Direct cosine","Paired cosine"],
                [[N[m]+" → "+N[maps[m]["target"]]+", "+kind,r["family"],magnitude(r["raw"]),magnitude(r["paired"])]
                 for m in MOD for kind,r in zip(("lowest","median","highest"),maps[m]["cases"])],True),
            para("The learning curves evaluate different numbers of paired historical families. The table illustrates a separately fitted full-coordinate rank-eight ridge. Cases were selected by held-out cosine after scoring. A positive target cosine favors the true order."))
        add("H   /   Cross-model predictive links",phase.capitalize()+" transfer coefficients",
            plate("H_transfer_network_"+phase+".pdf",".46\\textheight"),
            grid(["Unwhitened singular value","Qwen → Phi","Phi → Qwen"],[[j+1,*[number(maps[m]["singular_values"][j],4) for m in MOD]] for j in range(8)],True),
            label("The display selects the eight largest factor-row or factor-column energies. These are trained weight examples. The spectral values describe the full rank-eight map, including coefficients outside the displayed submatrix."))
        pages.append(alignment_budget(phase))
    pages.extend(identity_pages(d))
    add("J   /   Successful and reversed forecasts","Case selection on held-out families",
        plate("J_measured_cases_historical.pdf",".34\\textheight"),plate("J_measured_cases_fresh.pdf",".34\\textheight"),
        label("Each family compares one source view with one independently worded target. The following case records include the original conversations and individual additive terms. These examples carry no independent significance claim."))
    pages.append(show_case(next(r for r in d["examples_historical"]["cases"] if r["subject"]=="qwen" and r["selection"]=="assigned"),True))
    for v in d["examples_fresh"]["cases"]:pages.append(show_case(v))
    pages.extend(familiar_pages(d))
    add("Atlas provenance","Interchange and scientific support",
        para("Each compressed GEXF has a matching compressed node list and edge list. All directed first-order matrices include the 64 named self-associations. Native Gephi Toolkit 0.10.1 imports verify directions, counts, names, signed attributes, magnitudes, community colors and coordinates. The shared association layout is the union of the two discovery panels."),
        grid(["Archive product","Coverage"],[["Native imports",str(len(plots))+" independently loaded graphs"],["First-order graph","64 concepts, 4,096 directed named probabilities"],["Dense association display","256 association nodes and 1,600 links per checkpoint"],["Reduced association display","10 association nodes and 9 links per checkpoint"],["Analytical predictive graph","Qwen 1,024 fitted links, Phi 128"],["Confirmatory decisions","Two checkpoints × two preregistered hypotheses"]],True),
        label("Sources and standalone PDF and SVG exports accompany this atlas. The experimental report contains the independent reconstruction, calibration, negative findings, and answers to the twenty research questions."))
    return pages


def identity_pages(d):
    evidence=by(d,"evidence_fresh","qwen")["identity"]
    cases=evidence["candidates"];truth=evidence["true_column"];source=evidence["source"]
    r={f["id"]:f for f in json.loads((ROOT/"data/phase8/families.json").read_text())}
    f=r[source];book=[3,6] if f["bookend"]%2==0 else [6,3]
    rows=[[c["code"],number(evidence["scores"][j],5),c["family"],"Corresponds" if j==truth else "Distractor"] for j,c in enumerate(cases)]
    eps=json.loads((OUT/"precision/qwen/tolerance.json").read_text())["tolerance"]
    winners=[cases[j]["code"] for j,v in enumerate(evidence["scores"]) if max(evidence["scores"])-v<=eps]
    outcome=("The correct candidate shares top credit with a tie." if len(winners)>1 else "The observer identified this family.") if cases[truth]["code"] in winners else "The highest-scoring set excludes the corresponding family."
    pages=[page("I   /   Prospective outcomes","How the frozen observers performed",
        plate("I_registered_effects.pdf",".41\\textheight"),confirm(d),
        para("H1 assigns fractional credit to maxima tied within the numerical tolerance. H2 requires a positive practical mean difference against both comparators and uses the weaker of their two sign tests. The common four-test Holm correction applies to the complete decision family.")),
        page("I   /   One anonymous quartet","Can this source be matched to its conversation?",
        plate("I_anonymous_quartet.pdf",".46\\textheight"),grid(["Anonymous target","|cos|","Decoded ID","Identity"],rows,True),
        para("The source is "+source+". Its frozen prediction is compared with each anonymous target after projecting away the training-fitted common order directions. Using the registered Qwen tolerance of "+prob(eps)+", the top-scoring set is "+", ".join(winners)+". "+outcome),
        label("The pictured source and targets are measured signed perturbations. The scoring uses the projected graph forecast. Each target can arrive with either hidden orientation.")),
        page("I   /   Source conversation","The six exchanges that supplied the query",
        para("Qwen "+source+" · "+ " and ".join(f["topics"])+". Wording 1 supplied the source. Every candidate shares the source author, factual anchor, bookends, neutral suffix and ordered topic categories."),
        textpairs(evidence["source_text"]),
        h("Two orders of the same six exchanges"),
        para(f"Numbering the canonical exchanges 1–6 above, AB uses {book[0]}, 1, 2, 4, 5, {book[1]}. BA uses {book[0]}, 4, 5, 1, 2, {book[1]}. The same eight neutral exchanges and factual anchor follow both orders. The named cue and destination sets in the source square are disjoint from those in the target square."),
        label("The real correspondence and all scores are revealed on the preceding page. The choice of quartet and source index was independent of scores."))]
    terms=d["conditions_fresh"]["query_contributions"]["qwen"]
    pages.append(page("I   /   Explaining the decision","Which target associations separated the two candidates?",
        para("The corresponding target was "+terms["true_code"]+". The highest-scoring incorrect target was "+terms["best_wrong"]+". Each normalized predicted coordinate times the aligned target coordinate contributes exactly one term to absolute cosine. The eight largest absolute correct-minus-incorrect differences appear below. Selecting these terms explains this case retrospectively."),
        grid(["Withheld target association","Corresponding term","Incorrect term","Difference"],[[r["target"],magnitude(r["true"]),magnitude(r["wrong"]),magnitude(r["difference"])] for r in terms["cells"]],True),
        grid(["Closure check","Contribution"],[["Other target coordinates combined",magnitude(terms["remainder"])],["Full corresponding similarity",number(terms["true_score"],6)],["Full best incorrect similarity",number(terms["wrong_score"],6)],["Difference, all coordinates",magnitude(terms["total_difference"])]],True),
        label("Every association in this table belongs to the permitted target vocabulary. The other checkpoint’s independent example and contribution audit are retained in conditions_fresh.json.")))
    for start in (0,2):
        contents=[]
        for c in cases[start:start+2]:
            contents += [h("Candidate "+c["code"]+"   ·   "+c["family"]),textpairs(c["wording"])]
        pages.append(page("I   /   Candidate conversations","Anonymous targets "+cases[start]["code"]+" and "+cases[start+1]["code"],
            para("Each candidate contributes a second, independently worded version of its six observations in the same two schedules as the source. The family ID is shown here after decoding."),*contents))
    return pages


def familiar_pages(d):
    rs=read("familiar_pairs_fresh")["cases"]
    out=[]
    for m in MOD:
        chosen=[r for r in rs if r["model"]==m and r["selection"]=="assigned"]
        out.append(page("J   /   Familiar directed associations",N[m]+"   ·   six named targets",
            para("A supplementary scalar ridge observer was trained on Phase 6 for each named target. The source square excludes both target words. These six word pairs were examples specified by the research brief. Each prediction here uses the first assigned full family "+chosen[0]["family"]+"."),
            grid(["Held-out target","Named source","Source Δ√P","Source term","Forecast","Measured"],
                [[r["target"]["words"],r["source"]["words"],magnitude(r["source"]["root_change"][0]),magnitude(r["single_source_contribution"]),magnitude(r["prediction"]),magnitude(r["observed"])] for r in chosen],True),
            h("Native probabilities for the independently worded targets"),
            grid(["Association","W1 AB","W1 BA","W2 AB","W2 BA","W2 |ΔP|"],
                [[r["target"]["words"],*[prob(v) for v in r["target"]["probabilities"]],prob(r["target"]["absolute_change"][1])] for r in chosen],True),
            para("Every row uses an independent source dictionary and the same conversation. A supplementary fit permits these named examples even when the registered sparse graph omits a specific cue or target. Their complete turn texts, signed and absolute changes, single-source margin terms and median and opposing examples are in familiar_pairs_fresh.json.")))
    return out

def alignment_budget(phase):
    rows=tab("alignment_"+phase)
    selected=[v for v in rows if v["scope"]=="corresponding" and v["method"]=="reduced_ridge"]
    sizes=sorted({int(v["train_families"]) for v in selected})
    def count(n,r,m):
        hit=next(v for v in selected if int(v["train_families"])==n and int(v["rank"])==r and v["source"]==m)
        return pct(hit["accuracy"])+" / "+number(hit["agreement"])
    size_table=[]
    for n in sizes:
        r=min(8,2*n-1)
        size_table.append([str(n)+" (rank "+str(r)+")",*[count(n,r,m) for m in MOD]])
    last=sizes[-1]
    return page("H   /   Pair and rank budget",phase.capitalize()+" learning curves in numbers",
        grid(["Paired training families","Qwen → Phi accuracy / cosine","Phi → Qwen accuracy / cosine"],size_table,True),
        h("Holding the number of teaching pairs fixed"),
        grid(["Map rank, "+str(last)+" pairs","Qwen → Phi accuracy / cosine","Phi → Qwen accuracy / cosine"],
             [[r,*[count(last,r,m) for m in MOD]] for r in (1,4,8,16)],True),
        para("At four teaching families, the two training wordings cap the identifiable source dimension at seven in this fit. The same evaluation families are reused across budgets. Small fluctuations at higher rank or larger training sets belong to the same held-out sample."))
