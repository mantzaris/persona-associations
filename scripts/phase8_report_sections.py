"""Scientific evidence pages for the Phase 8 internal report."""
from phase8_reports import *


def modelpair(format_model):
    return ", ".join(N[m]+" "+format_model(m) for m in MOD)


def network_pages(d):
    c=d["coupling"]["models"];ag=d["aggregate"]["models"];cal=d["calibration"];dev=d["development"]["models"]
    rows=[]
    for q,label_ in (("raw","Centered root differences"),("probability","Signed probability differences"),("generic","Remove generic direction"),("margins","Remove cue and destination means"),("off","Remove diagonal"),("neutral","Independent neutral scaling"),("pc1","Remove first PC"),("pc4","Remove first four PCs"),("output_text","Output and lexical adjustment"),("joint","Marginals, self, output and text")):
        rows.append([label_,*[number(c[m]["nuisance"][q]["disjoint_correlation"]) for m in MOD]])
    p1=page("Second-order network construction","A reproducible aggregate pattern",
        para("We fit associations between signed order contrasts across independently worded families. The complete profile includes every pair among the 4,096 measured directed cells. For interpretation we ranked 256 association nodes on Phase 6 repeatable energy and variance. Training nominated 12 positive and 12 negative external links per checkpoint, each with four distinct words. A separate 1,600-link display threshold makes the graph legible."),
        grid(["Description","Qwen","Phi"],[
            ["Eligible discovery families",*[c[m]["n6"] for m in MOD]],["Eligible historical test families",*[c[m]["n7"] for m in MOD]],
            ["Positive / negative spectral directions",*[f"{c[m]['positive_inertia']} / {c[m]['negative_inertia']}" for m in MOD]],
            ["Top 12 share of absolute spectrum",*[pct(c[m]["top12_abs_spectral_mass"]) for m in MOD]],
            ["Historical eight-module agreement (ARI)",*[number(c[m]["communities"]["8"]) for m in MOD]],
            ["Static word blocks vs contextual modules (ARI)",*[number(c[m]["static_context_ari"]) for m in MOD]],
            ["Display endpoints in top strength quintile",*[pct(c[m]["core_endpoints"]) for m in MOD]],
            ["Display links without shared endpoints",*[pct(c[m]["disjoint_display"]) for m in MOD]]]),
        para("Signed spectral positions use modes from both ends of the spectrum. Adjusted Rand indices compare partitions without relying on the numeric names of modules. Static cue/destination roles and contextual modules have little shared membership. A concentrated core of high-strength association nodes accounts for a disproportionate share of displayed endpoints. Its appearance also depends on training variance and the display threshold."),
        h("Data coverage"),para("The full pair census is retained as sufficient summaries. All values can be reconstructed from the measured families. The dense matrix has rank at most twice the number of centered family degrees of freedom. The 256-node and four-distinct-word restrictions define the illustrative panel and targeted replication tests, while the unfiltered full census is a separate estimand."))
    agg_rows=[]
    for which in ("mixed","within_schedule"):
        for ix in (0,1,2):
            ref=ag["qwen"]["all_pairs"][which][ix]
            agg_rows.append([which.replace("_"," ")+", "+{"all":"all pairs","four_word_sets_disjoint":"disjoint word sets","shared_endpoint":"shared endpoint"}[ref["pair_class"]],f"{ref['count']:,}",*[number(ag[m]["all_pairs"][which][ix]["historical_profile_correlation"]) for m in MOD]])
    p2=page("Reliability and multiplicity","Which claims survive a schedule control?",
        grid(["All-pair profile","Pairs","Qwen r","Phi r"],agg_rows,True),
        para("These coefficients correlate two profiles over association pairs. The descriptive correlations center and scale each cohort separately. The predictive observer uses fixed training coefficients and scales. They describe magnitude replication and do not by themselves supply millions of independent observations. The independent family is the sampling unit. For the omnibus test we derived a signed, four-distinct-word, off-diagonal template within Phase 6 schedules. Phase 7 then contributed one bilinear score per family. Within-schedule target-wording permutations preserve the two word sets and the archive's nuisance strata."),
        grid(["Phase 7 template score","Qwen mean [95% interval]","Phi mean [95% interval]"],[[k,*[ci(ag[m]["omnibus"][v]["mean"]) for m in MOD]] for k,v in (("Unadjusted","raw"),("Joint adjustment","joint"))],True),
        para("The four historical omnibus tests all survived Holm adjustment at p = "+prob(ag["phi"]["omnibus"]["joint"]["holm_four_exploratory"])+". In the individual tests, both independently worded observations of each target cell traveled together under a within-schedule family permutation. Holm correction covered 24 links, two checkpoints and two adjustment choices. No nominated individual link passed. The displayed links provide hypotheses and examples, while the result supported by multiplicity-controlled testing concerns the joint pattern."),
        h("Regularization"),para(f"On an independent Phase 6 validation panel, {c['qwen']['selected_estimator']} minimized cross-moment squared error on Qwen, and {c['phi']['selected_estimator']} on Phi. The comparison includes diagonal shrinkage, hard thresholds, signed low-rank approximations and thresholded factor residuals. Thirty-two whole-family half samples gave mean top-3% stability of {c['qwen']['display_stability']:.2f} and {c['phi']['display_stability']:.2f} for the displayed edges. The ridge-stabilized within-wording precision matrix measures conditional associations on a limited panel of 64 nodes."),
        label("Subgroup signs and magnitudes by author, major topic category and schedule are archived in coupling.json. Historical factor combinations are partly aliased."))
    p3=page("Global response effects","Control for redistribution of probability",
        grid(["Profile with disjoint endpoint sets across cohorts","Qwen r","Phi r"],rows),
        para("The joint descriptive adjustment removes cue and destination marginal effects and self-associations, then adjusts for changes in named mass, coarse entropy, average self mass, dominant response, concentration and complement coverage, plus length and lexical descriptors. These descriptive whole-network transforms are distinct from the strictly masked predictive transforms. Both primary prediction and its global competitor use source information from the permitted block only."),
        grid(["Fresh coarse concentration diagnostic","Qwen","Phi"],[
            ["Source/target Δβ correlation",*[number(by(d,"secondary_fresh",m)["temperature"]["delta_beta_correlation"]) for m in MOD]],
            ["Beta-only forecast cosine",*[ci(by(d,"secondary_fresh",m)["temperature"]["predicted"]["cosine"]) for m in MOD]],
            ["Beta-only order accuracy",*[ci(by(d,"secondary_fresh",m)["temperature"]["predicted"]["accuracy"],True) for m in MOD]]],True),
        para("The temperature experiment fits a grid of exponents to the independent neutral law plus a local complement, then learns beta-change transfer on Phase 6. A single exponent has a more restrictive functional form than the validation-selected marginal predictor. The latter can generalize because ordering changes the broad distribution of responses across cues and destinations. The comparison cannot resolve which individual unmeasured words gained probability."))
    comp=tab("competitors_fresh")
    def comp_row(k,lab):
        rr=[row(comp,m,"method",k) for m in MOD]
        return [lab,*[number(r["cosine"]) for r in rr],*[number(r["accuracy"],3) for r in rr]]
    p4=page("Prediction and costs","A sparse graph competes with explicit baselines",
        grid(["Frozen / exploratory observer","Qwen cos","Phi cos","Qwen acc","Phi acc"],[comp_row(k,lab) for k,lab in (
            ("signed_matching_graph","Sparse signed graph"),("global","Global marginal predictor"),("unrestricted_ridge","Unrestricted ridge"),
            ("reduced_rank","Reduced-rank ridge"),("conditional_neighbors_4","Four conditional source neighbors"),("source_PCA_16","Source PCA, 16 factors"),
            ("neutral_coblock","Neutral semantic groups"),("signed_edge_modules","Signed contextual groups"))],True),
        para("All values use independently worded, single-view, completely disjoint external associations on eligible fresh families. Each supervised baseline trains on eligible Phase 6 families. Group models use the same eight-dimensional operator cap. The main table here includes eligible families from incomplete matching quartets. The preregistered comparisons use their own block rules."),
        h("What the sparse constraint buys"),grid(["Representation cost","Qwen","Phi"],[
            ["Signed matchings / links",*[f"{dev[m]['selection']['graph']['layers']} / {dev[m]['forward']['null']['links']}" for m in MOD]],
            ["Active source cells / distinct cue prompts",*[f"{dev[m]['selection']['graph']['k']} / {by(d,'synthesis',m)['sparse_prompt_count']}" for m in MOD]],
            ["Sparse array payload, bytes",*[f"{by(d,'synthesis',m)['graph_bytes']:,}" for m in MOD]],
            ["Unrestricted ridge factor payload, bytes",*[f"{by(d,'synthesis',m)['ridge_bytes']:,}" for m in MOD]],
            ["Extra retrieval-direction bytes",*[f"{by(d,'synthesis',m)['retrieval_directions_bytes']:,}" for m in MOD]]]),
        para("Every selected vertex has the same per-layer signed route count and weight multiset. Each randomized model permutes sources within tight training strata. Node signed degrees and signed strengths are exact in standardized coordinates, with maximum audit error below 1e-11. Coverage, response baseline, precision and reliability remain axis dependent. The reported payload includes index and scale arrays. Filesystem compression changes the on-disk size. Reduced coordinate count translates into a modest reduction in distinct cues because influential cells span many cue rows."))
    p5=page("Conversation-specific information","Identify a family after hiding target order",
        para("The observer receives a labeled first wording on S and four independently oriented target contrasts on T. The correct target and three distractors share anchor, suffix, bookend order, source author and both topic categories. The score is absolute cosine after removing training-estimated common directions. Chance is 25%. Token lengths and coverage are similar by construction only to the extent supported by the measured balance table."),
        grid(["Fresh quartet endpoint","Qwen","Phi"],[[lab,*[ci(by(d,"primary",m)["natural"]["matched"][k],as_pct) for m in MOD]] for lab,k,as_pct in
            (("Top-one","top1",True),("Top-two","top2",True),("Mean reciprocal rank","mrr",False),("Correct-minus-wrong similarity","excess",False))]+[
            ["Plug-in Fano lower bound, bits",*[number(by(d,"primary",m)["natural"]["information_bits"],4) for m in MOD]]],True),
        h("Wrong-source comparison"),grid(["Fresh single-view order accuracy","Qwen correct / wrong","Phi correct / wrong"],[[lab,*[(lambda r:pct(r["order_correct"])+" / "+pct(r["order_mismatched"]))(row(tab("substitution_fresh"),m,"method",k)) for m in MOD]] for lab,k in (("Sparse graph","graph"),("Word ridge","ridge"),("Global predictor","global"))]),
        para("Wrong-source comparisons exhaust the twelve incorrect ordered pairings in each complete quartet. Preserved accuracy means that design-matched conversations share a recoverable order effect. A correct-minus-wrong difference measures family-associated information beyond that effect. A family can be distinguishable on one score while a fixed four-way classifier remains close to chance."),
        h("Nuisance and pool size"),grid(["Fresh sensitivity","Qwen","Phi"],[
            ["Top-one after projecting out lexical and coverage directions",*[ci(d["diagnostics_fresh"]["lexical"][m]["projected_top1"],True) for m in MOD]],
            ["Excess above nearest nuisance-matched incorrect target",*[ci(d["diagnostics_fresh"]["lexical"][m]["nearest_nuisance_wrong_excess"]) for m in MOD]]],True),
        label("The retrieval tables report K = 2, 4, 8, 16 and 32 where feasible. Larger pools relax exact nuisance matching and change both the chance baseline and candidate set. The Fano expression is a plug-in estimate."))
    return [p1,p2,p3,p4,p5]

def experiment_pages(d):
    results=d["primary"]["models"];rr=tab("self_retraining");pop=tab("population_geometry");fresh=tab("projection_fresh")
    syn=d["synthesis"]["models"];geo=d["geometry_fresh"]["models"];cross=tab("alignment_fresh");dev=d["development"]["models"]
    one=page("Self-association and intervention","Does cue repetition carry the effect?",
        para("We refit the complete ridge operator and regularization for each allowed source and target block. Post-fit masking has a different estimand because coefficients learned from the missing coordinates can still influence the retained weights. An additional control removes an equal number of external edges matched on neutral probability, development variance and independent numerical repeat error."),
        grid(["Historical, one partition","Qwen accuracy","Phi accuracy"],[[lab,*[pct(row(rr,m,"method",key)["accuracy"]) for m in MOD]] for lab,key in
            (("Self → self","diag_to_diag"),("Self → external","diag_to_off"),("External → self","off_to_diag"),("External → external","off_to_off"),
             ("All → all","all_to_all"),("Full fit with diagonal masked afterward","mask_after_all_fit"),("Matched external deletion","matched_external_deletion"))]),
        para("Self and external coordinates can each carry order information. The direction and size of the self-masking effect depend on the representation, restriction and training procedure. Restricted semantic and randomized population models, refit under all four conditions, are tabulated separately. High self probability alone does not establish that repetition causes external coupling."),
        h("An actual change of instruction"),
        grid(["Fresh paired prompt subset","Qwen","Phi"],[[lab,*[ci(by(d,"secondary_fresh",m)["paired_prompt_controls"]["different"][key]) for m in MOD]] for lab,key in
            (("Unrestricted mean self probability","unrestricted_self"),("Explicit different-word mean self probability","self_probability"),("Paired self probability change","self_change"),("Change in graph predictive cosine","difference"))],True),
        para("The alternate prompt directly instructed the model to provide a word different from the cue. Both histories and complete native response distributions were remeasured. This comparison is specific to that wording and eligible paired subset. Within-topic shuffles separately preserve bookends and exchange content while changing order within the two topics."))
    pp=lambda m,k:row(pop,m,"name",k)
    two=page("Random populations","Why neutral roles can discard the useful change",
        para("For a single disjoint partition, we aligned the information budget, operator rank and training penalty. Within each source or target block the measured associations project onto normalized group columns. Twenty-four independent random partitions, and 24 strength-stratified random partitions, supply a distribution of performance. Contextual edge communities use the Phase 6 response profiles."),
        grid(["Representation","Qwen cancel","Phi cancel","Qwen cosine","Phi cosine"],[[l,*[number(pp(m,k)["cancellation"]) for m in MOD],*[number(pp(m,k)["mean_cosine"]) for m in MOD]] for k,l in
            (("neutral_coblock","Neutral co-block"),("context_word_blocks","Contextual word blocks"),("context_edge_modules","Contextual associations"),("signed_edge_modules","Signed contextual associations"),("supervised_edge_modules","Supervised associations"))],True),
        grid(["Neutral co-block diagnostic","Qwen","Phi"],[[lab,*[fmt(pp(m,"neutral_coblock")[key]) for m in MOD]] for lab,key,fmt in (
            ("Effective rank","effective_rank",number),("Condition number","condition",number),("Captured perturbation energy","captured_energy",pct),
            ("Captured cross-wording energy","cross_wording_energy",pct),("Relative neutral root-law error","neutral_relative_error",number),
            ("Unsupported target groups","unsupported_target",str))],True),
        para(f"The genuine partition ranked at the {100*by(d,'representations','qwen')['semantic_percentile']:.0f}th percentile of single randomized predictive cosines on Qwen and the {100*by(d,'representations','phi')['semantic_percentile']:.0f}th on Phi. Thus the Phase 7 ranking was reproducible under its original estimator but did not persist uniformly when the historical representation and fit were put on this common budget. Sign cancellation, supported interactions, effective rank and different target weightings all change together. This experiment does not isolate cancellation as the sole cause."),
        label("Complete randomized distributions, signed fractions, neutral reconstruction error and coefficient payloads appear in tables/population_geometry.csv."))
    three=page("Random projections","Sign preservation needs little reconstruction",
        para("For each evaluated family we inserted its actual full-dimensional cosine into the exact Gaussian sign law. We averaged predictions over families and compared them with independent realizations of the random map. We retained family dependence across dimensions and seeds. A projection seed is not a new conversational observation."),
        grid(["64-coordinate fresh test","Qwen","Phi"],[[lab,*[formatter(next(r for r in fresh if r["model"]==m and r["method"]==method and r["dimension"]=="64")[field]) for m in MOD]] for lab,method,field,formatter in (
            ("Gaussian observed order accuracy","gaussian","accuracy",pct),("Gaussian theory accuracy","gaussian","gaussian_predicted_accuracy",pct),
            ("Gaussian observed sign preservation","gaussian","sign_agreement",pct),("Gaussian theory sign preservation","gaussian","gaussian_predicted_sign",pct),
            ("Orthogonal projection order accuracy","orthogonal","accuracy",pct),("Orthogonal residual squared energy","orthogonal","reconstruction_relative_squared",pct),
            ("Random sign order accuracy","rademacher","accuracy",pct),("Sparse random map order accuracy","sparse_random","accuracy",pct),
            ("Uniform individual edges, order accuracy","individual_edges","accuracy",pct))],True),
        plate("G_gaussian_fresh.pdf",".32\\textheight"),
        para("A sketch can preserve most binary decisions while leaving almost all original squared norm outside its reconstruction subspace. Random projections mix all edge coordinates and still require measuring those coordinates. A selected edge or cue has a different observational cost. The historical experiments provide larger-sample checks of the same geometric law."))
    four=page("Sparse influential associations","How much can fixed probes recover?",
        para("The most energetic associations for an individual conversation are observable only afterward. To test a practical probe budget, we ranked associations using neutral strength, training energy, cross-wording repeatability, covariance degree, resampling stability, supervised sparse selection, diversity and a seeded random control. Every selector was frozen before fresh topics were measured."),
        grid(["Fixed reproducibility selector","Qwen accuracy","Phi accuracy","Qwen / Phi cues"],[[k,*[pct(next(r for r in syn[m]["probe_fractions"] if r["k"]==k)["accuracy"]) for m in MOD],
            " / ".join(str(next(r for r in syn[m]["probe_fractions"] if r["k"]==k)["physical_cues"]) for m in MOD)] for k in (4,8,16,32,64,128,256)],True),
        grid(["Fresh localization","Qwen","Phi"],[[lab,*[ci(geo[m][key]) for m in MOD]] for lab,key in (("Top-32 within-family rewrite Jaccard","within_rewrite"),("Top-32 unrelated-family Jaccard","other_family"),("Edges to reach 90% energy","ninety_percent"))]+[
            ["Cross-architecture, same-family top-32 Jaccard",ci(geo["cross_architecture_family_support"]),"same paired families"]],True),
        para("The retained fraction above chance equals (probe accuracy − 0.5)/(full accuracy − 0.5). This fraction measures recovery of the binary order decision only. At 16 fixed cells it is "+", ".join(N[m]+" "+number(syn[m]["probe_fractions"][2]["excess_retained"])+" ["+number(syn[m]["probe_fractions"][2]["ratio_lo"])+", "+number(syn[m]["probe_fractions"][2]["ratio_hi"])+"]" for m in MOD)+". The paired family bootstrap excludes draws whose denominator is zero."),
        label("Sparse-versus-universal support, lag-dependent overlap, noise-floor association and most influential labels are provided in geometry_fresh.json, evidence_fresh.json and the selector tables."))
    out=[]
    for m in MOD:
        use=[r for r in cross if r["source"]==m and r["scope"]=="corresponding"];n=max(int(r["train_families"]) for r in use)
        def get(key):return next(r for r in use if r["method"]==key and int(r["train_families"])==n and r["rank"]=="8")
        out.append({k:get(k) for k in ("zero_shot","neutral_rescaling","paired_diagonal","paired_permutation64","procrustes","regularized_CCA","PLS","reduced_ridge","context_module_alignment","matched_schedule_mismatch","random_order_sign","generic_removed")})
    five=page("Cross-architecture alignment","Coordinate correspondence depends on training pairs",
        grid(["Fresh paired full-panel order accuracy","Qwen → Phi","Phi → Qwen"],[[lab,pct(out[0][k]["accuracy"]),pct(out[1][k]["accuracy"])] for k,lab in
            (("zero_shot","Raw corresponding cells"),("neutral_rescaling","Neutral-only rescaling"),("paired_diagonal","Paired diagonal rescaling"),
             ("paired_permutation64","Permutation on 64 active cells"),("procrustes","Orthogonal Procrustes"),("regularized_CCA","Regularized CCA"),
             ("PLS","Partial least squares"),("reduced_ridge","Rank-eight ridge"),("context_module_alignment","Association community alignment"),
             ("matched_schedule_mismatch","Wrong families within schedule"),("random_order_sign","Independent training sign reversal"),("generic_removed","Generic directions projected out"))],True),
        para("Transfer trains on independently paired Phase 6 families and tests different topic families in both directions. Direct alignment assumes corresponding named coordinates carry compatible signed information. A paired map can rotate and rescale the predictable components. The wrong-family, randomized-sign and common-direction rows use full-coordinate ridge fits. A separate post hoc check held the rank-eight model fixed and cycled every training target within schedule. Its fresh order accuracies were "+modelpair(lambda m:pct(by(d,"alignment_control_fresh",m)["wrong_family"]["accuracy"]))+"."),
        h("What the comparison establishes"),para("A successful paired order forecast establishes a conditional behavioral mapping. It does not identify a universal shared latent state. The full alignment table includes training sets of 4, 8, 16, 32, 64, 128 and all available paired families, several tested ranks, completely disjoint vocabularies and conversation identification. The cross-model figure and gallery include held families with failed transfers."),
        label("Regularized CCA and PLS operate in training-estimated subspaces of at most 32 axes per model. The small-sample analysis is exploratory, and its family-identification denominator can be much smaller than the order denominator."))
    sec=d["secondary_fresh"]["models"]
    six=page("One observation and finite budgets","How much does the observer need to see?",
        grid(["Fresh eligible full-panel families","Qwen","Phi"],[[f"{k} fixed view"+("s" if k!="1" else ""),*[ci(sec[m]["view_aggregation"][k]["accuracy"],True) for m in MOD]] for k in ("1","2","4","8","16")],True),
        para("A view is one split direction and one source wording. The first view uses one observed concept set and one withheld set only. Additional rows introduce the other wording and subsequently different fixed partition directions. These are separate measurements of the same family. The independent single-history observer compares one anonymous target network against two independently worded labeled references, using a fitted absolute-law map. Its fresh accuracy was "+", ".join(N[m]+" "+ci(sec[m]["single_history"],True) for m in MOD)+"."),
        grid(["Generated-response budget per cue and arm","Qwen graph accuracy","Phi graph accuracy"],[[k,*[ci(next(r for r in sec[m]["finite"] if r["budget"]==k),True) for m in MOD]] for k in (1,4,16,64,256)],True),
        para("Finite budgets sample each named-word row plus an explicit complement independently across cues and histories. Eight sample realizations are averaged per family. Exact native probabilities provide much finer measurements than a handful of prompted responses. The separate unrestricted decoding check used four fixed families and eight draws for each of four cues per wording and arm. Its observed-minus-exact named mass was "+", ".join(N[m]+" "+ci(read("generated_"+m)["named_difference"]) for m in MOD)+"."),
        label("The unrestricted sample need not produce a single named word. Exact membership requires the same native word event and termination as the probability assay."))
    seven=page("Prospective confirmation","Four decisions on a fixed, preregistered roster",
        para("Before collecting V008–V391 we published the 384-family roster, vocabulary, operators, source restrictions, numerical tolerances, power analysis, code and four decision rules. The opening receipt verified local and remote equality at "+d["opening"]["local"]+". Each family appears once in one quartet. The exact matching test permits all 24 joint target relabelings of a complete quartet. H2 uses paired within-family gains in quartets with at least two eligible members."),
        confirm(d),
        grid(["Sampling and sensitivity","Qwen","Phi"],[
            ["Assigned families",plan_n(d),plan_n(d)],["Naturally eligible",*[results[m]["natural"]["eligible"] for m in MOD]],["Complete H1 quartets",*[results[m]["natural"]["complete"] for m in MOD]],
            ["H2 eligible families / quartets",*[str(results[m]["natural"]["h2_families"])+" / "+str(results[m]["natural"]["h2_blocks"]) for m in MOD]],
            ["Supplied-answer H1 accuracy",*[pct(results[m]["supplied"]["matched"]["top1"]["mean"]) for m in MOD]],
            ["H2 blocks won / lost / tied vs randomized",*[" / ".join(str(results[m]["natural"]["h2"]["null"][k]) for k in ("positive","negative","ties")) for m in MOD]],
            ["H2 blocks won / lost / tied vs global",*[" / ".join(str(results[m]["natural"]["h2"]["global_model"][k]) for k in ("positive","negative","ties")) for m in MOD]]],True),
        para("Planned power at the conservative first Holm cutoff was 98.2% and 90.5% for Qwen H1 and H2, and 93.0% and 92.1% for Phi. These simulations assumed 35% four-way accuracy and 70% quartet wins against each control. Historical plug-in expectations were much lower. The simulations occurred before any prospective outcomes were recorded."),
        para("No optional stopping or outcome-dependent replacement was permitted. The independent contraction and permutation implementation verified the decision p-values, Holm adjustment and score matrices. A failure to pass a threshold does not estimate equivalence."))
    return [one,two,three,four,five,six,seven]

def plan_n(d):return d["design"]["n"]

def answers(d):
    r=d["primary"]["models"];ag=d["aggregate"]["models"];c=d["coupling"]["models"];s=d["synthesis"]["models"]
    pop=tab("population_geometry");selfs=tab("self_retraining");pr=tab("projection_historical");xf=tab("alignment_fresh")
    sec=d["secondary_fresh"]["models"];geo=d["geometry_fresh"]["models"]
    win=lambda h:[v for v in d["primary"]["decisions"] if v["hypothesis"]==h and v["supported"]]
    raw=tab("substitution_fresh")
    spec="H1 passed on "+", ".join(N[z["model"]] for z in win("H1"))+"." if win("H1") else "Neither checkpoint passed H1."
    incr="H2 passed on "+", ".join(N[z["model"]] for z in win("H2"))+"." if win("H2") else "Neither checkpoint passed the joint H2 criterion."
    def xm(m,method):
        a=[v for v in xf if v["source"]==m and v["scope"]=="corresponding" and v["rank"]=="8"]
        n=max(int(v["train_families"]) for v in a)
        return pct(next(v for v in a if int(v["train_families"])==n and v["method"]==method)["accuracy"])
    return [
        ("1. Reproducible coordinated changes?","Yes in aggregate in independent historical families. The signed off-diagonal template survived within-schedule wording permutation and the joint response controls on both checkpoints, with adjusted p = "+prob(ag["qwen"]["omnibus"]["joint"]["holm_four_exploratory"])+". On the separate 32-family fresh panel the adjusted template replicated on Phi. Qwen’s adjusted p was "+prob(by(d,"template_fresh","qwen")["joint"]["adjusted_four"])+"."),
        ("2. Different from ordinary semantic organization?","Yes for the tested definitions. Historical contextual modules agreed little with neutral semantic role pairs (adjusted Rand, "+modelpair(lambda m:number(c[m]["static_context_ari"]))+"). The two graphs also have different nodes and relation definitions."),
        ("3. Connections without shared concepts?","Aggregate evidence survives the four-distinct-word restriction. None of the 96 historical individual link-by-adjustment tests passed Holm within schedule. The corresponding fresh full-panel analysis replicated "+str(d["template_fresh"]["individual_replicated"])+" of 96."),
        ("4. Survival of response controls?","Aggregate template scores after marginal, self, output and lexical adjustment were "+modelpair(lambda m:ci(ag[m]["omnibus"]["joint"]["mean"]))+". The fresh four-word template had separate joint-adjustment Holm p-values of "+modelpair(lambda m:prob(by(d,"template_fresh",m)["joint"]["adjusted_four"]))+". The registered global marginal observer provides a direct comparison for order recovery."),
        ("5. Prediction of unseen associations?","The frozen sparse graph's fresh signed cosines were "+modelpair(lambda m:ci(r[m]["natural"]["cosine"]["graph"]))+". These values concern a target square sharing neither cues nor response words with its source."),
        ("6. Advantage from genuine topology?",incr+" The paired graph-minus-randomized cosine gains were "+modelpair(lambda m:ci(r[m]["natural"]["h2"]["null"]["effect"]))+". Against the global comparator they were "+modelpair(lambda m:ci(r[m]["natural"]["h2"]["global_model"]["effect"]))+"."),
        ("7. Equivalence to ridge and added value?","The unrestricted covariance predictor equals ridge under the pooled within-wording source metric. Sparse matchings impose additional structure. Their payloads were "+modelpair(lambda m:f"{s[m]['graph_bytes']:,} bytes")+", and identify the individual paths contributing to a forecast. The unrestricted ridge comparison is descriptive."),
        ("8. Identification of a particular family?",spec+" Four-way top-one accuracy was "+modelpair(lambda m:ci(r[m]["natural"]["matched"]["top1"],True))+" against 25% chance. This retrieves an independently written version of a family, not a person's identity."),
        ("9. Generic order contribution?","Under design-matched wrong-source substitution the fresh word-ridge observer retained "+modelpair(lambda m:pct(row(raw,m,"method","ridge")["order_mismatched"]))+" order accuracy. Correct sources yielded "+modelpair(lambda m:pct(row(raw,m,"method","ridge")["order_correct"]))+". The residual increment and the surviving baseline measure different components."),
        ("10. Why did random populations beat semantic ones?","Neutral fit and dynamic sign preservation optimize different quantities. The original ranking replayed exactly. Under equal-rank, single-partition fitting the semantic partition's random-null percentile was "+modelpair(lambda m:pct(by(d,"representations",m)["semantic_percentile"]))+". Conditioning, support and cancellation contribute, with clear checkpoint dependence."),
        ("11. Why did self removal help or hurt?","Diagonal and external contrasts carry partly redundant and sometimes opposing information. Masking a fitted operator and refitting it change different quantities. The actual different-word instruction altered mean repetition probability by "+modelpair(lambda m:ci(sec[m]["paired_prompt_controls"]["different"]["self_change"]))+". The mechanism also depends on the predictor and the available block."),
        ("12. Does geometry explain random-projection accuracy?","The 64-dimensional Gaussian prediction versus observed historical accuracy was "+modelpair(lambda m:(lambda a:pct(a["gaussian_predicted_accuracy"])+" vs "+pct(a["accuracy"]))(next(v for v in pr if v["model"]==m and v["method"]=="gaussian" and v["dimension"]=="64")))+". Standard angular geometry accounts for the close agreement without assuming recoverability of the entire matrix."),
        ("13. Universal or specific influential edges?","A recurrent core coexists with family and checkpoint variation. Top-32 within-family rewrite overlap was "+modelpair(lambda m:ci(geo[m]["within_rewrite"]))+". Cross-checkpoint same-family overlap was "+ci(geo["cross_architecture_family_support"])+". Fixed support and family-adaptive support should not be interchanged."),
        ("14. How much information do fixed probes preserve?","With 16 development-selected reproducible cells, fresh same-cue order accuracy was "+modelpair(lambda m:pct(s[m]["probe_fractions"][2]["accuracy"]))+". The corresponding fractions of full excess order accuracy were "+modelpair(lambda m:number(s[m]["probe_fractions"][2]["excess_retained"]))+". These are performance ratios on the fixed full-network subset."),
        ("15. Why can supervised transfer succeed?","Paired training can align sign, scale and a predictable low-dimensional subspace. Fresh direct versus rank-eight accuracy was "+modelpair(lambda m:xm(m,"zero_shot")+" vs "+xm(m,"reduced_ridge"))+". In a post hoc comparison using the same rank and regularization, cycling target families within each training schedule yielded "+modelpair(lambda m:pct(by(d,"alignment_control_fresh",m)["wrong_family"]["accuracy"]))+". This bounds the family-specific interpretation of transfer."),
        ("16. Independent prospective support?",names_yes(d)+(" met the prespecified error, effect and sample-size conditions." if names_yes(d)!="None of the four decisions" else " met all prespecified conditions.")+" All four decisions are retained with their raw and Holm-adjusted p-values."),
        ("17. Strongest mathematical contribution?","The cross-wording positive-minus-negative Gram identity, source-metric ridge equivalence, and exact Gaussian sign law jointly connect a repeatability estimator to an operational decision. These are problem-specific derivations from standard linear algebra and probability."),
        ("18. Strongest network-science contribution?","A falsifiable distinction between the network of ordinary word responses and the reproducible aggregate network of changes. The study tests four-distinct-word relations, matched null topologies, schedule-conditioned replication and direct alternatives to causal or family-specific interpretations."),
        ("19. Evidence for associative personas?","Ordering the same controlled materials changes measured behavioral association probabilities even after identical endings. A shared order-sensitive response profile is defensible. The evidence does not establish a stable personal identity, a biological mechanism or a unique internal persona."),
        ("20. Manuscript readiness?","The research supports a focused methods-and-measurement manuscript about reproducible aggregate changes, compression and the limits of individual-link and history claims. A stronger general claim would need broader vocabularies, checkpoints, languages and independent replications. No formal conference manuscript was prepared.")
    ]


def assessment_pages(d):
    cal=d["calibration"];syn=d["synthesis"]["models"];dec=d["primary"]["decisions"]
    out=[page("Alternative explanations and limitations","Interpret the behavioral effect at its measured scale",
        h("Ordinary output redistribution"),para("Different word orders can alter concentration, preferred responses and cue repetition. Neutral strength, source/destination marginals, higher-order principal components, lexical properties and native probability coverage explain part of the relation. Within-schedule aggregate replication remains after the tested controls. Its statistic can still reflect unmeasured shared causes."),
        h("Matched conversational histories"),para("Within a family, ordering preserves tokens, material, response timings and bookends. Across families, an anonymous matching success could also reflect style, category or coverage. Quartet design fixes factual anchor, suffix, bookend order, author and both topic categories. Length and mass still vary within a quartet. Projected and nearest-nuisance controls estimate the remaining sensitivity. Independent rewrites share a source observation and a finite vocabulary. Both subject checkpoints also participate as writers."),
        h("High-dimensional inference"),para("There are more than eight million possible pairs and only hundreds of independent families per archive. An aggregate signal can coexist with many unstable edges. The tested predictive graph is one specific sparse constraint, whose layers allocate equal signed strengths in standardized coordinates. Exact strength preservation in that metric does not preserve every effective coefficient in native probability units. A null comparison cannot confer causality on an edge."),
        h("Measurement and external validity"),para("Only a small English cue/response instrument is observed. Its missing mass can reallocate among unseen words in many ways. The study tests two checkpoints, two factual anchors, four eight-exchange suffix arrangements and a limited range of topic categories. The independent new family set tests within-design generalization. It does not establish clinical, human-cognitive or universal model behavior."),
        h("Publication recommendation"),para("Center a methods paper on the separation of static and dynamic organization, the aggregate-versus-individual inferential distinction, and independent prospective outcomes. Use the two-level prediction figure and explicit controls to show why binary order recovery, family retrieval and reconstruction are separate empirical achievements."))]
    qs=answers(d)
    for i in range(0,20,5):
        out.append(page("Final scientific assessment",f"Questions {i+1}–{i+5}",*[entry(k,v) for k,v in qs[i:i+5]]))
    out.append(page("Reproducibility and verification","Reconstruct every claim from compact observations",
        para("Use the pinned Python environment and the project-wide Ada device lock. The experiment records model revisions in the Phase 4 configuration, the common native word instrument in Phase 6, and the published partitions in Phase 7. Dependencies include PyTorch, Transformers, NumPy file serialization, Matplotlib, Gephi Toolkit 0.10.1, Java, Inkscape, Poppler and pdfLaTeX. The raw checkpoint files, geometry scratch and dense second-order matrices are excluded from Git."),
        grid(["Numerical verification","Measured value"],[
            ["Symmetric cross-moment algebra error",prob(cal["cross_indefinite_identity_error"])],
            ["Dense ridge identity error",prob(cal["ridge_identity_error"])],
            ["Assignment null rejection in 12,000 simulations at 0.05",pct(cal["assignment_type1_05"])],
            ["Asymmetric sign-null rejection at 0.05",pct(cal["asymmetric_sign_type1_05"])],
            ["Planted strongest-pair recovery at loading 0.6",pct(cal["ground_truth"]["0.6"]["top1_recovery"])],
            ["Planted strongest-pair recovery at loading 1.2",pct(cal["ground_truth"]["1.2"]["top1_recovery"])],
            ["Nonzero forecasts / eligible sources, Qwen and Phi",", ".join(str(by(d,"evidence_fresh",m)["boundary"]["nonzero_predictions"])+"/"+str(by(d,"evidence_fresh",m)["boundary"]["eligible_sources"]) for m in MOD)],
            ["Cycling anonymous targets, maximum score matrix error"," / ".join(prob(by(d,"evidence_fresh",m)["boundary"]["independent_target_column_permutation_error"]) for m in MOD)],
            ["Maximum core law conservation error, Qwen / Phi"," / ".join(prob(syn[m]["subject_conservation"]) for m in MOD)],
            ["Actual core association backbone calls, Qwen / Phi"," / ".join(f"{syn[m]['core_calls']:,}" for m in MOD)]],True),
        para("The independent scorer starts from the raw probability arrays, constructs explicit coefficients, sums every quartet label assignment and recomputes paired sign tests and Holm adjustments. The native Gephi readback checks the exported direction, number of nodes and edges, signs, weights, node identities and shared positions. Each PDF and vector figure is rendered and inspected. The clean-build and checksum receipts are kept beside the released results."),
        r"\begin{verbatim}"+"\n"+".venv/bin/python scripts/phase8_reconstruct.py\npython3 scripts/phase8_seal.py verify\n.venv/bin/python -B -m unittest discover -s tests\n"+r"\end{verbatim}",
        label("See results/ada_associations_v8/DICTIONARY.md for axes, units, source restrictions and the difference between substantive and display support.")))
    return out

def reference_pages():
    literature=json.loads((ROOT/"data/phase8/literature.json").read_text())["records"];pages=[]
    for i in range(0,len(literature),7):
        items=[]
        for r in literature[i:i+7]:
            names=", ".join(r["authors"][:3])+(" et al." if len(r["authors"])>3 else "")
            items.extend([para(names+" ("+str(r["year"])+"). "+r["title"]+". "+r["venue"]+".")+" "+link("Publisher record",r["url"])+r"\par",label(r["relevance"])])
        pages.append(page("Primary scientific literature",f"References {i+1}–{min(i+7,len(literature))}",*items))
    pages[-1]+=h("Additional verified proceedings and context study")+para("Schiekiera, Zimmer, Roux, Pokutta and Günther compared behavioral free-association and hidden-state geometry. Kornblith and colleagues studied representation similarity and alignment. Playfoot and Burysek tested sequential priming during human word association.")+" "+link("Schiekiera et al., 2026","https://proceedings.mlr.press/v306/schiekiera26a.html")+" · "+link("Kornblith et al., 2019","https://proceedings.mlr.press/v97/kornblith19a.html")+" · "+link("Playfoot and Burysek, 2025","https://doi.org/10.1177/17470218241239321")
    return pages

def extended_evidence(d):
    t=d["template_fresh"];hist=d["template_historical"];rows=[]
    for m in MOD:
        for mode,label_ in (("raw","Centered contrasts"),("joint","Joint response adjustment")):
            u=t["models"][m][mode]
            rows.append([N[m]+", "+label_,u["full_families"],u["blocks"],ci(u["exact_support_template_score"]),prob(u["p"]),prob(u["adjusted_four"])])
    first=page("Exploratory full-panel extension","Does the four-word template recur on new topics?",
        para("We specified this separate analysis while prospective outcome values remained blinded, after the four primary tests had been registered. It evaluates the 32 families assigned to complete 64 × 64 measurements. The template is fitted on Phase 6, centered within historical schedule. Both associations must have external responses and cannot share any word. Operator selection and primary decisions never use this extension."),
        grid(["Phase 8 template","Families","Blocks","Mean [95% interval]","Raw p","Holm p"],rows,True),
        para("Within each new full-panel quartet we center both wordings. At least two native-eligible members are required. Each retained quartet gets equal weight. We compare the observed bilinear score with 8,191 random within-quartet assignments of wording 2. The four aggregate model-by-adjustment tests use a separate Holm family. Whole-quartet resampling supplies the descriptive intervals."),
        grid(["Strict four-distinct-word profile r","Qwen","Phi"],[[cohort+", "+mode,*[number(obs["models"][m][mode]["pooled_profile_correlation"]) for m in MOD]] for cohort,obs in (("Phase 7",hist),("Phase 8",t)) for mode in ("raw","joint")],True),
        para(f"The independently assessed historical and fresh individually replicated counts were {hist['individual_replicated']} and {t['individual_replicated']} of 96 tests under this block-weighted statistic. Each individual test permutes both target wordings together and requires a discovery-consistent sign. The nominated links form a separate multiple-testing family. The small full-panel sample limits individual-link power."))
    sampled=d["sampled_forecast"]["models"];rr=[]
    for m in MOD:
        for u in sampled[m]["summary"]:
            rr.append([N[m]+" / "+u["budget"].replace("_"," "),u["n"],ci(u["orientation"],True),ci(u["cosine"]),u["ties"]])
    second=page("Ordinary unrestricted responses","Predicting with actual generated words",
        para("For each of the first four preassigned full families, the subject generated eight independent ordinary responses per cue, arm and wording. Sampling used the entire native token vocabulary. This analysis reconstructs either one, four or eight draws per cue. A generated string counts as a named event only if its spelling and native terminator match the instrument. Four observed source cues and four disjoint target cues enter both the exact and empirical versions."),
        grid(["Checkpoint and budget","Eligible","Orientation [95% interval]","Cosine [95% interval]","Ties"],rr,True),
        para("Unobserved source cells are set to zero and only sampled target cues are scored. The numerical tie rule awards half credit. Sparse draws can leave every predictive coordinate at zero. These narrowly sampled curves are descriptive. The larger finite-sampling experiment independently samples full source and target menus from the teacher-forced native law."),
        label("Each interval resamples families. The generated-response JSON records actual unrestricted text, token IDs, output-category assignment and the probability reference."))
    return [first,second]

def condition_page(d):
    result=d["conditions_fresh"];tr=result["transfer"];z=result["models"]
    anchor=[]
    for s,e in ((0,0),(0,1),(1,0),(1,1)):
        def fetch(m):return next(v for v in tr if v["source"]==m and v["training_anchor"]==s and v["evaluation_anchor"]==e and v["setting"]=="standard")
        anchor.append([f"{s+1} to {e+1}",*[ci(fetch(m)["paired_order"],True) for m in MOD]])
    prompt=[]
    for key in ("core to core","core to intervention","intervention to core","intervention to intervention"):
        def fetch(m):return next((v for v in tr if v["source"]==m and v["setting"]=="different / "+key),None)
        vals=[fetch(m) for m in MOD]
        if all(vals):prompt.append([key.capitalize(),*[ci(v["paired_order"],True) for v in vals]])
    return [
        page("Secondary transfer tests","Does transfer continue across changed conditions?",
            para("For this supplementary rank-eight transfer model we fitted one cross-checkpoint map on each Phase 6 factual anchor, then evaluated it separately on the fresh full-panel families of each anchor. Historical anchor also covaries with other historical design factors. Each row below tests new topics and a fixed training rule."),
            grid(["Training to test anchor","Qwen → Phi order accuracy","Phi → Qwen order accuracy"],anchor,True),
            h("Matched changes in the elicitation prompt"),
            grid(["Source to target condition","Qwen → Phi order accuracy","Phi → Qwen order accuracy"],prompt,True),
            para("The second table uses the same family set within a direction, retaining both subject checkpoints and both original and different-word prompts. It fits one map on Phase 6 with both anchors. Conditions change the measured response law directly. The associated archive also crosses the within-topic schedule intervention and computes direct-coordinate accuracy on every matched sample.")),
        page("Magnitude and support checks","What changes when direction is discarded?",
            para("A raw probability change keeps its sign. An absolute probability difference measures change in either direction. Their separately estimated cross-wording matrices answer different questions. Each effect below correlates a Phase 6 profile to a Phase 8 profile on strictly four-distinct-word pairs, after centering within each cohort's schedules and scaling with discovery variability."),
            grid(["Source measure","Qwen profile r","Phi profile r"],[[lab,*[number(next(r for r in z[m]["measures"] if r["measure"]==key and r["within_schedule"])["profile_correlation"]) for m in MOD]] for key,lab in (("signed_root","Signed change in square-root probability"),("signed_probability","Signed change in probability"),("absolute_probability","Absolute change in probability"))],True),
            grid(["Rank correlation across the fixed 4,096 cells","Qwen","Phi"],[[lab,*[number(z[m]["energy_rank_associations"][key]) for m in MOD]] for key,lab in (
                ("neutral_probability","Mean held-out energy versus neutral probability"),("cue_neutral_entropy","Mean energy versus neutral cue entropy"),
                ("discovery_absolute_covariance_strength","Mean energy versus discovery coupling strength"),("independent_precision_discrepancy","Mean energy versus archived numerical discrepancy"),
                ("discovery_variance","Mean energy versus training variance"))],True),
            para("The family-averaged cross-wording rank correlation in absolute perturbation size was "+", ".join(N[m]+" "+ci(z[m]["within_wording_rank"]) for m in MOD)+". After cyclically substituting a different family it was "+", ".join(N[m]+" "+ci(z[m]["unrelated_rank"]) for m in MOD)+". The fixed-vocabulary correlations above are descriptive. Their sampling interpretation depends on the families and the specified vocabulary."))]

def decision_details(d):
    models=d["primary"]["models"];settings=d["design"]["models"];rows=[]
    for m in MOD:
        z=models[m]["natural"]
        for k,lab in (("null","Strength-matched rewirings"),("global_model","Validation-selected global"),("ridge","Unrestricted ridge, descriptive")):
            obj=z["h2"][k]
            rows.append([N[m]+", "+lab,ci(obj["effect"]),str(obj["positive"])+"/"+str(obj["negative"])+"/"+str(obj["ties"]),prob(obj["p"])])
    comparisons=page("Prospective effect sizes","What the paired topology comparisons measured",
        para("For each eligible family the model predicts wording 2 from wording 1. We compare signed cosine against each control in that family and average the paired gain within its eligible quartet. The two component sign tests concern the probability of a positive gain among decisive quartets. The practical criterion also requires a mean gain of at least 0.015 against each control."),
        grid(["Graph minus comparator","Mean gain [95% interval]","Wins/losses/ties","Sign p"],rows,True),
        para("The joint H2 p-value is the larger of the rewiring and global comparison p-values. The four primary H1/H2 p-values then undergo Holm correction. The ridge row provides a separate descriptive benchmark. The one-sided sign test allows asymmetric magnitudes and assumes independent design blocks under its sign-probability null."),
        grid(["Power simulation at 384 assignments","Qwen H1 / H2","Phi H1 / H2"],[[text,*[(lambda v:pct(v["h1"])+" / "+pct(v["h2"]))(next(v for v in settings[m]["rows"] if v["assigned"]==384 and v["scenario"]==k)) for m in MOD]]
            for k,text in (("null","Null simulation"),("modest","32% retrieval / 65% block wins"),("planned","35% retrieval / 70% block wins"),("historical","Historical plug-in alternative"))],True),
        label("The pilot-based tolerances were "+", ".join(N[m]+" "+prob(settings[m]["tolerance"]) for m in MOD)+". P-values alone cannot establish a practically large effect. Low power for the historical plug-in alternative limits inference about smaller gains."))
    pools=[]
    for m in MOD:
        for r in by(d,"secondary_fresh",m)["retrieval"]:
            pools.append([N[m]+", K="+str(r["k"]),r["blocks"],pct(r["top1"])+" ["+pct(r["top1_lo"])+", "+pct(r["top1_hi"])+"]",
                pct(r["top2"]),number(r["mrr"]),number(r["excess"])])
    identity=page("Candidate matching","Retrieval as more candidate histories are introduced",
        grid(["Checkpoint and pool","Blocks","Top-1 [95% interval]","Top-2","MRR","Excess"],pools,True),
        para("The chance baseline for a uniformly relabeled target is 1/K. K of two or four preserves the assigned matched quartet. Larger pools successively relax domain, suffix and then bookend matching as needed. Author and anchor still match. The source tables record the actual matching level for each pool. Different K values therefore compare both a new baseline and a different candidate set."),
        grid(["Within-quartet nuisance imbalance","Qwen difference [95% interval]","Phi difference [95% interval]"],[[lab,*[ci(models[m]["natural"]["balance"][key]["difference"]) for m in MOD]] for key,lab in (("input_tokens","Absolute token-count gap"),("block_named_mass","Absolute named-mass gap"))],True),
        para("A negative imbalance means that the corresponding wordings are closer on that nuisance than an incorrect pairing. Exact randomization of the primary quartet conditionally tests exchangeability of target identities. Continuous token length, vocabulary mass and style can make the corresponding wording resemble its source more closely than a distractor does. The auxiliary projected and nearest-distractor analyses address those limitations."))
    measured=[]
    for m in MOD:
        for lane,v in by(d,"evidence_fresh",m)["integrity"].items():
            measured.append([N[m]+", "+lane,v["families"],v["histories"],*[format(v[k],",") for k in ("logical_cue_prompts","association_backbone_calls","native_greedy_calls")]])
    budget=page("Measurement and compression","Which savings are physically available?",
        grid(["Actual acquisition","Families","Histories","Cue prompts","Packed calls","Factual calls"],measured,True),
        para("A physical association backbone call either encodes a shared history prefix or evaluates a packed group of two cue queries with their exact word-event branches. The factual decoder uses separate calls. Every core assignment contributes its original recording cost regardless of eligibility. The supplemental within-topic and different-word calls change the physical input."),
        grid(["Fixed cells on full panels","Qwen cues / packed calls","Phi cues / packed calls"],[[k,*[(lambda z:str(z["physical_cues"])+" / "+str(z["projected_packed_calls"]))(next(r for r in by(d,"synthesis",m)["probe_fractions"] if r["k"]==k)) for m in MOD]] for k in (4,8,16,32,64,128,256)],True),
        para("The second table describes a counterfactual acquisition over four histories with only the selected cues. Projected counts include four prefix calls. The observed full-panel recordings actually queried all 64 cues per history. Random projections mix the complete cell vector and do not realize a reduction in required cue prompts."))
    return [comparisons,identity,budget]



def support_cost_page(d):
    fresh=d["support_cost_fresh"]["models"];old=d["support_cost_historical"]["models"]
    methods=(("Frozen graph","frozen_routes"),("Frozen weights, rewired routes","fixed_weights_on_rewired_routes"),
        ("Refit weights on genuine routes","independent_weights_on_frozen_routes"),
        ("Refit weights on rewired routes","independent_weights_on_rewired_routes"),
        ("Matched global model","restricted_global"),("Matched word ridge","restricted_ridge"))
    rows=[]
    for label_,method in methods:
        cells=[]
        for m in MOD:
            s=fresh[m]["methods"][method]
            cells.append(number(s["on_support"]["mean"])+" / "+number(s["on_full_zero_outside"]["mean"]))
        rows.append([label_,*cells])
    prices=[[N[m],fresh[m]["order_source_cells"],fresh[m]["order_source_cues"],
             fresh[m]["identification_source_cells"],fresh[m]["identification_source_cues"]] for m in MOD]
    return page("Secondary measurement-budget control","What can each method do with the same cells?",
        para("Every predictor in this comparison receives only the frozen graph's selected source associations. Each predicts exactly the same target cells. The remaining target forecasts equal zero. The two restricted baselines retain their original development-selected settings and fit on the same eligible Phase 6 families. Each rewired result averages 24 maps."),
        grid(["Signed forecast cosine","Qwen active / full target","Phi active / full target"],rows,True),
        h("How output coverage changes the attainable score"),
        para("When a forecast is zero outside a cell set, its full-target cosine is its cosine on that set multiplied by the fraction of the target norm in that set. This fraction is the highest possible full-target cosine at that support. Its fresh block mean was "+modelpair(lambda m:format(fresh[m]["attainable_cosine_ceiling"]["mean"],".4%"))+". The withheld norm enters this diagnostic only after predicting."),
        para("Refitting a separate coefficient on every genuine and randomized route matches their predictor size and calibration. The genuine-minus-randomized full-target cosines were "+modelpair(lambda m:ci(fresh[m]["refitted_real_minus_refitted_rewired"]))+" on new families. Historical estimates were "+modelpair(lambda m:number(old[m]["refitted_real_minus_refitted_rewired"]["mean"]))+". These comparisons were specified during blinded acquisition and carry exploratory status."),
        h("Which cues an observer must query"),
        grid(["Checkpoint","Order cells","Order cues","Retrieval cells","Retrieval cues"],prices,True),
        label("Counts refer to one source contrast. Its two order arms each require those cues. Anonymous family identification also projects away a common source direction learned over the full permitted block and normalizes the full target. The 992 off-diagonal target cells all enter that normalization."))
