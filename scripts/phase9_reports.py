"""Build the internal report and atlas directly from audited experiment summaries."""
import csv
import json
import os
from pathlib import Path
import subprocess
import phase8_reports as style
from phase8_reports import page,grid,para,h,plate,entry,esc,link,label
from phase9_answers import answer_rows,f,pp,pct,pval,iv

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/ada_associations_v9";REP=ROOT/"report/phase9"
MOD=("qwen","phi");N={"qwen":"Qwen","phi":"Phi"}
def read(n):return json.loads((OUT/(n+".json")).read_text())
def rows(n):
    with (OUT/"tables"/(n+".csv")).open() as file:return list(csv.DictReader(file))
def prob(x):return f"{x:.6g}"
def interval(v,dec=3):return f"{v['mean']:+.{dec}f} [{v['lo']:+.{dec}f}, {v['hi']:+.{dec}f}]"
def cp(v):return f"{100*v['mean']:.1f}% [{100*v['lo']:.1f}, {100*v['hi']:.1f}]"
def saved_figure(name,cap,height=".46\\textheight"):return plate(name,height)+"\n"+label(cap)
def bibliography():
    records=json.loads((ROOT/"data/phase9/literature.json").read_text())["records"];pages=[];bib=[]
    for i,r in enumerate(records):
        kind={"book-chapter":"incollection","proceedings-article":"inproceedings"}.get(r.get("type"),"article")
        fields={"author":" and ".join(r["authors"]),"title":r["title"],"journal" if kind=="article" else "booktitle":r["venue"],"year":r["year"],"doi":r["doi"],"url":r["url"]}
        for name,k in (("volume","volume"),("pages","page"),("publisher","publisher")):
            if r.get(k):fields[name]=r[k]
        bib.append("@"+kind+"{phase9ref"+str(i+1)+",\n"+",\n".join("  "+k+" = {"+str(v)+"}" for k,v in fields.items())+"\n}")
    (REP/"references.bib").write_text("\n\n".join(bib)+"\n")
    for j in range(0,len(records),6):
        body=[]
        for i,r in enumerate(records[j:j+6],j+1):
            authors=r["authors"][0]+(" et al." if len(r["authors"])>1 else "")
            location=", ".join(str(v) for v in (r["venue"],r.get("volume"),r.get("page")) if v)
            body.append(entry(str(i),authors+" ("+str(r["year"])+"). "+r["title"]+". "+location+".")+" "+link(r["doi"],r["url"])+"\\par")
        pages.append(page("Sources","Primary research and lexical resources",*body))
    return pages

def render(name,pages):
    REP.mkdir(parents=True,exist_ok=True)
    theme=(ROOT/"report/phase8/style.tex").read_text().replace("Phase 8","Phase 9").replace("phase8","phase9")
    theme=theme.replace(r"\fontsize{22}{25}\selectfont\bfseries",r"\fontsize{22}{25}\selectfont\raggedright\hyphenpenalty=10000\exhyphenpenalty=10000\bfseries")
    (REP/"style.tex").write_text(theme)
    title=name.replace("_"," ");tex=REP/(name+".tex")
    tex.write_text(r"\input{style.tex}"+"\n"+r"\hypersetup{pdftitle={"+esc(title)+r"}}"+"\n"+r"\begin{document}"+"\n"+("\n"+r"\breakpage"+"\n").join(pages)+"\n"+r"\end{document}"+"\n")
    cache=ROOT/".local/phase9/latex"/name;cache.mkdir(parents=True,exist_ok=True)
    env={**os.environ,"SOURCE_DATE_EPOCH":"1797379200","FORCE_SOURCE_DATE":"1","TZ":"UTC"}
    for _ in range(2):
        job=subprocess.run(["pdflatex","-halt-on-error","-interaction=nonstopmode","-output-directory",str(cache),tex.name],cwd=REP,env=env,capture_output=True,text=True)
        if job.returncode:raise RuntimeError(job.stdout[-2500:])
    (REP/(name+".pdf")).write_bytes((cache/(name+".pdf")).read_bytes())
    return len(pages)

def scientific_report():
    pred=read("predictions_9");dec=read("decisions_9");summary=answer_rows();power=read("planning");sec=read("secondary_power")
    train=read("mode_training")["models"];modes=read("mode_evaluation_9")["models"];interp=read("interpretation_9");templates=read("templates_9")
    net=read("networks_9")["models"];inventory=read("inventory");ext=read("extensions")["models"];c=read("controls_9")["models"]
    opening=read("opening");fit=read("observer_fit");d=read("design");obs=pred["models"];fixtures=read("fixtures");materials=read("materials")
    examples=read("examples")["models"];whole=read("secondary_power")
    result=obs["phi"]["observers"]["sparse"]["order_delta"]
    ivcheck=read("interval_verification")
    readings=[x for entry in ivcheck["checkpoint"].values() for x in entry["sparse"].values()]
    readings+=[x for name in ("paired_interaction","four_distinct_words","residual_gains") for x in ivcheck[name].values()]
    phi=obs["phi"]["observers"]["sparse"]
    qwen=obs["qwen"]["observers"]["sparse"]
    control={q["control"]:q for q in c["phi"]["controls"]}
    decisions=dec["secondary"]
    pages=[page("Phase 9   /   Experimental report","Collective modes and conversation-specific information",
       para("Contextual association networks of large language models"),h("Independent result"),
       para(f"On {obs['phi']['blocks']} complete quartets, Phi recovered order on {pct(phi['order_correct']['mean'])} of correct-source pairings and {pct(phi['order_incorrect']['mean'])} of design-matched substitutions. The advantage was {iv(result,100)} percentage points (95% quartet interval, exact one-sided p = {pval(phi['exact']['p'])})."),
       h("Which information carries the advantage?"),
       para(f"Removing the average order direction on both sides gave {iv(control['generic_source_and_target_removed']['order'],100)} points. Removing the broader 67-dimensional source basis for cue, response and concentration patterns gave {iv(control['source_global_basis_removed']['order'],100)} points. These operations distinguish a common direction from family-varying changes along broad patterns."),
       h("Checkpoint and network comparisons"),
       para(f"Qwen alone gave {pp(qwen['order_delta']['mean'])} points. The paired Phi-minus-Qwen contrast was {pp(pred['interaction']['estimate']['mean'])} points (Holm p = {pval(decisions['interaction']['holm'])}). The adjusted Phi four-word covariance test had Holm p = {pval(decisions['four_word_Phi']['holm'])}. The residual graph’s simultaneous improvement test had Holm p = {pval(decisions['residual_Phi']['holm'])}. {templates['replicated_links']} of 96 nominated link tests passed correction and matched the discovery sign."),
       saved_figure("replication","Correct-source advantage with 95% whole-quartet intervals. The independent cohort uses shared literal bookends. Order recovery is in percentage points and continuous transfer is in cosine units.",".26\\textheight"),
       label("Internal scientific report · Persona Associations · December 2026. The checkpoints are Qwen2.5-7B-Instruct and Phi-4-mini-instruct. The atlas gives the dialogues and measured probabilities."))]
    pages.append(page("Study question","A factual answer can be identical under two histories",
        para("Two conversation histories contain the same exchanges, yet place the two inner topic blocks in opposite orders. After an identical factual question and a verified identical answer, the model receives separate association probes. The response law for each cue is measured from the native model probabilities. This isolates changes in the distribution of possible subsequent answers after the same observable factual response."),
        h("What the observer knows"),para("The primary observer sees both orderings of the first rewrite for one set of 32 words. It predicts which ordering produced the measured perturbation of the second rewrite on 32 disjoint words. The original sparse operator was trained on older families. A matched incorrect source changes the identity of the conversation while preserving the quartet’s assigned design."),
        h("Three distinct outcomes"),para("Order recovery concerns the sign of an alignment. Source substitution compares that recovery with all three other sources. Anonymous identification ranks candidate conversations when the sign can be hidden. The design also measures a population covariance between changes in two word associations without asking the observer to guess any family."),
        h("Where Phase 9 begins"),para("Phase 6 established finite directed response laws and predictive tests. Phase 7 measured transfer across held word sets. Phase 8 linked directed associations through reproducible co-change and released a secondary source-substitution table. Its 36-page report and 46-page atlas motivated a prospective test of that secondary observation.")))
    pages.append(page("Relationship to prior work","Repeatable directions and networks of associations",
        h("The closest network precedents"),para("Ahn, Bagrow and Lehmann used link communities, including in a word-association network. Faskowitz and colleagues studied networks of edge variables. Novelli and Razi showed how edge-level patterns can inherit lower-order structure. Here each node is the directed cue–response change induced by reversing actual conversation turns. Comparing four distinct words removes shared endpoints. Conditioning on the schedule tests beyond grouping in the experimental design."),
        h("The closest measurement precedents"),para("Dmochowski and colleagues estimate directions reproducible across independent trials. Stringer and colleagues estimate reliable variance using held repeat measurements. The two rewrites here supply independent realizations within a conversation family. A regularized generalized eigenproblem distinguishes large repeatable variance from high repeatability relative to total variance. Finn and colleagues’ connectivity fingerprinting motivates identity matching across measurements."),
        h("What transfers from behavioral research"),para("Human association norms, context-dependent features and response priming motivate the measured task. LLM World of Words establishes a direct precedent for behavioral word-network construction. The present population is generated conversations evaluated by two fixed checkpoints. Comparison with human norms would require independent human data. Original publication details and verified DOI links appear in the references.")))
    pages.append(page("Design geometry","From two word laws to a signed network response",
        r"\[D_f^r(i,j)=\sqrt{P^r_{f,AB}(i,j)}-\sqrt{P^r_{f,BA}(i,j)}.\]",
        para("P is the probability of a complete native one-word response including the assistant terminator. Distinct case and preceding-space variants are summed. A cue’s named probabilities need not sum to one. The unmeasured vocabulary is retained in 32 separately audited complementary bins. Closing the named rows would discard real variation in coverage."),
        para("The square-root transform treats a rare named event differently from an ordinary probability difference. The latter equals the square-root difference multiplied by the sum of the two square roots. The report compares the leading subspaces under both representations. Zero and zero-change remain valid measurements."),
        h("Probability-level safeguards"),grid(["Checkpoint","Largest row error","Exact pilot score error","Sensitivity tie zone"],[[N[m],f"{max(q['maximum_conservation_error'] for q in inventory['models'][m].values()):.2g}",f"{read('precision/'+m)['graph_cosine_error']:.3g}",f"{read('precision/'+m)['secondary_tolerance']:.3g}"] for m in MOD]),
        para("Qwen2.5-7B-Instruct and Phi-4-mini-instruct ran in FP32 with TF32 disabled on the external RTX 5000 Ada. Downstream calculations used FP64. The protocol mistakenly names Phi-3.5 in prose. Its pinned revision belongs to Phi-4-mini-instruct, as confirmed by the local file digests and the publisher. Packing and independent complete-sequence teacher forcing were checked before opening. The primary tie convention of 1e-9 is the one used in the historical substitution tables.")))
    pages.append(page("Materials and eligibility","Matched families and independent rewrite procedures",
        para(f"Mistral NeMo 12B and Qwen2.5-1.5B-Instruct wrote fact cards for {materials['families']} families. Qwen2.5-7B-Instruct and Phi-4-mini-instruct each rewrote the same six facts independently. The 1,152 candidate families and eight separate pilots used 2,320 distinct topic labels and senses. Common literal bookends within each eight-family pool replaced the two outer exchanges, leaving four genuine topical exchanges per wording. The original bookends were measured separately on 64 families."),
        para("An outcome-blind taxonomy audit replaced 124 initial senses in 120 families. Both sides of those families were reauthored. Family IDs, categorical pools and sample size were fixed throughout. Final quartet membership was determined from the corrected text before measurement."),
        para("Each matching pool shares two ordered categories, source model, factual anchor, opening order and eight neutral intervening exchanges. The optimum of 35 outcome-blind four-versus-four partitions minimizes differences in both subjects’ native token counts, lexical exposure and rewrite overlap. Each family’s AB and BA histories match in token length. Across families in a quartet, median topical length ranges were 13 tokens for wording one and 18 for wording two on both tokenizers."),
        grid(["Checkpoint","Assigned","Eligible families","Complete quartets","Eligible full networks"],[[N[m],len(d["assigned"]),obs[m]["eligible"],obs[m]["blocks"],templates["models"][m]["joint"]["families"]] for m in MOD]),
        para(f"Across generations, {len(materials['repeated_nonframe_exchanges'])} recorded nonframe repetitions were flagged and {materials['transcription_count']} active turns used the declared transcription fallback. Seven candidate turns contained CJK ideographs. The whole-quartet text-quality sensitivity covers those turns and format fallbacks. Genuine new family identities were checked against prior materials. All assignments, ineligible answers and their raw measurements remain available."),
        h("Automated review"),grid(["Reviewer","Fidelity sensitivity","Fidelity specificity","Relation sensitivity","Relation specificity"],[[{"qwen":"Qwen3-8B","phi":"Phi-4-mini"}[m],*[pct(inventory["rewrite_quality"][m]["controls"][role][v]) for role in ("fidelity","relation") for v in ("sensitivity","specificity")]] for m in MOD]),
        label("The Phi reviewer met the calibration criterion for both tasks. Qwen3-8B met it for fidelity and classified half of the negative relation controls correctly. All four natural factual answers determine primary eligibility.")))
    ppowers=[v for v in power["scenarios"] if v["assigned_quartets"]==288]
    pages.append(page("Registration and operating characteristics","Power was estimated from matched groups",
        para("The original sparse, global and unrestricted ridge rows were reconstructed on both historical cohorts. All correct-source rates, wrong-source rates and continuous excesses matched the released tables within 2 × 10 to the power −11. Each replicate in planning resampled whole groups and incorporated exact-answer attrition."),
        grid(["Variance source","3-point power","5-point power","8-point power"],[[f"Phase {v['variance_phase']}",*[pct(v["power"][k]) for k in ("0.03","0.05","0.08")]] for v in ppowers]),
        para("The design assigns 288 quartets to target at least 90% power for a five-percentage-point effect. An independent positive test at .05 is the primary decision. A five-point magnitude and the historical eight-point estimate are separate practical comparisons. Under 128 complete Phi quartets, confirmation would be withheld."),
        h("Separate secondary planning"),grid(["Phase 8 variability","Shift per comparator","Estimated power"],[[name,f"{alt['shift_each_component']:.3g}",pct(alt["power"])] for name,key in (("Paired interaction","interaction"),("Residual intersection","residual_IUT"),("Four-word aggregate","template")) for alt in [sec["inputs"]["8"][key]["alternatives"][1]]]),
        para("Secondary simulations use the stringent .05/3 threshold, observed joint comparator errors and group attrition. The historical full Phase 8 panel contains eight groups. Its aggregate-power estimate is particularly uncertain."),
        label("Preregistration commit "+opening["local"]+". Live origin/main matched the local commit at "+opening["utc"]+". No fresh family had been measured.")))
    pages.append(page("Mathematical development","The substitution contrast is a covariance trace",
        r"\[\Delta_{\cos}={1\over m}\sum_i x_i^\top y_i-{1\over m(m-1)}\sum_{i\ne j}x_i^\top y_j.\]",
        para("Let T be the sum of the diagonal scores and A the sum of every score. A equals m² times the inner product of the two group means. Replacing the off-diagonal sum by A − T gives"),
        r"\[\Delta_{\cos}={T-m\bar x^\top\bar y\over m-1}={1\over m-1}\sum_i (x_i-\bar x)^\top(y_i-\bar y).\]",
        para("A shared direction can yield excellent order recovery and zero identity information. A group-constant component cancels on the chosen normalized scale. Adding a generic component before normalization can rotate the individual unit vectors and alter the contrast."),
        h("Exactly additive contributions"),para("Expand each centered vector in a fixed orthonormal basis. Cross terms vanish when distinct orthogonal projections are multiplied, including the complement. The coordinate and subspace contributions sum to the original cosine contrast. Projecting and then normalizing again yields a separate observer. The reported decomposition assigns overlapping broad forecast directions first."),
        para(summary[18][1]),label("The complete derivations, counterexamples, hypotheses and finite-difference identities are in plan/Phase_9_Network_Theory.md.")))
    pages.append(page("Mathematical development","Thresholds, spectra and sparse residuals",
        r"\[\int_{-1}^{1}\!\Delta_{\rm accuracy}(t)\,dt=\Delta_{\cos}, \qquad \int_{-1}^{1}\!{\bf1}_{s>t}\,dt=1+s.\]",
        para("At the decision boundary, a small cosine perturbation can produce a full hit difference. The feature-level covariance identity extends to signed cosine. Binary scores are evaluated separately. Because the total sum of a quartet’s classification matrix stays fixed under target permutation, the exact positive test needs only the distribution of its diagonal sum. Two half-credits make an integer. Multiplication of the 24-assignment group polynomials yields the exact tail."),
        r"\[ W={A^\top A+B^\top B\over2(n-1)},\qquad C={A^\top B+B^\top A\over2(n-1)},\qquad W\pm C\succeq0.\]",
        para("Centered rewrite matrices A and B yield a positive variance operator W and an indefinite reproducibility operator C. The uncentered operator adds the outer product of the order mean. Generalized eigenvectors maximize repeatability divided by regularized total variance. The signed spectrum has distinct positive and negative inertia. Sample rank and small eigengaps restrict which single directions can be interpreted."),
        r"\[\|y-b\|^2-\|y-b-r\|^2=2\langle y-b,r\rangle-\|r\|^2.\]",
        para("A useful residual vector needs sufficient directional and scale agreement. A one-cell matrix is simultaneously rank one and sparse. Sequential prediction defines an estimand but does not uniquely decompose a biological or physical mechanism. Equal-cell, equal-parameter, equal-rank and rewired competitors quantify what the graph itself adds.")))
    pages.append(page("Independent confirmation","Source substitution and the two network tests",
        saved_figure("registered_decisions","Left shows the Phi advantage and the paired checkpoint difference in percentage points. Center shows Phi’s adjusted four-word template across cohorts 7, 8 and 9. Right shows the Phi residual graph’s gain against three competitors. Intervals resample whole groups within each test."),
        para(summary[0][1]),para(summary[1][1]),
        label("Pool-clustered sensitivity for Phi, in percentage points, was "+iv(interp["pool_cluster_sensitivity"]["phi"],100)+". This resamples complete eight-family grouping pools and retains the quartet-weighted statistic.")))
    pages.append(page("Decision family","One primary and three corrected secondary tests",
        grid(["Question","Effect","Raw p","Holm p","Decision"],[
          ["Phi source substitution",pp(result["mean"])+" pp",pval(dec["models"]["phi"]["exact_p"]),"primary","met" if dec["primary_passed"] else "not met"],
          *[[name,eff,pval(dec["secondary"][k]["p"]),pval(dec["secondary"][k]["holm"]),"met" if dec["secondary"][k]["passed"] else "not met"] for k,name,eff in (
              ("interaction","Phi − Qwen interaction",pp(pred["interaction"]["estimate"]["mean"])+" pp"),
              ("four_word_Phi","Adjusted Phi four-word template",f(templates["models"]["phi"]["joint"]["estimate"]["mean"])),
              ("residual_Phi","Phi residual intersection","3 gains"))]]),
        para("The interaction compares the two checkpoints within the same eligible quartet. The four-word statistic is a normalized bilinear response in training-template units. The residual intersection requires improvement over the global-plus-low-rank model, unrestricted ridge and matched rewired residuals. All three secondary p-values share Holm .05."),
        h("Independent implementations"),para("The second scorer explicitly assembled the sparse coefficient matrix and formed sixteen normalized comparisons per quartet. It computed exact tails by polynomial shifts, rebuilt the paired checkpoint comparison, assembled the residual matrices, and independently summed the four-word dyads. The independently reconstructed decisions agreed."),
        grid(["Checkpoint","Common-source score error","Exact p"],[[N[m],f"{dec['models'][m]['max_cosine_error']:.3g}",pval(dec["models"][m]["exact_p"])] for m in MOD]),
        label(f"The largest four-word matrix discrepancy was {dec['independent_template_difference']:.3g}. Independently calculated bootstrap frequencies and order statistics agreed on {len(readings)} sets of means and confidence limits to within {max(x['max_abs_error'] for x in readings):.2g}.")))
    return pages


def evidence_pages():
    pred=read("predictions_9")["models"];r=read("mode_evaluation_9");tr=read("mode_training")["models"]
    controls=read("controls_9")["models"];net=read("networks_9")["models"];ext=read("extensions")["models"];ip=read("interpretation_9")["models"]
    fig=lambda n,c:saved_figure(n,c,".40\\textheight")
    answers=answer_rows();pages=[];tp=read("templates_9")
    pages.append(page("Experiment D","The boundary between better and worse alignment",
        fig("score_distribution","Each distribution is normalized separately. A correct family contributes one diagonal pairing and three ordered incorrect pairings."),
        para(answers[3][1]),para(answers[4][1]),
        grid(["Checkpoint","Correct cosine","Wrong cosine","Continuous excess"],[[N[m],f(pred[m]["observers"]["sparse"]["cosine_correct"]["mean"]),f(pred[m]["observers"]["sparse"]["cosine_incorrect"]["mean"]),interval(pred[m]["observers"]["sparse"]["cosine_delta"])] for m in MOD])))
    pages.append(page("Experiment D","Can global, lexical or measurement factors explain it?",
        fig("sensitivity","Whole-quartet order contrasts under the designated counterfactual scoring rules. The first row is the frozen direct replication."),
        para(answers[2][1]),para("The 67-dimensional neutral source basis includes cue and response strength patterns, named-probability terms and a temperature tangent. Removing it changes the input seen by the observer. The separate covariate adjustment predicts score variation from coverage, concentration, entropy, lexical and length features fitted in Phase 6. Topic and literal-mention masks apply identically to all four candidates."),
        grid(["Checkpoint","Literal mask retained","Topic mask retained","Between-graph source overlap"],[[N[m],pct(next(v["target_fraction"] for v in controls[m]["controls"] if v["control"]=="direct_lexical")),pct(next(v["target_fraction"] for v in controls[m]["controls"] if v["control"]=="topic_related")),pct(ip[m]["support"]["source_overlap"])] for m in MOD])))
    rates={}
    source_rows=[]
    for phase in (7,8,9):
        for model,row in read(f"predictions_{phase}")["models"].items():
            measurements=row["observers"]["sparse"]
            rates[phase,model]=[measurements[key]["mean"] for key in ("order_correct","order_incorrect")]
            source_rows.append([N[model],str(phase),pct(rates[phase,model][0]),pct(rates[phase,model][1]),pp(measurements["order_delta"]["mean"])])
    changes={m:[rates[9,m][k]-rates[8,m][k] for k in (0,1)] for m in MOD}
    pages.append(page("Experiment D","How both recovery rates changed across cohorts",
        fig("source_pairs","Each correct-source rate and each substituted-source rate has its own 95% whole-quartet interval. The registered advantage uses their paired difference."),
        grid(["Checkpoint","Cohort","Correct source","Substituted source","Difference, pp"],source_rows,True),
        para(f"From Phase 8 to Phase 9, Phi’s rates shifted by {pp(changes['phi'][0])} points for the correct source and {pp(changes['phi'][1])} for the substituted source. Qwen’s corresponding shifts were {pp(changes['qwen'][0])} and {pp(changes['qwen'][1])} points."),
        label("Each cohort has its own families and matching conditions. The 64-family bookend crossover separately measures the effect of exchanging the original and shared bookends on the same conversations.")))
    accounting=[]
    for n in (7,8,9):
        view=read(f"controls_{n}")["models"]["phi"]["source_attribution"]["frozen_training_mean"]["order"]
        accounting.append([str(n),cp(view["common_source"]),iv(view["correct_minus_common"],100),iv(view["common_minus_wrong"],100)])
    pages.append(page("Experiment D","Why the historical gains need a baseline",
        fig("checkpoint_factors","The source law, fitted readout and target law contribute to the paired Phi-minus-Qwen contrast. The six-order allocation uses the same intact observations within each cohort."),
        para("A training-mean source gives equal correct and incorrect rates by construction. The following decomposition expresses Phi's correct-source uplift and mismatch loss against that common forecast in percentage points. A negative mismatch-loss value means the wrong source itself improves on the historical mean."),
        grid(["Cohort","Common order accuracy","Correct minus common, pp","Common minus wrong, pp"],accounting,True),
        label("The quartet-mean baseline produces the same total advantage with a different division between its two terms. The next page crosses the source and target measurements explicitly.")))
    cross=read("interpretation_9")["checkpoint_factorial"];split=cross["attribution"]
    pages.append(page("Experiment D","What changes when the checkpoint changes?",
        para("The source probabilities, sparse operator and target probabilities can be switched independently on the same eligible quartets. Each combination below uses the same 64 words and correct-minus-wrong scoring rule."),
        grid(["Source","Operator","Target","Order advantage, pp","Cosine advantage"],
            [[N[q["source"]],N[q["operator"]],N[q["target"]],iv(q["order"],100),interval(q["cosine"])] for q in cross["cells"]],True),
        h("Allocating the measured Phi-minus-Qwen contrast"),
        grid(["Factor switched","Order contribution, pp","Cosine contribution"],
            [[s.replace("_"," ").title(),iv(split["order"]["components"][s],100),interval(split["cosine"]["components"][s])] for s in split["order"]["components"]],True),
        para("Each contribution is the average increment over the six possible switching orders. Their sum equals the paired checkpoint contrast in each quartet. The allocation describes the specific measured readouts and checkpoints. Identifying an architectural effect would require separately controlled training and model variants.")))
    pages.append(page("Experiments A and B","Variance and reproducibility have different spectra",
        fig("repeatability_scree","Shading is the pointwise 95% envelope of within-schedule intact-wording permutations on Phase 6. New families do not select these axes."),
        grid(["Checkpoint","Variance participation","Entropy rank","Cross positive participation","Top-4 variance"],[[N[m],f(tr[m]["variance"]["participation"]),f(tr[m]["variance"]["entropy_rank"]),f(tr[m]["positive_cross"]["participation"]),pct(tr[m]["variance"]["fractions"][1])] for m in MOD]),
        para(answers[5][1]),para("A realistic second reference independently exchanges intact cue rows inside schedule groups. This preserves each cue’s observed probability profile, concentration and wordings, while breaking cross-cue family coherence. The atlas shows the variance spectrum and this reference alongside the signed cross spectrum.")))
    def uncentered(checkpoint):
        scores={v["removed"]:v["profile_correlation"] for v in r["models"][checkpoint]["ablation"] if v["method"]=="uncentered_PC"}
        return ", ".join(f(scores[k]) for k in (0,1,4))
    pages.append(page("Experiments A and B","Removing the first few directions",
        fig("mode_ablation","The frozen discovery subspace is removed from both discovery and independent measurements. The ordinate is the correlation of association-pair weights without shared endpoints."),
        para(answers[8][1]),para(answers[6][1]),
        label(f"On fresh families, removing zero, one and four uncentered directions gave link-profile correlations of {uncentered('qwen')} on Qwen and {uncentered('phi')} on Phi. The historical size of the deflation effect depends on the cohort."),
        grid(["Checkpoint","Held raw versus root overlap, k=4","Other-model direction 1 r"],[[N[m],f(r["models"][m]["raw_probability_vs_root_angles"]["4"]["mean_squared_overlap"]),f(r["models"][m]["other_checkpoint_transfer"]["within_group_rewrite_r"][0])] for m in MOD])))
    pages.append(page("Experiment B","What the leading signed loadings measure",
        fig("localization","Each mark is one of the first eight training directions for that method. The horizontal axis measures how many named associations effectively carry a unit-length direction."),
        para(answers[7][1]),
        grid(["Checkpoint","First direction r","Behavioral-model held R²","Negative lobe leading destinations"],[[N[m],f(r["models"][m]["methods"]["repro"]["repeatability"][0]),f(ip[m]["behavior"]["fits"][0]["held_R2"]),", ".join(ip[m]["behavior"]["lobes"][1]["top_destinations"][:3])] for m in MOD]),
        para("Concreteness and SUBTLEX frequency cover all 96 words in the two vocabularies. WordNet sense count describes lexical ambiguity, while the pinned MiniLM representation supplies a separate cosine-based semantic covariate. A fitted descriptor relationship is descriptive and its sign depends on the explicit loading orientation.")))
    pages.append(page("Experiment C","Predicting a held target from a disjoint source",
        fig("observer_hierarchy","Each forecast uses the same source and target words and is scored on the same complete quartets. The ordinate is the paired signed cosine."),
        para("The global marginal map carries neutral cue/response variation into the target. The reduced-rank map uses residual source coordinates, and the sparse residual graph fits genuine out-of-fold target errors. Independent families never contribute to parameter or support selection. Ridge is the frozen unrestricted conventional predictor."),
        grid(["Checkpoint","M5 squared error","M6 squared error","Ridge squared error","M6 order"],[[N[m],*[f(pred[m]["observers"][k]["normalized_mse"]["mean"]) for k in ("global_low","full_residual","ridge")],cp(pred[m]["observers"]["full_residual"]["order_correct"])] for m in MOD]),
        label("Squared errors are divided by mean Phase 6 target energy. The comprehensive observer table also reports signed coordinate agreement, mismatched cosine and source-specific gains.")))
    pages.append(page("Experiment C","Does residual routing earn its complexity?",
        fig("residual_benchmarks","Positive values favor the additional residual graph. The pale band is the exploratory ±.01 cosine equivalence range."),
        para(answers[11][1]),
        grid(["Checkpoint","M6 − restricted cell regression","M6 − equal-rank fit","Equivalence p vs M5"],[[N[m],interval(pred[m]["residual"]["restricted_regression"]["gain"]),interval(pred[m]["residual"]["equal_rank"]["gain"]),pval(pred[m]["residual"]["global_low"]["tost_p"])] for m in MOD]),
        label("The equivalence comparison is exploratory. Four shared layer coefficients, 64 active source and target cells and the associated routing choices determine graph cost. The unrestricted same-cell comparator fits many more coefficients.")))
    pages.append(page("Experiment E","Order recovery and anonymous family identification",
        fig("identification","Chance follows the reciprocal of the number of candidates. Four-way candidates are the complete matched quartets. Sixteen-way sets use a broader pool match."),
        para(answers[15][1]),
        grid(["Checkpoint","Hidden-sign MRR","Hidden-sign top two","Joint hidden assignment","Fano lower endpoint, bits"],[[N[m],f(q["mrr"]["mean"]),pct(q["top2"]["mean"]),pct(read("identification_9")["models"][m]["joint_quartet"]["absolute_cosine"]["mean"]),f(q["fano_lower_endpoint_bits"])] for m in MOD for q in [next(v for v in read("identification_9")["models"][m]["tasks"] if v["k"]==4 and v["method"]=="absolute_cosine")]]),
        label("Reversing a signed difference leaves its absolute similarity unchanged. A single history retains overall probability levels. When allowed to assign all four families jointly, the single-history method reached "+pct(read("identification_9")["models"]["phi"]["joint_quartet"]["anonymous_one_history"]["mean"])+" on Phi and "+pct(read("identification_9")["models"]["qwen"]["joint_quartet"]["anonymous_one_history"]["mean"])+" on Qwen. Fano bounds apply to the specified decoder and candidate prior.")))
    pages.append(page("Experiment F","Four distinct words and the network of changes",
        fig("network_stability","Each bar is an independent-cohort profile correlation of association-pair weights. Inference on the adjusted four-word template instead permutes intact families inside matched groups."),
        para(answers[12][1]),para(answers[13][1]),
        grid(["Checkpoint","Raw aggregate","Adjusted aggregate","Adjusted units"],[[N[m],interval(tp["models"][m]["raw"]["estimate"]),interval(tp["models"][m]["joint"]["estimate"]),tp["models"][m]["joint"]["estimate"]["n"]] for m in MOD])))
    pages.append(page("Experiment F","Residual topology and conditional dependence",
        h("Two levels of network"),para("The ordinary 64-node word graph is directed. The higher-order graph connects directed association coordinates by symmetric co-change. Within-wording covariance mixes stable context variation with wording variance. Cross-wording covariance targets the part shared between independent rewrites. The adjusted matrix removes marginals, self effects and train-fitted output/text effects. Four adjusted training directions are then removed. A 64-node restricted panel supplies a regularized partial correlation."),
        grid(["Checkpoint and layer","Four-word r","Controlled r","Community ARI","Strong overlap"],[[N[m]+" / "+k.replace("_"," "),f(v["disjoint_r"]),f(v["adjusted_disjoint_r"]),f(v["community_ari"]),pct(v["proportion_strong_shared"])] for m in MOD for k,v in net[m]["layers"].items()],True),
        para("A separate full census evaluates every one of the 8,386,560 higher-order pairs. Among 7,624,512 strictly four-word pairs, the independent residual profile correlations were "+f(net["qwen"]["all_4096_nodes"]["collective_residual"]["four_distinct"]["profile_r"])+" on Qwen and "+f(net["phi"]["all_4096_nodes"]["collective_residual"]["four_distinct"]["profile_r"])+" on Phi. The nominated-panel confirmatory test is a distinct analysis."),
        para(answers[14][1]),para("The controlled profile correlation residualizes neutral probability, heterogeneous coordinate scale and endpoint semantic similarity. A separate matched-node relabeling reference preserves bins of neutral probability, variance and self status. The directed-association nodes remain statistical coordinates. The partial network depends on its restricted panel and shrinkage.")))
    lag_amplitudes={}
    for m in MOD:
        amplitudes={row["lane"]:row["amplitude"]["mean"] for row in ext[m]["perturbations"]["curves"]}
        lag_amplitudes[m]=", ".join(f(amplitudes[lane]) for lane in ("lag0","lag4","base8","lag16"))
    pages.append(page("Experiment G","Susceptibility under controlled exposure and delay",
        fig("response_curves","Mean AB–BA square-root probability contrast across complete families and independent rewrites. Four examples are plotted. The tables retain seven named associations and family intervals."),
        para(answers[16][1]),
        grid(["Checkpoint","Complete families","Interaction norm","Midpoint departure","Exposure curvature"],[[N[m],v["complete"],f(v["interaction_norm"]["mean"]),f(v["lag_midpoint_departure"]["mean"]),f(v["exposure_curvature"]["mean"])] for m in MOD for v in [ext[m]["perturbations"]]]),
        para("At 0, 4, 8 and 16 neutral turns the mean perturbation norms were "+lag_amplitudes["qwen"]+" on Qwen and "+lag_amplitudes["phi"]+" on Phi. The decline describes this schedule. Repeating material also adds conversation length, which limits interpretation of the finite exposure slopes.")))
    pages.append(page("Generalization","New words and different bookends",
        fig("vocabulary_transfer","The 32 alternative words share no lexemes with the original vocabulary. Frozen semantic and collective transport use historical fits. The supervised map and the new covariance network both use the assigned development families and are evaluated on separate held families."),
        grid(["Checkpoint","Alt fit / held","Held groups","New-network aggregate","Original − shared bookends, pp"],[[N[m],str(v["fit"])+" / "+str(v["test"]),v["test_quartets"],interval(v["independent_network"],5),iv(ext[m]["bookends"]["paired_order_difference"],100)] for m in MOD for v in [ext[m]["alternative"]]]),
        para(answers[9][1]),label("The measured named probability mass fell from "+pct(ext['qwen']['alternative']['coverage_old'])+" to "+pct(ext['qwen']['alternative']['coverage_new'])+" on Qwen and from "+pct(ext['phi']['alternative']['coverage_old'])+" to "+pct(ext['phi']['alternative']['coverage_new'])+" on Phi when changing from 64 to 32 words. Source-to-target forecasts are scored by their signed alignment. The independent network test scores coordination across the two rewrites. The bookend comparison pairs the same family in both conditions.")))
    influence=read("group_influence")["cohorts"]["9"]
    influence_rows=[]
    for m in MOD:
        for key,name,mult in (("source_substitution","Source, pp",100),("adjusted_four_word","Four-word score",1)):
            entry_=influence[m][key]
            low,high=entry_["leave_one_group_mean_range"]
            influence_rows.append([N[m],name,str(entry_["groups"]),f"{entry_['positive']} / {entry_['within_1e-12_of_zero']} / {entry_['negative']}",
                f"{mult*entry_['quartiles'][1]:+.3f}",f"{mult*low:+.3f} to {mult*high:+.3f}",pct(entry_["largest_share_absolute_group_scores"])])
    four=influence["phi"]["adjusted_four_word"]
    source=influence["phi"]["source_substitution"]
    pages.append(page("Exploratory sensitivity","How much does a single matched group contribute?",
        para("After scoring the registered outcomes, we checked their sensitivity to any one matched group. Each row retains its original groups and scores. We recomputed the mean after omitting each group in turn. The last column gives the largest absolute group score divided by the sum of all absolute group scores."),
        grid(["Model","Quantity","Groups","+ / 0 / −","Median","Delete-one means","Largest share"],influence_rows,True),
        h("Reading the Phi estimates"),para(f"Omitting any one eligible quartet left the source advantage between {100*source['leave_one_group_mean_range'][0]:.2f} and {100*source['leave_one_group_mean_range'][1]:.2f} percentage points. The adjusted four-word mean ranged from {four['leave_one_group_mean_range'][0]:.3f} to {four['leave_one_group_mean_range'][1]:.3f} in template units. Its median group score was {four['quartiles'][1]:.3f}."),
        para("The deletion range describes the effect of omitting one observed group. The bootstrap interval addresses sampling uncertainty and the registered permutation test addresses conditional label exchangeability. The original decisions use the entire eligible sample."),
        label("Source rows are in percentage points. Four-word rows are in normalized bilinear template units. The full record includes all three cohorts and both checkpoints.")))
    slope_rows=[]
    for m in MOD:
        for key,name in (("lag_0_4","Lag 0 to 4"),("exposure_1_2","Exposure 1 to 2")):
            info=ext[m]["perturbations"]["independent_slope_forecasts"][key]
            if info["estimable"]:
                metrics=info["methods"]["eight_modes"]
                slope_rows.append([N[m],name,info["test"],interval(metrics["signed_cosine"]),interval(metrics["norm_error_gain_over_zero"])])
    pages.append(page("Experiment G","Predicting the direction and size of a response",
        fig("slope_forecasts","Each estimate uses the initial source wording to predict a slope in the independent target wording at a new intensity. Intervals resample held families from distinct matched groups."),
        para("Even and odd positions in the registered panel formed separate development and test groups. Eight frozen Phase 6 directions were restricted to the 16 words. A diagonal shrinkage regression learned on the development families maps initial amplitudes into response slopes. Benchmarks use a zero change, a mean training response or one scalar coefficient."),
        grid(["Checkpoint","Contrast","Held","Directional cosine","Absolute norm error gain"],slope_rows),
        label("A positive norm-error gain means a smaller error in the predicted magnitude than the zero-change baseline. The plotted squared-error gain also incorporates directional errors and is normalized by the training slope energy.")))
    for j in range(0,len(answers),4):
        pages.append(page("Scientific conclusions",f"Questions {j+1}–{min(j+4,len(answers))}",*[entry(str(i)+". "+q,a) for i,(q,a) in enumerate(answers[j:j+4],j+1)]))
    return pages

def verification_pages():
    q=read("fixtures");dec=read("decisions_9");inv=read("inventory")
    pages=[page("Validation and limitations","Ground-truth checks and uncertainty",
       grid(["Fixture","Result"],[["Null trials",str(q["null_trials"])],["Exact-null rejection frequency at .05",pct(q["false_positive_frequency"])],["Planted directional detection",pct(q["planted_detection"])],["Generic order recovery / four-way identity",pct(q["common_order_accuracy"])+" / "+pct(q["common_ID"])],["Controlled repeatable subspace / variance overlap",f(q["reproducible_subspace_overlap"])+" / "+f(q["variance_subspace_overlap"])],["Unconstrained high-variance noise overlap",f(q["finite_unconstrained_noise"]["reproducible_overlap"])],["Planted route / rewired cosine",f(q["planted_route_cosine"])+" / "+f(q["rewired_route_cosine"])],["Maximum squared-improvement identity error",f"{q['squared_gain_identity_error']:.3g}"]]),
       para("In the unconstrained high-variance simulation, two random finite noise draws can possess accidental cross-covariance. A separate fixture explicitly orthogonalizes the nuisance amplitudes to test a planted, known repeatable subspace. Reporting both cases distinguishes the operator’s algebraic behavior from finite-sample stability."),
       para("The primary p-value is exact conditional on exchangeability of the four target identities within each matched quartet under the null. Remaining text differences limit that assumption. The 95% intervals resample whole quartets, and a second interval resamples both quartets in each matching pool. Nearly tied eigenvalues limit single-axis interpretation. The four-word template is one population-level test."),
       para("Generation, reviews and measurements share model families. Both exact-answer conditioning and lexical matching change which populations can be described. Differences in tokenizer coverage, semantic support and behavior covary with checkpoint. Two checkpoint observations cannot separate architecture from training or alignment.")),
       page("Reproduction","Recompute the evidence from retained native measurements",
       para("The repository contains the material banks, judge calibration, compact probabilities, frozen fits, decision tables, signed GEXF exports and LaTeX sources. The checkpoint correction and complete publisher digest comparison are also retained. Model weights and restart caches are excluded. The reports and figures are fully generated from the released records."),
       h("Run order"),para("Verify all eight older manifests, then verify the Phase 9 freeze against its live-main opening record. Recompute the historical replay, power operating characteristics and planted fixtures. Refit development directions and evaluators separately from the frozen operands used for the replicated decision. Recompute all held scores, independent tests and network layers. Regenerate figures, import GEXF into Gephi Toolkit and compile the PDFs."),
       grid(["Checkpoint","Measured histories","Named probabilities","Measured GPU hours","Peak memory, GiB"],[[N[m],f"{sum(v['histories'] for v in inv['models'][m].values()):,}",f"{sum(v['named_probabilities'] for v in inv['models'][m].values()):,}",f"{sum(v['observed_gpu_hours'] for v in inv['models'][m].values()):.2f}",f"{max(v['peak_mib'] for v in inv['models'][m].values())/1024:.2f}"] for m in MOD]),
       para("Run python3 scripts/phase9_seal.py verify and python3 scripts/phase9_reconstruct.py from the repository root. The latter uses an isolated Git archive and the same physical Ada. Consult results/ada_associations_v9/REPRODUCE.md for pinned dependencies, inputs and comparison tolerances."),
       label("CPU operations cover transcription, files, vector graphics, Gephi, document compilation and QA. Registered inference, matrix computation, numerical simulation and statistical tests run on the single locally attached RTX 5000 Ada."))]
    return pages


def example_pages(include_transcripts=True):
    book=read("examples");items=book["models"];out=[];suffixes={}
    for m in MOD:
        for a in items[m]:
            sig=json.dumps(a["neutral_suffix"]);suffixes.setdefault(sig,len(suffixes)+1)
    for m in MOD:
        for a in items[m]:
            if not include_transcripts and a is not items[m][0]:continue
            mode=sum(a["mode_terms"])
            out.append(page("Measured case   /   "+N[m],a["id"]+"  "+a["selection"],
                para("The topics are "+" and ".join(a["topics"])+". The scored target is "+a["word"]+". The target coordinate was chosen by largest absolute sparse forecast within this family. Family selection used the rule in the heading. Its whole-vector signed cosine was "+f(a["cosine"])+"."),
                h("Actual factual question and replies"),para(a["anchor"][0]+"  Expected answer "+a["anchor"][1]+". The four natural replies, in wording and AB/BA order, were "+", ".join(repr(v["text"]) for v in a["natural"])+"."),
                grid(["Measured target event","Value"],[["Probability under wording 2, AB",prob(a["AB"])],["Probability under wording 2, BA",prob(a["BA"])],["Observed square-root difference",prob(a["observed"])],["Frozen Phase 8 sparse forecast",prob(a["predicted"])],["M6 global / low-rank / sparse residual", " / ".join(prob(a[k]) for k in ("global_forecast","low_forecast","residual_forecast"))],["M6 total forecast",prob(a["combined_forecast"])],["Observed mean / leading 8 modes / orthogonal remainder"," / ".join(prob(v) for v in (a["training_mean"],mode,a["orthogonal_remainder"]))]]),
                h("Incoming graph routes"),grid(["Source association","Source AB","Source BA","Route contribution"],[[v["source"],prob(v["source_AB"]),prob(v["source_BA"]),prob(v["contribution"])] for v in a["routes"]],True),
                label("The signed route contributions sum to the sparse forecast. The observed modal remainder and fitted residual forecast refer to different decompositions. Absolute probabilities are reported on the native complete-word scale.")))
            if include_transcripts:
                for k,wording in enumerate(a["wordings"]):
                    blocks=[entry(str(j+1)+". "+q,ans) for j,(q,ans) in enumerate(wording)]
                    out.append(page("Measured dialogue   /   "+N[m],a["id"]+"  Wording "+str(k+1),para("Topic pair "+" / ".join(a["topics"])+". Each bold question is followed by the exact written answer. The ordering codes give the sequence presented to the subject."),
                       *blocks,grid(["Order","Exchange sequence"],[["AB"," → ".join(str(v+1) for v in a["AB_slots"])],["BA"," → ".join(str(v+1) for v in a["BA_slots"])]]),
                       para("Both histories then receive neutral suffix "+str(suffixes[json.dumps(a["neutral_suffix"])])+" from the atlas catalogue, followed by the factual question "+a["anchor"][0]+(" All four replies matched the digit "+a["anchor"][1]+"." if a["eligible"] else " The case ledger gives the four actual replies and the canonical digit.")),
                       label("The two probes use independent copies of a factual-answer history. Each cue starts with the same conversation prefix.")))
                out.append(page("Familiar associations   /   "+N[m],a["id"]+"  Named responses",
                    grid(["Association","AB probability","BA probability","Forecast","Observed Δ√P"],[[v["word"],prob(v["AB"]),prob(v["BA"]),prob(v["forecast"]),prob(v["sqrt_change"])] for v in a["named"]],True),
                    para(book["named_forecast"]),
                    grid(["Association","Training mean","First direction","Next seven","Remainder"],[[v["word"],prob(v["training_mean"]),prob(v["mode_terms"][0]),prob(sum(v["mode_terms"][1:])),prob(v["orthogonal_remainder"])] for v in a["named"]],True),
                    para("The scores above use all wordings and histories specified on the preceding pages. Across each row of the second table, the four terms sum to the observed target contrast within displayed rounding. Individual events can be extremely rare even when the total named coverage is appreciable."),
                    label("The seven association names were set in advance. Their forecasts exclude every source coordinate involving either target word. The fitted model is separately labeled to keep it distinct from the original sparse operator.")))
    if include_transcripts:
        for sig,num in suffixes.items():
            out.append(page("Dialogue catalogue","Neutral suffix "+str(num),para("These exchanges follow the ordered topical turns and precede the factual question, in exactly the order printed. Matching holds the suffix fixed inside every quartet."),
                *[entry(str(i+1)+". "+q,a) for i,(q,a) in enumerate(json.loads(sig))]))
    return out

def atlas():
    d=read("decisions_9");net=read("networks_9")["models"];mo=read("mode_training")["models"];ip=read("interpretation_9")["models"]
    ps=[page("Phase 9   /   Network atlas","Collective modes in contextual association networks",
        para("Named concepts, signed association changes and independent conversation-family measurements"),
        h("How to read the maps"),para("A word graph draws an arrow from a cue to one possible response. In a higher-order graph an entire directed association is one node. A link means that two changes co-vary across experimental families. The sign describes coordinated or opposing changes. The statistical analysis uses all permitted pairs in the relevant panel."),
        para("The same node has the same position across comparable maps. For the three main higher-order layers the same 900 discovery-selected candidate edges are drawn. Held weights determine color and width against the same reference scale. A fading edge therefore has a measured interpretation. A display restriction is independent of the statistical test."),
        para("Teal represents positive signed values and rust represents negative values. Word-node colors denote the frozen ordinary vocabulary communities. Higher-order node colors denote discovery edge communities. The ranked list beside each plate supplies readable labels and numerical values even in a dense layout."),
        saved_figure("map_phi_four_words","Phi’s independent four-distinct-word network. Each point represents a directed association and each line joins perturbations that co-vary across the measured families. The full-size plate and the signed data follow.",".35\\textheight"),
        label("The maps compare Qwen2.5-7B-Instruct and Phi-4-mini-instruct. The experimental report documents the pinned revisions, study design and statistical decisions."))]
    desc={
      "ordinary":("Ordinary semantic associations","Directed arrows show neutral native word probabilities. The 220 largest neutral entries are retained for display. Small loops indicate self-association. The strongest non-self links among the top 38 entries receive arrowheads, and the export retains every direction. The actual statistical network contains the full 64-by-64 matrix."),
      "within_covariance":("Within-wording covariation","These links summarize the average covariance of association changes within each wording. Colors report the independent held value among the strongest discovery links. The next cross-wording comparison isolates coordination that transfers to a separately written dialogue."),
      "perturbation":("A signed conversational perturbation","The first eligible full family supplies a measured signed AB-minus-BA square-root probability change in wording 1. Node positions match the neutral word map. Positive and negative arrows can occur among ordinarily strong or weak associations."),
      "cross_wording":("Reproducible contextual co-change","A node is a directed cue–response association. The displayed candidates are the 900 largest absolute discovery cross-wording weights. Their colors and widths show independent held covariance on frozen training scales."),
      "global_adjusted":("After global adjustment","The same nodes, coordinates, edge candidates and color scale are used as on the raw reproducible map. Cue/response marginals, self effects and the training-fitted probability and text covariates have been removed. Groups are centered within their own schedule."),
      "collective_residual":("After collective-mode removal","Four leading adjusted training variance directions are removed from the globally adjusted network. The same 900 candidate links and original scale make attenuated, surviving and reversing relationships visible."),
      "four_words":("Four distinct words per connection","Each link joins two non-self associations whose four words are distinct. The 900 strongest discovery candidates satisfying this restriction are displayed. The confirmatory aggregate uses the full eligible template."),
      "partial":("Restricted conditional dependence","The displayed pairs belong to the first 64 registered associations. We invert the within-wording standardized covariance with a .30 diagonal ridge. The resulting partial correlations depend on that panel and shrinkage."),
      "mode_1":("Leading reproducible mode","The first unit-length positive cross-wording eigenvector is reshaped into a directed cue–response matrix. Each arrow is a signed loading. The global mode sign is fixed by its largest absolute coordinate."),
      "mode_2":("Second reproducible mode","The same word locations reveal positive and negative contributions to the second historical cross-wording direction. Display shows up to 160 loading entries. The held repeatability test uses the complete learned vector.")}
    for layer,(title,cap) in desc.items():
        for m in MOD:
            extra=""
            if layer in net[m]["layers"]:
                v=net[m]["layers"][layer];extra=f" Four-word profile r = {f(v['disjoint_r'])}. Strong-edge overlap = {pct(v['proportion_strong_shared'])}. Community ARI = {f(v['community_ari'])}."
            elif layer.startswith("mode"):
                k=int(layer[-1]);a=mo[m]["interpretation"][7+k];extra=f" Its effective support is {a['participating_cells']:.1f} of 4,096 possible associations. Positive loadings carry {pct(a['positive_energy'])} of squared loading energy."
            ps.append(page("Network plate   /   "+N[m],title,saved_figure("map_"+m+"_"+layer,cap+extra,".60\\textheight"),
                label("A signed GEXF and its node and edge tables accompany this plate. The independent held value is a separate attribute. Native Gephi import verifies node identities, direction, coordinates and signed weights.")))
    for m in MOD:
        ps.append(page("Gephi discovery map   /   "+N[m],"Covariation learned from the earlier conversations",
            saved_figure(m+"_cross_wording_gephi","Native Gephi rendering of the 256 directed-association nodes and 900 discovery-ranked links. The signed training coefficients determine color and thickness. The independent cross-wording plate uses these same candidate links and node positions to show the held measurements.",".64\\textheight"),
            label("Each node is one cue–response association. Blue marks positive training covariance and rust marks negative training covariance. Node colors identify discovery communities.")))
    for name,title,cap in [
        ("registered_decisions","What each registered contrast measures","The first panel shows the Phi source advantage and the checkpoint interaction. The four-word template uses the same training normalization in all three cohorts. In the right panel every independent Phi increment must be positive to support topology-specific forecasting. Whiskers are 95% whole-group intervals. The report gives the separate exact and multiplicity-adjusted decisions."),
        ("signed_loadings_qwen","Qwen’s positive and negative loading tails","Signs use the canonical orientation of the training eigenvector. These are the four largest loading magnitudes in each tail of each mode."),
        ("signed_loadings_phi","Phi’s positive and negative loading tails","The four named positive and negative extremes identify different coordinated responses within each reproducible direction."),
        ("variance_scree","Variance concentration against a structured null","The null exchanges complete cue rows inside the schedule while keeping each row’s two wordings together. Shading spans 32 randomizations. Variance axes have nonnegative eigenvalues."),
        ("repeatability_scree","The cross-wording spectrum","The null reassigns intact wording-2 families among the same schedules. Its envelope preserves measured response patterns and marginal variability. Display shows the leading positive end of the signed spectrum."),
        ("mode_generalization","Repeatable directions on a new population","Every direction was learned on Phase 6. Within-group centering removes shared schedule means before correlating the independent wording amplitudes."),
        ("mode_ablation","What disappears after deflation?","Centered variance PCs, uncentered PCs and symmetric cross-wording modes remove different components of the observed family variation."),
        ("subspace_stability","Eigenspace agreement across cohorts","Squared cosines of principal angles are averaged within each indicated subspace. Larger values indicate greater alignment. Individual-vector interpretation becomes fragile near a degenerate eigengap."),
        ("localization","Effective support and independent repeatability","Eight directions per method and checkpoint. Lower effective support means that a smaller set of named word associations carries more squared loading energy."),
        ("replication","Historical and prospectively held-out estimates","Positive excess means that a family’s true source performs better than its three matched alternatives. The order and continuous estimands have different units."),
        ("checkpoint_factors","Separating the three checkpoint substitutions","Each mark allocates part of the Phi-minus-Qwen difference to a changed measurement or readout. The three contributions sum to the observed difference for each cohort. Intervals preserve matched quartets."),
        ("source_attribution","Where the source advantage comes from","Both terms use the same common-source prediction within a quartet. Positive values represent correct-source improvement or incorrect-source degradation relative to that common prediction. Changing the common source reallocates the two terms while preserving their sum."),
        ("source_pairs","What happens to correct and incorrect sources?","All twelve ordered mismatches travel with their quartet. Intervals resample whole quartets."),
        ("threshold_response","Order advantage across score thresholds","The two curves show how the hit advantage changes when the cutoff moves. Its integral over the full cosine support recovers the continuous advantage."),
        ("decomposition","An exactly additive conversation contrast","The broad forecast space is allocated first, then orthogonal predictive directions and their complement. The original source and target normalization is fixed throughout."),
        ("observer_hierarchy","Global, sparse and combined predictors","All methods use independent response words and common eligibility on the same actual conversations."),
        ("residual_benchmarks","The value of residual routing","Every residual comparator is fit against genuinely out-of-fold older-family errors. Positive values favor the new structured residual."),
        ("network_stability","Independent stability with and without shared endpoints","Profile correlations use many related coordinates and remain descriptive. The separate four-word aggregate permutes intact families."),
        ("identification","Identity against the number of candidates","Signed order, hidden order and single-history recognition disclose different information to the observer."),
        ("slope_forecasts","Forecasting changes at a new perturbation intensity","Only initial source-wording responses enter a forecast. Independent families fit and test the relation. A positive gain indicates lower squared error than predicting a zero slope. The full result tables also give absolute magnitude error and signed direction."),
        ("response_curves","Does a measured association recover with delay?","Curves measure a finite response to actual inserted neutral exchanges. Complete family counts and independent-wording repeatability appear in the report."),
        ("vocabulary_transfer","Transfer to independently selected words","The old expressive geometry, the development-fitted map and a newly estimated vocabulary network are evaluated separately."),
        ("case_predictions","Correctly and incorrectly aligned examples","The first case was selected before measurement. Best and worst refer to a whole-vector score. A single plotted coordinate can behave differently from its whole vector.")]:
        ps.append(page("Quantitative plate",title,saved_figure(name,cap,".62\\textheight")))
    ps.extend(example_pages())
    return ps

if __name__=="__main__":
    REP.mkdir(parents=True,exist_ok=True)
    report=scientific_report()+evidence_pages()+example_pages(False)+verification_pages()+bibliography()
    atlas_pages=atlas()
    count={"report":render("Phase_9_Experimental_Report",report),"atlas":render("Phase_9_Network_Atlas",atlas_pages)}
    (OUT/"document_structure.json").write_text(json.dumps(count,indent=2)+"\n")
    print("Designed pages",count)
