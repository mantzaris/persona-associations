"""Build the internal experimental report and network atlas from released scientific results."""
import csv
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/ada_associations_v8";REP=ROOT/"report/phase8"
def read(name):return json.loads((OUT/(name+".json")).read_text())
def tab(name):
    with (OUT/"tables"/(name+".csv")).open() as h:return list(csv.DictReader(h))
def esc(v):
    s=str(v)
    mapping={"&":r"\&","%":r"\%","_":r"\_","#":r"\#","$":r"\$","{":r"\{","}":r"\}","→":r"$\to$","Δ":r"$\Delta$","√":r"$\sqrt{\vphantom P}$","−":"-","≈":r"$\approx$","×":r"$\times$","ᵀ":r"$^{\mathsf T}$","–":"--","—":"---","≤":r"$\le$","≥":r"$\ge$"," ":" "," ":" ","’":"'"}
    # Preserve the scope of the radical in printed probability-change units.
    mapping.update({"β":r"$\beta$","Δβ":r"$\Delta\beta$","Δ√P":r"$\Delta\sqrt{P}$","√P":r"$\sqrt{P}$","ΔP":r"$\Delta P$"})
    value=re.sub(r"Δ√P|√P|ΔP|Δβ|.",lambda token:mapping.get(token[0],token[0]),s,flags=re.DOTALL)
    return re.sub(r"[\u3400-\u9fff\uff01-\uff60]+",lambda token:r"\begin{CJK*}{UTF8}{gbsn}"+token[0]+r"\end{CJK*}",value)
def number(v,n=3):
    if v is None or v=="":return "n/a"
    return f"{float(v):.{n}f}"
def pct(v):return f"{100*float(v):.1f}%"
def prob(v):return f"{float(v):.3g}"
def ci(v,percentage=False):
    fm=pct if percentage else number
    return fm(v["mean"])+" ["+fm(v["lo"])+", "+fm(v["hi"])+"]"
def grid(headers,rows,small=False):
    font=r"\footnotesize" if small else r"\small"
    line=lambda r:" & ".join(esc(v) for v in r)+r" \\"
    # Flexible first column wraps method and condition labels; numeric columns use natural widths.
    return "\n".join([r"\begingroup"+font,r"\begin{tabularx}{\linewidth}{@{}L"+"r"*(len(headers)-1)+r"@{}}",r"\toprule",line(headers),r"\midrule",*[line(r) for r in rows],r"\bottomrule\end{tabularx}\endgroup\par"])
def h(v):return r"\subhead{"+esc(v)+"}"
def para(v):return esc(v)+"\n"
def label(v):return r"\captionline{"+esc(v)+"}"
def page(k,title,*content):
    return "\n".join([r"\eyebrow{"+esc(k)+"}",r"\pagetitle{"+esc(title)+"}",*content])
def plate(file,height=".48\\textheight"):return r"\plate{"+file+"}{"+height+"}"
def entry(k,s):return r"\answer{"+esc(k)+"}{"+esc(s)+"}"
def link(title,url):return r"\href{\detokenize{"+url+"}}{"+esc(title)+"}"
def source(p):return p.read_text()
def render(name,pages):
    tex=REP/(name+".tex")
    tex.write_text(r"\input{style.tex}"+"\n"+r"\hypersetup{pdftitle={"+esc(name.replace("_"," "))+r"}}"+"\n"+r"\begin{document}"+"\n"+("\n"+r"\breakpage"+"\n").join(pages)+"\n"+r"\end{document}"+"\n")
    env={**os.environ,"SOURCE_DATE_EPOCH":"1797292800","FORCE_SOURCE_DATE":"1","TZ":"UTC"}
    work=ROOT/".local/phase8/latex"/name;work.mkdir(parents=True,exist_ok=True)
    for _ in range(2):
        job=subprocess.run(["pdflatex","-halt-on-error","-interaction=nonstopmode","-output-directory",str(work),tex.name],
            cwd=REP,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
        if job.returncode:raise RuntimeError(job.stdout[-2600:])
    (REP/(name+".pdf")).write_bytes((work/(name+".pdf")).read_bytes())
def data():
    keys=("primary","independent","design","opening","development","historical_replay","coupling","aggregate","representations",
        "calibration","inventory","geometry_historical","geometry_fresh","secondary_historical","secondary_fresh",
        "diagnostics_historical","diagnostics_fresh","evidence_fresh","evidence_historical","examples_fresh","examples_historical","synthesis","template_fresh","template_historical","sampled_forecast","conditions_fresh","conditions_historical","support_cost_fresh","support_cost_historical","alignment_control_fresh","alignment_control_historical","panel_details_fresh","panel_details_historical")
    return {k:read(k) for k in keys}
MOD=("qwen","phi");N={"qwen":"Qwen","phi":"Phi"}
def by(d,k,m):return d[k]["models"][m]
def row(rs,m,field,value):return next(v for v in rs if v["model"]==m and v[field]==value)
def confirm(d):
    arr=[]
    for r in d["primary"]["decisions"]:
        m=r["model"];o=by(d,"primary",m)["natural"]
        val=pct(o["matched"]["top1"]["mean"]) if r["hypothesis"]=="H1" else number(o["h2"]["null"]["effect"]["mean"])+" / "+number(o["h2"]["global_model"]["effect"]["mean"])
        arr.append([N[m]+" "+r["hypothesis"],r["inference_blocks"],val,prob(r["p"]),prob(r["holm"]),"Supported" if r["supported"] else "Not supported"])
    return grid(["Decision","Blocks","Effect","Raw p","Holm p","Decision"],arr,True)
def names_yes(d):
    hits=[N[r["model"]]+" "+r["hypothesis"] for r in d["primary"]["decisions"] if r["supported"]]
    return ", ".join(hits) if hits else "None of the four decisions"

def report(d):
    doc=[];known=d["historical_replay"]["models"];graph=d["coupling"]["models"];agg=d["aggregate"]["models"]
    plan=d["design"];protocol=d["opening"]["local"];sel=tab("self_retraining");pr=tab("projection_historical")
    pop=tab("population_geometry");new=tab("competitors_fresh");cross=tab("alignment_fresh")
    dtag="Internal experimental report  /  15 December 2026 registration"
    doc.append(page(dtag,"Do word associations change together?",
        para("A word-association network records which word a model might produce after a cue. We instead treated each directed association as a variable and asked which variables respond together when the same conversation is reordered. We tested two checkpoints, two independently written conversations per family, and anonymous queries in which every observed word differs from every target word."),
        h("Prospective findings"),confirm(d),
        label("H1 effect is four-way family identification accuracy. H2 effects are graph-minus-randomized and graph-minus-global predictive cosines. The H2 test concerns independent quartet wins. Practical thresholds and minimum counts also apply."),
        h("Historical findings that motivated the test"),
        para(f"Among pairs with disjoint endpoint sets in the 256-node historical panel, the coupling profiles correlated {graph['qwen']['nuisance']['raw']['disjoint_correlation']:.2f} on Qwen and {graph['phi']['nuisance']['raw']['disjoint_correlation']:.2f} on Phi between discovery and evaluation. Across the two models, none of 96 individual link-by-adjustment tests survived Holm correction within schedule. An aggregate template replicated on both models after adjustment. The fixed-graph family-matching and topology comparisons above directly test whether such aggregate structure carries useful case-specific information."),
        h("Independent full-network check"),para("A separate exploratory test used all 32 newly assigned full-network families. After controlling global output, marginal, self-association and text effects, the historical four-distinct-word pattern recurred on Phi (Holm p = "+prob(by(d,"template_fresh","phi")["joint"]["adjusted_four"])+"). Qwen’s corresponding Holm p was "+prob(by(d,"template_fresh","qwen")["joint"]["adjusted_four"])+". Neither checkpoint identified an individually validated association pair in the 96-test family."),
        h("Scope"),para(f"The sealed historical releases contain 192 Phase 6 families and 260 assigned Phase 7 families. The new study assigned {plan['n']} previously unused families in {plan['n']//4} matched quartets. This report concerns behavioral word probabilities from two instruction-tuned checkpoints. The companion atlas includes the actual diagrams, conversations, sparse contributions and independent wordings.")))
    doc.append(page("Motivation and historical replication","Why the earlier results needed explanation",
        para("The original proposal illustrated contextual changes in concrete word associations. Phase 7 reached beyond a shared vocabulary subset by fitting populations of words and predicting changes between disjoint concept sets. Its neutral populations retained fewer order decisions than several simpler representations."),
        grid(["Phase 7 task and representation","Qwen","Phi"],[[label_,pct(known["qwen"]["metrics"][k]["mean"]),pct(known["phi"]["metrics"][k]["mean"])] for k,label_ in
            (("population_all","Disjoint, learned populations"),("matched_all","Disjoint, randomized populations"),("conventional_all","Disjoint, word ridge"),
             ("population_nonself","Disjoint, mask self after population fit"),("conventional_nonself","Disjoint, mask self after ridge fit"),("full_sqrt","Same-cue full square"),("pca","Same-cue 64 PCA"),("random_projection","Same-cue 64 random projection"),("co_dc","Same-cue 64 population coordinates"))]),
        para("The replay rebuilt the PCA and random projection, applied the historical trained observers, and independently contracted the disjoint predictions from compact measured probabilities. Phase 7 averaged 16 dependent views per family for its disjoint decision. The new primary task permits exactly one."),
        grid(["Additional archived quantity","Qwen","Phi"],[["Mean edges for 90% perturbation energy",*[number(known[m]["ninety_percent_edges"],1) for m in MOD]],
            ["Individual-edge covariance allocation",*[pct(by(d,"inventory",m)["fraction_individual_edge_residual"]) for m in MOD]],
            ["Direct cross-model order transfer",*[pct(known[m]["transfer"]["raw_sqrt"]["mean"]) for m in MOD]],
            ["Paired rank-eight transfer",*[pct(known[m]["transfer"]["word_ridge_rank8"]["mean"]) for m in MOD]]]),
        para("The concentration result uses the Phase 6 evaluation panel. The attribution uses the Phase 7 independent families, absolute probability changes and the original five-factor decomposition. Their numerators, family sets and units differ.")))
    doc.append(page("Focused literature review","Where the scientific contribution begins",
        h("Word associations and context"),para("Human free-association norms describe directed elicited responses. Context-sensitive conceptual features and sequential response priming are established in human experiments. The Small World of Words and LLM World of Words projects supply first-order precedents. Siew compared human and model association structure, while Schiekiera and colleagues compared behavioral and hidden-state semantic geometry. This experiment changes only the arrangement of the six original exchanges, measures each cue separately and repeats the intervention with independently worded material."),
        h("Link communities and edge cofluctuation"),para("Ahn, Bagrow and Lehmann already applied link communities to a word-association network. Evans and Lambiotte related link partitions to line graphs. Faskowitz and colleagues studied functional connectivity among brain edges. Esfahlani and colleagues examined the role of high-amplitude cofluctuations. Novelli and Razi showed that lower-order statistics can explain ostensibly higher-order edge structure. Finn and colleagues used functional connectivity to identify individuals. These papers motivate a design-matched identification test and statistical controls for global changes in certainty and response mass."),
        h("Transfer of methods"),para("Signed community models and multilayer descriptions preserve distinct relation types. Thresholding, factor adjustment, stability selection and stepdown inference address noisy high-dimensional covariance. Johnson–Lindenstrauss embeddings, hyperplane hashing, CCA, Procrustes alignment and reduced-rank regression predict which aspects of geometry could survive a change in coordinates. The assumptions of positive-semidefinite covariance methods and biological response models do not automatically hold for a symmetric cross-wording statistic."),
        h("Search boundary"),para("Across the focused queries recorded on 15 December 2026 we located no primary study combining controlled order changes, independent wording replication, disjoint association endpoints and anonymous conversation-family retrieval in LLMs. The literature establishes the edge-centric abstraction, first-order word association and representation alignment. Our empirical contribution is their particular controlled comparison and its limits."),
        label("Publisher-deposited metadata, query terms and study-specific relevance notes are retained in data/phase8/literature.json and REVIEW.md. Primary references appear at the end.")))
    doc.append(r"\input{theory.tex}")
    doc.append(page("Measurement and historical design","What one observation contains",
        para("A family has two topics, three source observations per topic and two independent rewrites of those same six observations. The reordered middle four exchanges encode AB or BA. Their first and last exchanges, subsequent eight neutral exchanges and factual prompt are identical within each comparison. After the factual answer, each cue gets its own branch from that conversation. Candidate word events include native termination in four case/leading-space variants. Probability outside those events is retained."),
        grid(["Instrument property","Phase 6","Phase 7","Phase 8"],[["Assigned historical or prospective families","192","260",plan["n"]],["Named targets per core cue","80","64","32 or 64"],["Core cue count","64","64","32 or 64"],["Common named square","64 × 64","64 × 64","Fixed S and T"],["Rewrites × orders","2 × 2","2 × 2","2 × 2"],["Phase 8 interpretation","Discovery","Historical held-out","Prospective"]]),
        para("Within the historical archive, index modulo 16 aliases several design variables. New quartets independently cross author, factual anchor, bookend order and one of four neutral suffixes. The ordered pair of topic categories is fixed within a quartet. Exact topic labels are new. One repeated exchange identified before evaluation was rewritten by its original LLM author and passed the repeat audit. Three mechanical format transcriptions were retained and documented."),
        para("Two outcome-blind LLM reviewers rated fidelity and topical relations. Both passed the prespecified fidelity calibration. The Qwen-designated reviewer achieved 0.50 specificity on relation controls and failed that calibration. One retained answer in V333 repeats a Chinese scientific-name label. It illustrates a defect the automated screen can miss. Reviewer labels describe the materials and never select eligible outcomes. The factual answer and native termination provide the primary eligibility criterion."),
        h("Numerical and sampling safeguards"),para("FP32 subject inference ran on the external RTX 5000 Ada at PCI 00000000:2f:00.0 with TF32 disabled, under one exclusive hardware lock. Fitting, graph calculations, permutation testing, bootstrap intervals and synthetic experiments used CUDA. Eight pilot families formed the development lane. V000 supplied the independent packing and full-prefix teacher-forcing checks. Inference used one subject at a time.")))
    doc.extend(network_pages(d))
    doc.extend(experiment_pages(d))
    doc.extend(decision_details(d))
    doc.extend(extended_evidence(d))
    doc.extend(condition_page(d))
    doc.append(support_cost_page(d))
    doc.extend(assessment_pages(d))
    doc.extend(reference_pages())
    return doc

if __name__=="__main__":
    from phase8_report_sections import network_pages,experiment_pages,assessment_pages,reference_pages,extended_evidence,condition_page,decision_details,support_cost_page
    from phase8_atlas import atlas
    values=data()
    render("Phase_8_Experimental_Report",report(values))
    render("Phase_8_Network_Atlas",atlas(values))
