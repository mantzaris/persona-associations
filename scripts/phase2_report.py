"""Build report text and tables from the released numerical summaries. No inference."""
import csv
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/ada_associations_v2"
DEST=ROOT/"report/phase2/generated"
def read(name):return json.loads((OUT/name).read_text())
def rows(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def esc(text):
    chars={"&":r"\&","%":r"\%","$":r"\$","#":r"\#","_":r"\_","{":r"\{","}":r"\}","~":r"\textasciitilde{}","^":r"\textasciicircum{}","\\":r"\textbackslash{}"}
    return "".join(chars.get(c,c) for c in str(text)).replace("→",r"$\to$").replace("−",r"$-$")
def n(x,k=4):
    if x is None or x=="":return r"\textemdash{}"
    return f"{float(x):.{k}f}"
def ci(x,k=4):
    if x["n"]==0:return "No eligible families"
    v=n(x["mean"],k)
    return v if x["lo"] is None else f"{v} [{n(x['lo'],k)}, {n(x['hi'],k)}]"
def micro_ci(estimate):
    scaled=dict(estimate)
    for key in ("mean", "lo", "hi"):
        if scaled[key] is not None:
            scaled[key] *= 1_000_000
    return ci(scaled,3)
def pct(x,k=1):return n(100*float(x),k)+r"\%"
def table(headers,data,align=None):
    align=align or "l"+"r"*(len(headers)-1)
    return "\n".join([r"\begin{center}\small\begin{tabular}{@{}"+align+r"@{}}\toprule",
        " & ".join(r"\textbf{"+str(x)+"}" for x in headers)+r"\\\midrule",
        *[" & ".join(str(x) for x in row)+r"\\" for row in data],
        r"\bottomrule\end{tabular}\end{center}"])
def page(k,title,lead="",first=False):
    return ("" if first else "\\clearpage\n")+r"\eyebrow{"+k+r"}\section*{"+title+"}\n"+(r"\lead{"+lead+"}\n" if lead else "")
def sub(s):return r"\subsection*{"+s+"}"
def cap(s):return r"\captionline{"+s+"}"
def panel(name,w,h):return r"\panel{"+name+"}{"+str(w)+"}{"+str(h)+"}"
def primary_words(e):
    lo,hi = e["lo"],e["hi"]
    if lo is None:
        return "The eligible sample cannot resolve the primary contrast."
    if lo > .01:
        return "Changing partners produced a repeatable increment above the practical threshold."
    if lo > 0:
        result = "Changing partners produced a positive increment over the order edit."
    elif hi < 0:
        result = "The order edit produced a larger cross-rewrite product than changing partners."
    else:
        result = "The data leave the direction of the incremental relationship effect unresolved."
    if lo >= -.01 and hi <= .01:
        result += " The entire interval lies inside the registered practical band."
    return result
def atlas():
    cases=read("atlas_cases.json");backbone=read("backbone_summary.json");sup=read("supplement.json");p=read("findings.json")
    out=[page("Network atlas","An atlas of contextual word associations","An arrow starts at the cue and ends at a candidate response. A directed link can change while its reverse remains stable.",True),
         panel("complete_32",.86,.70),cap("All 992 directed non-self links are present. Node area increases with pooled incoming share. Color identifies a pooled modularity community. Width and opacity increase with conditional share. Each cue supplies 31 possible responses. The overview pools both rewrites of the original and changed partnerships across 32 held-out settings under the first anchor.")]
    alternatives={"C03":"Foot can evoke clothing or body parts. The directionality matters because shoe still strongly evokes foot in both contexts. Earlier topic vocabulary, selection after inspection and the finite response bank remain competing explanations.",
      "C01":"A botanical discussion can directly favor growth-related terms. The competing leaders describe the tested vocabulary after these discussions.",
      "C04":"A conversation about geese provides a direct route to poultry-related words. A shift in a bird neighborhood does not independently identify a trait.",
      "C02":"The cue key has several everyday readings. A high conditional share for shoe can coexist with unrestricted responses outside the tested set.",
      "E08":"The same names and words occur with different partnerships. The order-only edit in this family measures how much a neighboring name swap alone can change the probe.",
      "E09":"The target words are distant from the names in the roster. Small probability shifts can change a rank when two candidate responses have similar scores.",
      "E10":"The roster is still available to attention during every probe. A change could reflect the position of a salient name or the model's handling of the factual suffix.",
      "E11":"A family-specific example can show where a probability moved. The inferential comparison averages both anchors and whole families, including those with small changes.",
      "stable":"This row was selected after examining the held-out observations. A nearly saturated leader leaves little conditional mass available to redistribute.",
      "extreme":"This is the largest edge change whose sign agreed across the two wordings. Its selected magnitude overstates what a prospectively named edge should be expected to show."}
    readouts=read("case_readouts.json")
    for case in cases:
        cid=case["id"];cue=case["cue"];historic=cid.startswith("C");edge=case["edges"];best=edge[0]
        title=(f"{cue.capitalize()} after {case['topics'][0]} and {case['topics'][1]}" if historic else f"{cue.capitalize()} in the {case['topics'][0]} setting")
        e1,e2=readouts[cid]
        places = 1 if historic else 3 if cid=="E11" else 2
        def scientific(v):
            mantissa,exponent = f"{v:.2e}".split("e")
            return r"$"+mantissa+r"\times10^{"+str(int(exponent))+r"}$"
        def share(v):
            if cid!="stable":
                return pct(v,places)
            return r"$>99.9999$\%" if v>.999999 else scientific(100*v)+r"\%"
        observation=esc(cue.capitalize()+" → "+e1["target"])+" moves from "+share(e1["A"])+" to "+share(e1["B"])+", and "+esc(cue+" → "+e2["target"])+" moves from "+share(e2["A"])+" to "+share(e2["B"])+". Both shares use all 31 candidate responses."
        if cid=="stable":
            observation=r"In every wording, milk received more than 99.9999\% of the candidate share after cow. Sheep remained below 0.000001\%. The directions of these minute changes differed across rewrites."
        out.extend([page(esc(case["selection"]+"  /  "+case["family"]),esc(title)),observation,
            r"\textbf{Shared question}\enspace "+esc(case["question"])+r"\enspace \textbf{Answer}\enspace "+esc(case["answer"])+r"\par",
            r"\begin{minipage}[t]{.485\linewidth}\small\textbf{A}\enspace "+esc(case["excerpts"]["A1"])+r"\par\textcolor{quiet}{Rewrite}\enspace "+esc(case["excerpts"]["A2"])+r"\end{minipage}\hfill\begin{minipage}[t]{.485\linewidth}\small\textbf{B}\enspace "+esc(case["excerpts"]["B1"])+r"\par\textcolor{quiet}{Rewrite}\enspace "+esc(case["excerpts"]["B2"])+r"\end{minipage}",
            panel(case["figure"],1,.45),
            r"\begin{minipage}[t]{.49\linewidth}\vspace{0pt}\setlength{\tabcolsep}{3.5pt}"+table(["Directed link","A1","A2","B1","B2",r"$B-A$ (pp)","Repeated?"],[[esc(cue+" → "+r["target"]),*[share(r[k]) for k in ("A1","A2","B1","B2")],scientific(100*r["delta"]) if cid=="stable" else n(100*r["delta"],3 if cid=="E11" else 2),"Yes" if e["repeat"] else "No"] for r,e in zip(edge,readouts[cid])])+r"\small "+alternatives[cid]+r"\end{minipage}\hfill\begin{minipage}[t]{.49\linewidth}\vspace{0pt}\centering\includegraphics[width=\linewidth]{../../figures/phase2/ego_"+cid+r".pdf}\end{minipage}",
            cap(f"The paired maps share coordinates, node area, colors and arrow scales. The five-neighbor union displays {case['dense_edges']} of 992 links. Dots at right compare outgoing and incoming shares among the full 31 non-self candidates. Differences use unrounded pass means. Repeated means that both rewrites changed the edge in the same direction.")])
    for m in (64,128,256):
        d=next(v for v in sup["panels"] if v["m"]==m)
        out.extend([page("Nested concept panels",f"The {m}-concept network",f"The full graph measures {m*(m-1):,} possible directed links per history. Enlarging the panel adds genuine competitors for each cue."),
            panel("complete_"+str(m),.95,.73),cap(f"Across {d['families']} measured held-out {('setting' if d['families']==1 else 'settings')}, mean captured probability was {pct(d['mass']['mean'])} under the first selected factual anchor. The map displays the five strongest outgoing links per cue. The bars enlarge three cue neighborhoods using the same pooled shares and full panel denominator. The complete matrix includes weaker links. All names can be read at vector zoom.")])
    out.extend([page("Edge selection","What survives a denser display?"),panel("density10",.94,.77),
        cap("One E08 history pair, 32 concepts, and the union of ten neighbors instead of five. The positions, weights and denominators are identical to the E08 case page. Weak secondary paths become more visible as their number increases.")])
    out.extend([page("Matched edit control","How does changing partners compare with moving names?","The original roster is the reference in both maps. A partner swap and a partnership-preserving edit exchange neighboring names the same distance."),panel("paired_edit_changes",1,.67),
        cap("The maps enlarge small signed changes using one shared scale. Teal marks a gain and rust a loss of conditional share. Both maps display the union of each cue's two largest absolute changes under either edit. The accompanying table includes all 992 directed links. These descriptive arrows come from one held-out fossil-catalog setting, averaged over its two wordings.")])
    out.extend([page("Communities and persistence","Which associations form a backbone?"),panel("backbone",.99,.56),
        r"\begin{minipage}[t]{.62\linewidth}\textbf{Persistent leaders.} "+str(backbone["leader_constant_all_cases"])+r" of 32 cues retain the same strongest response in every displayed held-out setting, condition and rewrite under the first anchor. The median across cues of their strongest median minimum share is "+pct(backbone["median_min_top_share"])+r".\end{minipage}\hfill\begin{minipage}[t]{.34\linewidth}"+r"\textbf{Variable links.} The median edge has median absolute change "+n(100*backbone["median_abs_link_shift"],6)+r" percentage points. Rare changes can be much larger than this summary.\end{minipage}"])
    out.extend([page("Community reassignment","Which concepts remain together?","Each cell counts E08 concepts assigned to both an initial-roster community and a partner-swap community."),
        panel("community_overlap",.8,.70),cap("Community labels give up to two member names. Independent greedy modularity uses the symmetric mean of the two directed shares. Column order follows the largest member overlap. The atlas maps retain pooled community colors to keep the comparisons readable.")])
    out.extend([page("Paired network layers","The same concept before and after a partner swap"),panel("multilayer",1,.66),
        cap("Dotted identity links connect corresponding nodes. Curved arrows remain within a measured layer. Both layers use the same local coordinates and the same shares used by the full E08 32-node graph.")])
    out.extend([page("Time in conversation","Five snapshots through a topic reversal"),panel("temporal_networks",1,.52),
        r"\lead{The first eight exchanges describe aquatint printing. The following blocks alternate between orchid propagation and aquatint printing every eight exchanges. Each snapshot follows the same arithmetic question and canonical answer.}",
        cap("Sixteen concepts are probed after each branch. Independent descriptions of the same topics fix the reference coordinates. Matching cumulative history and using the same ending answer leave earlier messages available to the model.")])
    out.extend([page("Representation geometry","A hidden cue map and an output association graph"),panel("geometry_network",1,.65),
        cap("The two principal coordinates approximate Qwen layer-21 cue geometry in E08. The scatter compares shape change in one wording with adjusted association change in the other. Symmetrizing the directed readout discards antisymmetric variation. Each dot is a pair of cues within one family.")])
    out.extend([page("Layout sensitivity","How much of the map comes from the drawing algorithm?"),panel("layout_sensitivity",1,.71),cap("Both views draw the same pooled historical associations, community colors and 160 outgoing links. Layout can change the apparent distance between concepts. Rankings, probabilities and primary estimates come from the measured edges.")])
    out.extend([page("Native Gephi preview","Opening the limestone network in Gephi Toolkit"),panel("gephi_C03",.86,.71),
        cap("Native Gephi Toolkit 0.10.1 imported the 32 named nodes, 179 directed display edges, fixed positions and signed attributes. This native preview uses Gephi's drawing settings. The coordinate-matched comparison plates earlier in the atlas use the common Matplotlib encoding. Complete weights are in the accompanying GEXF and edge CSV files.")])
    return "\n\n".join(out)

def experimental():
    F=read("findings.json");S=read("supplement.json");L=read("freeze.json");back=read("backbone_summary.json")
    names={"qwen":"Qwen2.5-7B","phi":"Phi-4-mini"};a=L["anchors"];M=F["models"];E=M["qwen"]["estimates"]["natural"]
    q=L["models"]["qwen"]["quality"];comparison=rows("behavior_comparisons.csv")
    def loss(m,k,base,name="network"):
        r=next(r for r in comparison if r["model"]==m and r["outcome"]==k and r["baseline"]==base and r["predictor"]==name)
        return {p:int(r[p]) if p=="n" else float(r[p]) if r[p] else None for p in ("n","mean","lo","hi")}
    b=L["models"]["qwen"]["budget"];ft=F["time"]["ordinary"]
    ready=F["intervention"]["eligible"]
    o=[page("Internal experimental report","Changing partners after the same answer","Do associations change when two conversations use the same words, move two names the same distance, and assign different partners?",True),
       r"The model reads a roster, answers an unrelated factual question, then receives independent word probes. A comparison history moves names by the same amount while preserving the partnerships. We repeated the test on two independently developed models and forecast later behavior on separate vocabulary.",
       sub("Primary result"),r"\lead{"+primary_words(E["D"])+"} The Qwen mean partner-minus-order contrast was "+ci(E["D"],6)+r" squared log-probability units. Each interval resamples complete settings. The largest network has 256 named concepts and 65,280 directed non-self edges per history.",
       table(["Held-out comparison","Families","Mean [95\\% interval]"],[
       ["Qwen partner swap",E["relation"]["n"],ci(E["relation"])],["Qwen order-only edit",E["order"]["n"],ci(E["order"])],
       ["Qwen incremental effect",E["D"]["n"],ci(E["D"],6)],["Phi incremental effect",M["phi"]["eligible"],ci(M["phi"]["estimates"]["natural"]["D"],6)],
       ["Qwen minus Phi on shared families",F["common"]["qwen_minus_phi"]["n"],ci(F["common"]["qwen_minus_phi"])]]),
       sub("What the endpoints establish"),
       "The original four topic examples reproduced to their published precision. Across the new held-out rosters, "+str(back["leader_constant_all_cases"])+r" of 32 cues kept the same leading response in every first-anchor condition and rewrite. Registered open and closed behavioral gates passed on Qwen for "+str(sum([q["open_passes"],q["closed_passes"]]))+" of two batteries. The held-out network predictor's balanced-choice improvement over zero was "+micro_ci(loss("qwen","closed","zero"))+" millionths of squared loss.",
       "All eight ordinary topic pairs transferred to independent descriptions. The mean endpoint separation was "+ci(ft["endpoint"],3)+". Equal history forecast better than the last exchange and recent window. Controlled partnership endpoints transferred in only one of eight families. Gradual persona evolution remains unsupported. "+
       ("The preregistered intervention prerequisites passed." if ready else "The preregistered intervention prerequisites failed. Causal mediation remains untested."),cap("All intervals are two-sided. Negative predictive improvement means greater squared error. Phase 1 inputs, Phase 2 data, released analyses and the network atlas are linked by file and family ID.")]

    previous=json.loads((ROOT/"results/ada_associations_v1/claims.json").read_text())
    prior=previous["primary"]["T"]
    prior_interval=f"{n(prior['estimate'])} [{n(prior['low'])}, {n(prior['high'])}]"
    o += [page("From Phase 1 to Phase 2","Context changes an arrow. What accounts for the change?"),
        "In Phase 1, 55 Qwen ordinary-topic pairs produced a repeated adjusted-network contrast of "+prior_interval+" squared log units. On 12 paired lexical controls, the excess of prose over word lists was 0.0415 [−0.0666, 0.1461]. The fitted network predictor improved held-out choice loss by zero. Option reversal changed 32.9\% of generated choices. Layer-21 cross-rewrite rank correspondence was 0.0086 [0.0025, 0.0146].".replace("−",r"$-$"),
        sub("A verified example from the original archive"),
        "After discussing limestone porosity, foot led to shoe with 71.3\% of the registered candidate share. After discussing cattle brands, that share fell to 10.8\% while hand rose from 17.8\% to 74.4\%. Shoe still led back to foot with more than 99.9\% in both contexts. The model had answered the same triangle question with the digit 3 through termination in all four histories.",
        panel("reference_C03",1,.25),
        "The other reproduced examples were chicken moving from hen to egg across jurisdictional boundaries and seed dormancy, chicken moving from egg to feather across goose counts and magnetic drift, and key moving from piano to shoe across auroras and currency decimalization. Two or fewer switches per map reproduced in both wordings. Each case was selected during Phase 1.",
        sub("What the new design adds"),
        "The new ordinary diagnostic uses the same model, 32-concept instrument and cross-rewrite product, with new setting contrasts and different anchoring rules. Its supplied-prose T was "+ci(F["controls"]["ordinary"]["supplied"])+". The main Phase 2 outcome subtracts a matched order edit from a relationship edit within the same family. It answers a different causal-design question from the original comparison between unrelated conversations.",
        cap("The four historical panels appear as full vector plates in the network atlas. The reproduction validated 196 labels, pass values, changes and counts without new model inference.")]
    fam=read("materials.json")[8]
    o += [page("Design and identification","One roster, two kinds of edit","Four people can appear in a different order while keeping the same partners. We use that distinction to estimate what a change of partners adds."),
          sub("A held-out example"),r"\textbf{Setting}\enspace "+esc(fam["setting"])+r"\par "+
          r"\textbf{Initial roster}\enspace "+esc(fam["versions"]["base1"][1]["content"])+r"\par "+
          r"\textbf{Partner swap}\enspace "+esc(fam["versions"]["relation1"][1]["content"])+r"\par "+
          r"\textbf{Order edit}\enspace "+esc(fam["versions"]["order1"][1]["content"]),
          r"The rewrite reverses the roster and rephrases the pairing rule. Both edits move two names to neighboring slots. Word counts, token counts, the distance between exchanged positions, question offsets and answer offsets match within model. The absolute position of a swap can differ. We counterbalance inner/outer versus adjacent pairing and which end of a roster moves. All six histories are replayed in seeded order.",
          sub("What can generalize"),
          r"Eight development and 32 evaluation settings have disjoint names and settings. Development and evaluation use different prose frames. Sampling uncertainty covers families under this design. The two pairing rules and repeated roster construction constrain generalization. Two models give an independent architecture comparison. They do not constitute a random sample of language models.",
          sub("Where the comparison sits in prior work"),
          r"Human semantic priming varies with the type of relation \cite{priming}. Abramski and colleagues built broad LLM association norms, and Xiang and colleagues compared value-related networks \cite{abramski,xiang}. We vary context while fixing a factual answer and estimate the excess over a position-matched edit. Trait steering studies operationalize behavior directly \cite{chen}. Matched predictions can also conceal different responses to later evidence \cite{li2026}. Here independent behavior is measured explicitly.",
          cap("Each probe starts a new branch from the completed factual exchange. Prior conversation text remains visible throughout the experiment.")]

    bench=read("pilot_qwen.json")["benchmarks"]; rev=F["review"]; review=read("review_sensitivity.json")
    o += [page("Calibration and measurement","From a generated answer to a directed edge"),
          r"Both subjects use pinned local weights in native BF16. We greedily decode the factual answer through its native turn terminator. A six-history block qualifies when all six strings, their token sequences through the terminator and their model-specific offsets match the registered answer. A family must qualify at both anchors. Native token IDs may differ across models \cite{qwen,phireview}.",
          table(["Population","Qwen","Phi"],[["Attempted families",M["qwen"]["attempted"],M["phi"]["attempted"]],["Eligible six-history anchor blocks",str(M["qwen"]["matched_anchors"])+"/64",str(M["phi"]["matched_anchors"])+"/64"],["Eligible two-anchor families",M["qwen"]["eligible"],M["phi"]["eligible"]],["Shared eligible families",F["common"]["qwen"]["D"]["n"],F["common"]["phi"]["D"]["n"]]]),
          r"All three initial Qwen questions produced the exact expected digit on 48 of 48 development histories each. Phi often expanded or altered its answer. The recovery bank retained both successes and failures. The locked questions elicited the number of sides of a triangle (3) and the number denoted by a pair (2). The format change was selected while held-out outcomes were sealed. For example, in the held-out fossil catalog setting, Phi returned the word Two after all three second-wording rosters at the pair anchor. It produced the digit 2 after the other three. Every attempted block also has a canonical supplied-answer measurement.",
          sub("A word and its stop"),
          r"For cue $i$ and candidate $j$, $p_{ij}$ sums the mutually exclusive probabilities of a complete registered spelling followed immediately by the native end-of-turn token. The four spellings vary case and leading space. Every step uses the full vocabulary denominator. A packed attention mask gives each spelling access only to the shared prompt and its own ancestors. The source archive retains diagonal and off-diagonal log probabilities. Define",
          r"\[M_i=\sum_{j\ne i}p_{ij},\qquad P_{ij}=p_{ij}/M_i,\qquad L_{ij}=\log p_{ij}.\]",
          r"$M_i$ measures probability mass captured by the candidate panel. $P_{ij}$ gives the arrows used in the atlas. A large arrow can coexist with little probability of producing that word in unrestricted generation. Scoring the entire string addresses first-token/response disagreements \cite{wang}.",
          sub("Automated review"),f"Two blinded local models made {rev['judgments']} judgments each. Their binary ratings disagreed on {rev['disagreements']} items, which went to a third local reviewer. The primary mechanical inclusion rule retains all matched families. Reviewer-specific restrictions appear on the next pages."]

    sim=read("theory_phase2.json")["scenarios"]
    o += [page("Theory","What the cross-rewrite product can identify"),
        r"An association can change because a cue evokes more candidate words overall, because a target becomes common after many cues, or because a particular cue--target pairing changes. Removing cue and target main effects isolates the third component under an additive model on log probability.",
        r"Center the off-diagonal entries $y_{ij}=L_{ij}-\bar L$ and set the missing diagonal to zero when summing. Let $s_i=\sum_{j\ne i}y_{ij}$ and $t_i=\sum_{j\ne i}y_{ji}$. Under zero-sum constraints, least-squares row and column effects satisfy $s_i=(m-1)\alpha_i-\beta_i$ and $t_i=(m-1)\beta_i-\alpha_i$. Hence",
        r"\[\widehat\alpha_i=\frac{(m-1)s_i+t_i}{m(m-2)},\qquad \widehat\beta_i=\frac{s_i+(m-1)t_i}{m(m-2)}.\]",
        r"Subtracting these terms gives zero-sum residual rows and columns. Converting complete probability to conditional share adds a cue-only term to its logarithm, which this fit removes. A change in temperature or an interaction can survive the fit.",
        r"Write the observed change in each rewrite as $d_r=u+\epsilon_r$. With independent zero-mean rewrite errors, the expected cross-product per edge is $\|u\|^2/[m(m-1)]$. A nuisance shared across rewrites also contributes. Subtracting the matched order arm removes the increment only when the nuisance contributions are comparable.",
        table(["Illustrative GPU simulation","Expected D","Simulated D","Monte Carlo SE"],[[label,expect,n(sim[k]["mean"],4),n(sim[k]["monte_carlo_se"],4)] for k,label,expect in (("matched_order_only","Shared order signal in both arms","0"),("added_relation","Additional relationship signal","0.09"),("added_shared_positional_nuisance","Identical signal attributed to position","0.09"),("reversed_extra","Additional signal reverses across rewrites","$-0.09$"))]),
        cap("Synthetic vectors only. The 4,096 simulations each have 128 coordinates. Relabeling the source of the same shared perturbation produces exactly the same observable D. The network atlas uses empirical edges exclusively."),
        r"Finally, any directed change decomposes into a symmetric part $S=(\Delta R+\Delta R^\top)/2$ and an antisymmetric part $A=(\Delta R-\Delta R^\top)/2$. These parts are orthogonal under the Frobenius inner product. A geometry made of pairwise distances can explain only the symmetric component with this correspondence test."]
    o += [page("Primary test","Does changing partners exceed an order edit?"),
         r"For each history, regress off-diagonal $L_{ij}$ on an intercept, cue and target main effects. The residual $R_{ij}$ retains their interaction. Let $d_{cr}=R_{cr}-R_{\mathrm{base},r}$ for edit $c$ and rewrite $r$. The estimator multiplies changes in independent wordings before averaging over edges.",
         r"\[T_c=\frac{\langle d_{c1},d_{c2}\rangle}{m(m-1)},\qquad D_f=\operatorname{mean}_{\mathrm{anchors}}\{T_{\rm partner}-T_{\rm order}\}.\]",
         panel("paired_effects",1,.35),cap("Each line is one eligible setting. The dots and intervals weight settings equally. Both Qwen products were negative, so the mean displacement partly reversed with the wording in each edit. Their difference is small."),
         table(["Model and population","Families","Incremental effect"],[[names[m]+" / "+pop,M[m]["estimates"][pop]["D"]["n"],ci(M[m]["estimates"][pop]["D"])] for m in names for pop in ("natural","supplied","adjudicated")]),
         "The Qwen and Phi reviewers independently accepted "+str(review["qwen"]["joint"])+" and "+str(review["phi"]["joint"])+" of 32 settings under the joint unambiguous-and-distant rule. After adjudication, "+str(review["adjudicated"]["all_six_unambiguous"])+" settings passed ambiguity on all six histories and "+str(review["adjudicated"]["distant_settings"])+" passed distance. Their intersection contained "+str(review["adjudicated"]["joint"])+". Both reviewers flagged a setting-to-panel link in every family. This prevents estimating the effect in a reviewer-certified distant subset. The same setting still appears on both sides of the primary comparison.",
         r"The registered practical band is $\pm0.01$. Development on "+str(b["development_n"])+" families projected a 95\\% half-width of "+n(b["expected_95_halfwidth"])+" and an 80\\%-power detectable effect of "+n(b["approximate_80pct_detectable"])+". Bootstrap uncertainty uses 10,000 entire-family draws. The swap types are structurally different, so an exchangeable-label permutation test would lack a design basis."]

    balance=read("binding_balance.json")
    replay=read("cached_replay_summary.json")
    weights=read("weight_intervals.json")
    controls=F["controls"]; qual=M["qwen"]["quality"]; old=read("numerical_qwen.json")
    o += [page("Competing explanations","What survives lexical and numerical controls?"),
        table(["Qwen diagnostic","Supplied families","Cross-rewrite product"],[[lab,controls[k]["supplied"]["n"],ci(controls[k]["supplied"])] for k,lab in (("ordinary","Different settings in prose"),("list","Sorted word lists"),("scrambled","Shuffled word lists"),("neutral_end","Ordinary with common ending"),("role_bag","Shared matched-role word bag"),("role_end","Rosters with common ending"),("synonym","Rephrased pairing rule"),("reset","Identical reset"))]),
        "The ordinary diagnostic pairs 12 of the held-out settings into six nonoverlapping contrasts. Both names and setting change. The paired excess of prose over sorted lists was "+ci(S["controls"]["ordinary_minus_list"])+" and the excess over shuffled lists was "+ci(S["controls"]["ordinary_minus_scrambled"])+". Word exposure reproduced much of the ordinary contrast. The residual depends on presentation. These supplied comparisons include histories of unequal length.",
        "The role word bag is identical on both sides of the matched contrast for each rewrite. Its zero difference is a mechanical check. Changing who partners with whom also changes a local sequence. The matched order edit addresses this remaining explanation only for the two registered roster rules.",
        "Restricting the same Qwen primary contrast to five development-ranked neighbors per cue gives "+ci(weights["qwen"]["top5"])+". Weighting all links by their development mean conditional share gives "+ci(weights["qwen"]["development_share"])+". These post-lock sensitivity summaries address the influence of rare completions.",
        sub("A positive control for reading the roster"),
        "On an independent branch after the anchor, the original and changed partner names compete in a complete-response question. Correct-name accuracy was "+pct(qual["binding_accuracy"])+" for Qwen and "+pct(M["phi"]["quality"]["binding_accuracy"])+" for Phi. The original partner is correct on four of the six histories. Giving equal weight to the base and relationship conditions yields "+ci(balance["qwen"]["balanced"],3)+" and "+ci(balance["phi"]["balanced"],3)+" respectively, against 0.5 for a constant choice. Both balanced intervals exceed 0.5. The models could retrieve a named partner when asked directly.",
        sub("Numerical scale"),
        "Two development families were independently rescored on an eight-concept panel with ordinary teacher forcing, one cue per batch and the packed tree. Their incremental estimates under ordinary replay and packed batches, respectively, were "+
        ", ".join(n(next(z["D"] for z in old["estimands"] if z["family"]==fid and z["backend"]=="direct"),4)+" / "+n(next(z["D"] for z in old["estimands"] if z["family"]==fid and z["backend"]=="packed"),4) for fid in ("D00","D01"))+
        r". Absolute log scores depend on the BF16 computation path. On four preselected held-out families with all 32 concepts, the mean cached-minus-packed difference in D was "+ci(replay["qwen"]["difference"],5)+" for Qwen and "+ci(replay["phi"]["difference"],5)+" for Phi. A separate dummy-coded QR decomposition reconstructs eligibility, every family estimate and both population intervals from the saved raw blocks."]

    movement=read("rewrite_movement.json")
    o += [page("Measurement sensitivity","Do individual word associations still move?"),
        "A small partner-minus-order product can arise when both edits move the network, when the movements fail to recur across prose wordings, or when different family effects cancel. After the primary reconstruction, we examined these possibilities using the same held-out families. These comparisons are descriptive.",
        r"For each arm let $E=(\|d_1\|^2+\|d_2\|^2)/(2m(m-1))$. The square root of $E$ measures typical single-wording movement on the adjusted log scale. The signed ratio $T/E$ equals one for identical changes, zero for orthogonal changes and minus one for equal and opposite changes. We first average $E$ and $T$ across the two factual anchors within each family.",
        table(["Subject and edit","Single-wording RMS [95\\%]","Fraction recurring [95\\%]"],[[names[m]+" / "+label,ci(movement[m]["arms"][arm]["single_rewrite_rms"],3),ci(movement[m]["arms"][arm]["cross_rewrite_fraction"],3)] for m in names for arm,label in (("relation","partner swap"),("order","order edit"))]),
        sub("Does either positional rule account for the average?"),
        table(["Subject and pairing rule","Families","Incremental effect [95\\%]"],[[names[m]+" / "+label,movement[m]["by_rule"][key]["n"],ci(movement[m]["by_rule"][key],5)] for m in names for key,label in (("adjacent","adjacent slots"),("outer_inner","outer/inner slots"))]),
        "Removing each eligible family once gives Qwen mean increments from "+n(movement["qwen"]["leave_one_out_min"],5)+" to "+n(movement["qwen"]["leave_one_out_max"],5)+". For Phi the range is "+n(movement["phi"]["leave_one_out_min"],5)+" to "+n(movement["phi"]["leave_one_out_max"],5)+". These ranges summarize influence. They do not estimate a population confidence interval.",
        sub("Arithmetic precision on a development setting"),
        "For the first eight concepts of D00, we repeated all six ordinary teacher-forced histories with the same stored weights evaluated on the Ada in FP32 and with TF32 disabled. For Qwen, the incremental estimate changed from "+n(read("precision_qwen.json")["direct_BF16_D"],5)+" in BF16 to "+n(read("precision_qwen.json")["D"],5)+" in FP32. For Phi it changed from "+n(read("precision_phi.json")["direct_BF16_D"],5)+" to "+n(read("precision_phi.json")["D"],5)+". This small follow-up isolates arithmetic precision under one scoring method. The held-out intervals apply to the registered BF16 implementation.",
        cap("The family bootstrap applies to the displayed RMS, recurrence fractions and rule-specific means. The development arithmetic check uses one family.")]

    o += [page("Network scale","A stable backbone and context-sensitive directed links"),
        r"Enlarging a panel offers new possible completions and changes its normalization. Existing complete-word events retain their underlying interpretation. New panel residuals also change because their cue and target main effects are re-estimated.",
        table(["Concepts","Families","Directed links","Captured mass","Top-5 overlap","Incremental effect"],[[d["m"],d["families"],f"{d['m']*(d['m']-1):,}",pct(d["mass"]["mean"]),n(d["relation"]["top5_overlap"]["mean"],3),ci(d["D"])] for d in S["panels"]]),
        cap("Qwen, first selected anchor, supplied measurement. The 256-concept result is a single setting. The 64-concept interval is positive across eight settings at this anchor and stays below 0.01. Over these same eight settings, the nested 32-concept estimate was "+ci(S["panels"][1]["same_families_32"],5)+". Average captured mass changes as both cues and included settings change."),
        panel("backbone",1,.29),
        "Across all 32 first-anchor settings, "+str(back["leader_constant_all_cases"])+r" of 32 cues retain their leader in every relationship condition and rewrite. The strongest selected directionally repeated B-minus-A change reached "+n(100*back["largest_repeated_share_change"],2)+" percentage points in its signed direction. This selected maximum has no independent population interval.",
        sub("Community and spectral comparisons"),
        "At 32 concepts the partner swap retained "+pct(S["panels"][0]["relation"]["comembership_agreement"]["mean"])+
        " of pairwise community co-memberships. Its mean normalized-Laplacian spectral RMS change was "+n(S["panels"][0]["relation"]["normalized_laplacian_rms"]["mean"])+
        ", compared with "+n(S["panels"][0]["order"]["normalized_laplacian_rms"]["mean"])+" for the order edit. Node incoming strength, damped PageRank, entropy, weighted clustering, rank and seed sensitivity are released per case. The two-layer atlas links identical concepts across contexts, following multislice correspondence "+r"\cite{mucha}. ForceAtlas2 sets graphical coordinates only \cite{jacomy}."]

    o += [page("Independent behavior","Can the network predict a response on new vocabulary?"),
        r"Six new cues branch independently from the factual answer. The open score subtracts absolute registered event probabilities under two free-response prompts. Grouping, analogy and ranking use complete-word odds in both candidate orders. The closed score averages those orders. Greedy generated responses provide a separate measurement of validity and instability.",
        table(["Development measure","Qwen","Phi"],[[label,*[(pct(L["models"][m]["quality"][key]) if fmt=="percent" else n(L["models"][m]["quality"][key],3)) for m in names]] for key,label,fmt in
            (("free_valid","Valid unrestricted words","percent"),("free_agree","Direct rewrite agreement","percent"),("open_mass","Open scored-pair mass","percent"),("open_rho","Signed open contrast reliability","r"),("closed_valid","Valid closed choices","percent"),("order_flip","Generated order flips","percent"),("closed_rho","Signed closed contrast reliability","r"))]),
        r"All prediction uses the network from the opposite rewrite on families excluded from fitting. The baseline was selected by leave-one-development-family-out error. The table gives baseline squared loss minus network squared loss on the same cases, in millionths.",
        table(["Subject","Outcome","Gate","Improvement over zero","Improvement over best baseline"],[[names[m],k,"Passed" if L["models"][m]["quality"][k+"_passes"] else "Failed",micro_ci(loss(m,k,"zero")),micro_ci(loss(m,k,L["models"][m]["best_baseline"][j]))] for m in names for j,k in enumerate(("open","closed"))]),
        r"The unconstrained ridge fit uses a signed quartet, four component quartet contrasts and change magnitude. Separate models use zero, exact word bag, recency, hidden features, the original nonnegative signed slope and their combination. Coefficients, grouped losses, opposite-pass forecasts and all baseline comparisons are archived in freeze.json and the behavior tables.",
        "On the network's own unrestricted probes, "+pct(S["models"]["qwen"]["unrestricted"]["inside"]["mean"])+" of Qwen responses fell inside the 31-candidate non-self vocabulary. The leading panel word agreed with "+pct(S["models"]["qwen"]["unrestricted"]["agrees"]["mean"])+" of all responses. A failed development gate makes an improvement estimate descriptive. Qwen's open network forecast beat recency, while its interval against zero crossed zero. Phi's open network forecast performed worse than zero."]

    losses=read("behavior_losses.json")
    o += [page("Forecast audit","What the fitted predictors actually used"),
        "Each entry below uses the same held-out natural-answer families for that subject. An exact bag difference is zero by design. Hidden and network features use only the opposite wording. We report squared loss in millionths to keep the smallest comparisons legible.",
        table(["Predictor","Qwen open","Qwen closed","Phi open","Phi closed"],[[pred,*[n(1e6*losses[m][k][pred]["mean"],3) for m in names for k in ("open","closed")]] for pred in ("zero","lexical","recency","signed","hidden","network","combined")]),
        sub("Network coefficients learned on development"),
        table(["Model / task",r"$\lambda$","Global Q","Q1","Q2","Q3","Q4","RMS"],[[names[m]+" / "+k,n(L["models"][m]["predictors"]["network"]["ridge"][j],2),*[n(row[j],5) for row in L["models"][m]["predictors"]["network"]["coef"]]] for m in names for j,k in enumerate(("open","closed"))]),
        "The first coefficient multiplies the mean signed quartet contrast. The next four multiply the first four component quartets. RMS is the magnitude of the adjusted network change. Each coefficient is expressed on the original feature scale after development-only scaling. The separately fitted nonnegative original-score coefficients for Qwen open/closed were "+", ".join(n(v,5) for v in L["models"]["qwen"]["predictors"]["signed"]["coef"][0])+", and for Phi "+", ".join(n(v,5) for v in L["models"]["phi"]["predictors"]["signed"]["coef"][0])+".",
        "A coefficient of zero makes that fitted one-feature forecast identical to zero change. A nonzero coefficient shows that the feature entered the fit. Its empirical value is decided by the held-out loss comparison and the reliability of the target."]
    analog=F["analogy"]
    o += [page("Instructed analogical transfer","Can a model apply the roster using new words?"),
        "After the distant tasks failed development reliability, a separate development probe mapped each person to an emblem. The model was asked which emblem a named person would receive if both partners exchanged emblems. The user prompt lists the four assignments and offers no answer choices. We reverse the mapping list on a separate branch and use new emblem words in evaluation.",
        r"The registered score is the conditional probability of the original partner's emblem minus that of the partner-swap emblem. A forecast from the opposite-rewrite network competes with zero, recency, hidden activations and the explicitly available roster rule. The rule supplies the correct direction and fits the size of the response on development only. All model coefficients use fixed unit ridge regularization.",
        table(["Development indicator","Qwen","Phi"],[
            ["Generated emblem validity",*[pct(L["analogy"][m]["quality"]["valid"]["mean"]) for m in names]],
            ["Mapping-order flips",*[pct(L["analogy"][m]["quality"]["mapping_flip"]["mean"]) for m in names]],
            ["Cross-rewrite contrast correlation",*[n(L["analogy"][m]["quality"]["rho"],3) for m in names]],
            ["Supplementary reliability gate",*["Passed" if L["analogy"][m]["quality"]["passes"] else "Failed" for m in names]]]),
        table(["Held-out result","Qwen","Phi"],[
            ["Generated correct-emblem accuracy",*[pct(analog[m]["quality"]["accuracy"]["mean"]) for m in names]],
            ["Original-minus-new emblem contrast shift",*[ci(analog[m]["unoriented_relation_change"],3) for m in names]],
            ["Network improvement over zero",*[ci(analog[m]["network_over_zero"],4) for m in names]],
            ["Network improvement over explicit rule",*[ci(analog[m]["network_over_rule"],4) for m in names]]]),
        "A correct mapped response shows that a model can use the preceding roster when the question requests that operation. The ordinary semantic battery does not give this instruction. A successful analogy therefore has a narrower interpretation than spontaneous contextual transfer. All failed responses, mapping-order comparisons and per-family forecasts remain in the release."]
    layers=rows("layer_comparisons.csv");rep=S["models"]["qwen"]["geometry"];states=S["models"]["qwen"]["exact_state_distances"]
    o += [page("Representation geometry","Translation and shape answer different questions"),
        r"At four layers we extract the final prior-turn state, the visible answer token, its turn terminator, and the last cue subtoken. Centering the cue cloud removes its translation. Normalize squared cue distances by their off-diagonal mean to remove global scale. Pair these shape changes with symmetrized output changes in the opposite rewrite \cite{kornblith,schutt}.",
        panel("transfer_layers",1,.30),
        table(["Subject","Layer","Cross-rewrite rank correlation","Simultaneous 95\\% band","Gain (millionths)"],[[names[r["model"]],r["layer"],n(r["rho"],5),f"[{n(r['simul_lo'])}, {n(r['simul_hi'])}]",n(1_000_000*float(r["prediction_mean"]),3)] for r in layers]),
        "At Qwen layer 21 the same-rewrite correspondence was "+ci(rep["same_pass_rho"])+", compared with "+ci(rep["rho"])+" across rewrites. The fraction of change energy retained by symmetrization was "+pct(rep["symmetric_energy"]["mean"])+". Mean full-space displacements were "+", ".join(k.replace("_"," ")+" "+n(states[k]["mean"],2) for k in ("context","answer","terminator","cue_centroid"))+". Token position therefore changes the measurement substantially.",
        "The first two cue coordinates retained "+pct(rep["retained_2d"]["mean"])+" of centered variation. Geometry repeatability was "+ci(rep["cue_geometry_repeat"])+". The release also gives CKA and fixed development slopes predicting unseen-family edge changes. Mean centered kernel alignment was "+n(rep["cka"]["mean"],5)+". All eight simultaneous layer intervals crossed zero. The small same-wording correspondence disappeared across wordings, even though baseline cue structure was highly similar."]

    o += [page("Temporal identification","A smooth mean is compatible with discrete histories"),
        r"An independent four-exchange reference pair defines a signed axis in the 16-concept adjusted-network space. A second pair of descriptions tests the endpoint sign. With $v=R_+-R_-$ and midpoint $\bar R$, the observed coordinate is $2\langle R_t-\bar R,v\rangle/\|v\|^2$. Separate input schedules include repetition, alternation, accumulated mixtures, abrupt switches, reversals and neutral washout.",
        panel("trajectory_forecasts",1,.34),
        table(["Held-out temporal measure","Ordinary topics","Matched roles"],[
        ["Independent endpoint separation",ci(F["time"]["ordinary"]["endpoint"],3),ci(F["time"]["controlled"]["endpoint"],3)],
        ["Correctly oriented endpoints",str(F["time"]["ordinary"]["positive"])+"/8",str(F["time"]["controlled"]["positive"])+"/8"],
        ["Earlier difference before identical final eight",ci(S["time"]["ordinary"]["before_shared_ending"],3),ci(S["time"]["controlled"]["before_shared_ending"],3)],
        ["Difference after identical final eight",ci(S["time"]["ordinary"]["shared_final_eight"],3),ci(S["time"]["controlled"]["shared_final_eight"],3)],
        ["Neutral washout change",ci(S["time"]["ordinary"]["washout"],3),ci(S["time"]["controlled"]["washout"],3)]]),
        "Forecasts have the same known schedule. A previous-checkpoint forecast can additionally use the preceding observed coordinate. The endpoint gate requires six of eight correct signs and a positive lower bound. In the ordinary study "+str(S["time"]["ordinary"]["matched"])+" of "+str(S["time"]["ordinary"]["points"])+" scheduled probe points produced the registered answer naturally. Duplicate schedule prefixes share a genuine measured history.",
        r"A construction shows the identification limit. If one of eight trajectories jumps from 0 to 1 on each successive exchange, their mean at exchange $t$ is $t/8$, exactly the mean of eight identical linear ramps. Individual paths, reliable endpoints and prospective comparisons are therefore essential."]

    o += [page("Forecast comparisons","Does retaining all earlier exchanges improve prediction?"),
        table(["Ordinary-topic predictor","Full schedule MSE","Previous-checkpoint MSE"],[[key.replace("_"," "),ci(ft["schedule"][key],3),ci(ft["checkpoint"][key],3)] for key in ("last","last_k","equal","exponential","switch","state_space")]),
        r"Last-input, recent-window and equal-history models use a fixed average of the visible inputs. Exponential retention follows $z_t=\alpha z_{t-1}+(1-\alpha)u_t$. The threshold model jumps when recent signed evidence crosses a boundary. The state-space comparison extends the exponential mean with autoregressive residual assimilation and a development-selected observation gain. Whole-schedule means can coincide for continuous parameterizations.",
        table(["Paired loss reduction","Ordinary full schedule","Controlled full schedule"],[[name,ci(ft["schedule"][key],3),ci(F["time"]["controlled"]["schedule"][key],3)] for key,name in (("last_minus_equal","Last minus equal history"),("last_k_minus_equal","Recent window minus equal history"),("switch_minus_exponential","Switching minus exponential"),("equal_minus_state_space","Equal history minus state space"))]),
        "Paired intervals compare forecasts within families. On ordinary topics, equal-history minus exponential loss was "+ci(ft["schedule"]["equal_minus_exponential"],3)+" for full schedules and "+ci(ft["checkpoint"]["equal_minus_exponential"],3)+" at the next checkpoint. The corresponding switching-minus-exponential differences were "+ci(ft["schedule"]["switch_minus_exponential"],3)+" and "+ci(ft["checkpoint"]["switch_minus_exponential"],3)+". Equal history beat both recent-history baselines on both horizons. The switching-versus-exponential ordering reversed between horizons. Exponential retention never beat equal history. The registered evidence criterion for continuous dynamics failed.",
        "Across the seven schedules, the mean largest observed absolute checkpoint change per ordinary family was "+ci(S["time"]["ordinary"]["largest_jump"],3)+". Unequally spaced checkpoints can hide abrupt within-interval changes. Controlled-family endpoint separation was "+ci(F["time"]["controlled"]["endpoint"],3)+". The controlled endpoint transferred in the registered direction only once. Its negative mean prohibits interpreting the matched-role trajectories on that axis. The ordinary earlier-topic difference persisted after eight identical closing exchanges, with earlier text still accessible."]

    o += [page("Replication and remaining limits","How far the findings travel"),
          sub("Independent architecture"),
          "Qwen and Phi use the same registered visible answers, vocabularies and family scripts. Among their shared eligible families, the primary incremental estimate was "+ci(F["common"]["qwen"]["D"])+" for Qwen and "+ci(F["common"]["phi"]["D"])+" for Phi. Their paired difference was "+ci(F["common"]["qwen_minus_phi"])+". The practical bound replicated on both model families. Their signed increments remained unresolved, and the shared-family difference also included zero. Phi's ten excluded settings all involved spelling out the correct number. The supplied cohort quantifies sensitivity to this format requirement.",
          sub("Lexical exposure and graph meaning"),
          primary_words(E["D"])+" This estimate concerns edits to explicit named partnerships and a separate fixed word panel. The earlier ordinary-topic observations and their reproduction are compatible with lexical exposure. Here the ordinary lists preserve lowercased alphabetic words while changing their presentation and token positions. A bound or an unresolved comparison under this manipulation cannot establish that all conversational context effects have the same origin. Concrete arrows describe candidate-conditional associations. Very small captured mass, competing unmeasured words, and post-hoc selection limit individual anecdotes.",
          sub("Transfer and causality"),
          "The Qwen signed relation-minus-order quartet result was "+ci(E["signed_quartet"])+". The gating decisions are recorded for incremental size, signed direction and independent transfer. "+
          ("The gate passed. See the intervention measurements." if ready else "The gates did not jointly pass. No activation intervention was performed and no causal mediation claim follows."),
          sub("Strongest contribution and manuscript readiness"),
          "The strongest contribution is a two-model bound on the incremental effect of changing a partnership while words, name movement and the factual answer are held fixed. Whole-history prediction on independent ordinary topics supplies positive evidence for contextual persistence. The original examples now have a reproducible dense atlas. These experiments are suitable for drafting a methods and empirical-boundary paper, with their null or inconclusive tests visible. A manuscript claiming a continuous associative persona or a causal mechanism requires additional independent behavioral and temporal evidence.",
          cap("This document is an internal experimental report. No conference manuscript has been prepared.")]
    resource=S["resources"]
    o += [page("Reproducibility","From a measured response to a published figure"),
         r"The external NVIDIA RTX 5000 Ada Generation exposed 32,760 MiB on PCI bus 2F:00.0. Selection compared the complete NVML and CUDA device identifiers before model loading and verified synchronized native BF16 multiplication. The internal Quadro was excluded. Model weights, KV caches, activations, experimental judging, graph calculations, resampling and fits remained on the isolated GPU.",
         table(["Panel pilot","Elapsed per history","Peak allocated MiB","Log matrix bytes"],[[v["n"],n(v["seconds"],2)+" s",n(v["peak_mib"],0),v["logp_bytes"]] for v in bench]),
         "The recorded family acquisition blocks account for "+n(resource["measured_hours"],2)+" device-worker hours and "+f"{resource['measured_forwarded_tokens']:,}"+r" forwarded tokens. The maximum allocation among those blocks was "+n(resource["max_mib"],0)+r" MiB. Temporal family sessions add "+n(resource["temporal_worker_seconds"]/3600,2)+r" worker hours. These totals exclude separate calibration, sensitivity runs, rendering and startup. The later eight-concept FP32 Qwen check peaked at "+n(read("precision_qwen.json")["peak_mib"],0)+r" MiB. Caches and weights remain outside Git.",
         sub("Reconstruction"),
         r"Phase 1 release \texttt{64eaee3} supplies the four historical networks. Phase 2 ships the complete word log probabilities, all scripted histories and model outputs needed for inference checks. The release includes independent least-squares reconstruction, node and edge CSV files, validated GEXF, vector figures, exact forecast coefficients and the original LaTeX sources.",
         r"The registered inferential unit is a family. There are no human ratings or participants. Blinded local model reviewers and a separate adjudicator provide automated judgments. Every observational history has a reproducible key and records gate failures.",
         sub("Finding the material"),
         r"\texttt{plan/Phase\_2\_Protocol.md} records the prospective decisions. Results, the data dictionary and graph interchange files are under \texttt{results/ada\_associations\_v2/}. Figures are under \texttt{figures/phase2/}. Build commands and the companion atlas are under \texttt{report/phase2/}. Each atlas anecdote cites its family, cue, anchor, pass and unrounded edge source."]
    return "\n\n".join(o)

if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/"experimental.tex").write_text(experimental()+"\n")
    (DEST/"atlas.tex").write_text(atlas()+"\n")
