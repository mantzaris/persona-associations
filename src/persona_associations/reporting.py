"""Format diagnostic values directly from the public result tables."""
import csv
import gzip
import json
import math
from statistics import mean,median

from .io import read_rows
from .render import filtered, num


def instrument_diagnostics(out,claims,interval):
    def read(name):
        return read_rows(out/(name+".csv"))
    def obj(name):
        return json.loads((out/(name+".json")).read_text())
    def value(r,k):return num(r.get(k))
    primary=claims["primary"]
    e=claims["example"]
    result={}
    geom=read("geometry_coordinates") if (out/"geometry_coordinates.csv").is_file() else []
    selected=filtered(geom,pair=e.get("pair",""))
    for side,k in (("A1","A"),("B1","B")):
        rows=filtered(selected,history=side)
        result["Fraction"+k]=num(100*float(rows[0]["fraction"]),1) if rows else "unavailable"
    if selected:
        with gzip.open(out/"geometry_examples.csv.gz","rt") as inp:
            distance={r["history"]:r["normalized_squared_distance"] for r in csv.DictReader(inp)
                      if r["pair"]==e["pair"] and r["i"]=="0" and r["j"]=="1"}
    else:distance={}
    result.update(ExampleDA=num(distance.get("A1")),ExampleDB=num(distance.get("B1")))
    controls=filtered(read("paired_controls"),population="natural",metric="T")
    for check,name in (("word_list","List"),("common_end","End")):
        row=next((r for r in controls if r["control"]==check),{})
        result["Control"+name]=interval(dict(row,estimate=row["ordinary_minus_control"])) if row else "unavailable"
        result["Control"+name+"N"]=row.get("n",0)
    sensitive=filtered(read("review_sensitivity"),stage="evaluate",model="7B",population="natural",stratum="screened")
    for field,name in (("one_complete_anchor","One"),("strict_anchor_JS","Strict")):
        r=next((r for r in sensitive if r["check"]==field),{})
        result["Sensitivity"+name]=interval(r) if r.get("estimate") else "unavailable"
        result["Sensitivity"+name+"N"]=r.get("n_pairs",0)
    domains=[float(r["mean"]) for r in filtered(read("domain_sensitivity"),population="natural",metric="T")
             if int(r["removed"])>0 and r["mean"]]
    result.update(DomainMin=num(min(domains) if domains else None),DomainMax=num(max(domains) if domains else None))
    models=read("matched_models") if (out/"matched_models.csv").is_file() else []
    common=filtered(models,population="natural")
    all_estimates=read("estimates")
    small_sup=filtered(all_estimates,stage="replicate",model="1.5B",arm="ordinary",population="supplied",stratum="screened",metric="T")
    small_one=filtered(read("review_sensitivity"),stage="replicate",model="1.5B",population="natural",stratum="screened",check="one_complete_anchor")
    second_screened=filtered(all_estimates,stage="second",model="7B",arm="ordinary",population="natural",stratum="screened",metric="T")
    result["SmallSupT"]=interval(small_sup[0]) if small_sup else "unavailable"
    result["SmallOneT"]=interval(small_one[0]) if small_one and small_one[0]["estimate"] else "unavailable"
    result["SmallOneN"]=small_one[0]["n_pairs"] if small_one else 0
    result["SecondScreenT"]=interval(second_screened[0]) if second_screened else "unavailable"
    result["SecondScreenN"]=second_screened[0]["n_pairs"] if second_screened else 0
    result["CommonPairs"]=len(common)
    result["CommonLarge"]=num(mean(float(r["T_7B"]) for r in common) if common else None)
    result["CommonSmall"]=num(mean(float(r["T_small"]) for r in common) if common else None)
    audited=read("robustness_blocks")
    sample=[r for r in audited if r["population"] in ("natural","natural_and_supplied")]
    for field,meta in (("direct_T","Direct"),("cached_T_same_nodes","Cached"),("paraphrase_T","Paraphrase"),("alternate_rho","AltRho"),("postcue_rho","PostRho")):
        vals=[float(r[field]) for r in sample if r[field]]
        result["Check"+meta]=num(mean(vals) if vals else None)
    receipt=obj("robustness_receipt")
    result.update(RobustN=len(sample),SingleTrials=receipt["singleton_trials"],SingleAgreed=receipt["singleton_score_agreement"],
                  FormCount=receipt["forms_checked"],ReplayMax=num(max((float(r["direct_max_abs_log_diff"]) for r in sample),default=None),3))
    both=filtered(read("joint_uncertainty"),stage="evaluate",model="7B",population="natural",stratum="screened")
    result.update(JointBLo=num(both[0]["low"] if both else None),JointBHi=num(both[0]["high"] if both else None))
    sums=filtered(read("estimates"),stage="evaluate",model="7B",arm="ordinary",population="natural",stratum="screened")
    for metric,label in (("near_logodds","Proximal"),("factual","Factual"),("valid_only_B","ValidB"),("cosine_T21","Cosine"),("self_mass","SelfMass")):
        diagnostic_population=filtered(all_estimates,stage="evaluate",model="7B",arm="ordinary",population="supplied",stratum="screened") if metric in ("near_logodds","factual") else sums
        r=next((r for r in diagnostic_population if r["metric"]==metric),{})
        result[label]=interval(r) if r else "unavailable"
    dev=obj("calibration_words")["development"];result["DevSlope"]=num(dev["model_cv"]["graph"]["coefficients"][-1])
    result["NonzeroLoss"]=interval(primary.get("B_zero",{}))
    result["ExtendedLoss"]=num(primary["mse_extended"]["estimate"])
    result["AnswerComponentsLoss"]=num(primary["mse_answer_components"]["estimate"])
    sources=read("source_sensitivity");positions=read("answer_state_summary")
    for origin,name in (("two_local_writers","WriterT"),("original_bank","OriginalT")):
        matches=filtered(sources,stage="evaluate",population="natural",source=origin,metric="T")
        result[name]=interval(matches[0]) if matches else "unavailable"
    for pos,name in (("pre_answer","PreRetrieve"),("after_visible_answer","PostRetrieve")):
        matches=filtered(positions,model="7B",population="natural",site=pos,metric="retrieval")
        result[name]=num(100*float(matches[0]["estimate"]),1) if matches and matches[0]["estimate"] else "unavailable"
    for arm,label in (("reset","ResetT"),("neutral","NeutralT")):
        r=filtered(all_estimates,stage="controls",model="7B",population="supplied",stratum="all",arm=arm,metric="T")
        result[label]=num(r[0]["estimate"]) if r else "unavailable"
    votes=read("parser_audit");alternate_total=sum(int(r["alternate_occurrences"]) for r in votes)
    alternate_agree=sum(int(r["alternate_occurrences"]) for r in votes if r["agreement"]=="True")
    result["AlternateAuditN"]=alternate_total
    result["AlternateAgree"]=num(100*alternate_agree/alternate_total,2) if alternate_total else "unavailable"
    all_blocks=filtered(read("pair_effects"),stage="evaluate",model="7B",arm="ordinary",population="natural",panel="primary",screen=True)
    anchors={}
    for r in all_blocks:anchors.setdefault(r["pair"],set()).add(r["anchor"])
    both=[r for r in all_blocks if len(anchors[r["pair"]])==2]
    for field,label in (("within_top5","WithinNeighbors"),("between_top5","BetweenNeighbors"),("spectral_distance","SpectralDistance")):
        result[label]=num(mean(float(r[field]) for r in both),3) if both else "unavailable"
    predictions=filtered(read("forecast_calibration"),stage="evaluate",model="7B",population="natural",predictor="graph")
    result["ObservedSD"]=num(predictions[0]["observed_sd"] if predictions else None)
    result["PredictionSD"]=num(predictions[0]["prediction_sd"] if predictions else None)
    result["SignP"]=num(primary.get("T",{}).get("sign_null"),4)
    return result


def temporal_diagnostics(out, interval):
    def read(name):
        return read_rows(out/(name+".csv"))
    def obj(name):
        return json.loads((out/(name+".json")).read_text())
    result={}
    obj_fit=obj("dynamics_models")["models"];key="supplied/Q"
    fit=obj_fit[key];rho=fit["candidates"]["gradual"][1]
    result["RetentionRho"]=num(rho,2)
    result["DevHalfLow"]=num(fit["calibration_uncertainty"]["half_life_interval"][0],2)
    result["DevHalfHigh"]=num(fit["calibration_uncertainty"]["half_life_interval"][1],2)
    err=filtered(read("dynamics_errors"),outcome="Q",model="gradual",horizon="whole")
    natural=filtered(err,population="natural")
    tested=filtered(read("trajectories"),split="evaluate")
    complete_natural={r["scenario"] for r in tested} - {r["scenario"] for r in tested if r["natural"]!="True"}
    result["NaturalFamilies"]=len(complete_natural)
    supplied=filtered(err,population="supplied")[0]
    result["HalfLife"]=num(supplied["half_life"],2) if supplied["half_life"] else ("0.00" if rho==0 else "unavailable")
    actual=obj("dynamics_receipt")
    result["UniquePrefixes"]=actual["unique_controlled"]
    tests=filtered(read("dynamics_resolution"),outcome="Q")
    result["DistinctEndpoints"]=sum(r["separable"]=="True" for r in tests)
    result["Intermediate"]=sum(int(r["intermediate_turns"])>0 for r in tests)
    result["Directions"]=len(tests)
    result["Tolerance"]=num(tests[0]["development_tolerance"]) if tests else "unavailable"
    result["JumpFraction"]=num(median(float(r["largest_step_fraction"]) for r in tests if r["largest_step_fraction"]),2) if any(r["largest_step_fraction"] for r in tests) else "unavailable"
    ordinary=filtered(read("ordinary_forecasts"),subset="all")
    for mode,label in (("gradual","OrdDecay"),("last","OrdLast"),("equal","OrdEqual")):
        r=next((r for r in ordinary if r["model"]==mode),{});result[label]=interval(r) if r else "unavailable"
    clean=filtered(read("ordinary_forecasts"),subset="resolved_references",model="gradual")
    result["StrongRefs"]=clean[0]["pairs"] if clean else 0
    initial = filtered(read("temporal_filter_summary"), population="supplied", outcome="Q", competitor="two_state")
    for window, field in (("all_turns","FilterGain"),("after_turn_one","FilterLater")):
        r = filtered(initial, window=window)[0]
        result[field] = interval(dict(r, estimate=r["advantage"]))
    distances = read("ordinary_distances")
    result["OrdOutside"] = sum(int(r["below_b"])+int(r["above_a"]) for r in distances)
    result["OrdCheckpoints"] = sum(int(r["checkpoints"]) for r in distances)
    result["OrdPrefixes"] = len({(r["pair"],r["schedule"][:int(r["turn"])]) for r in read("ordinary_trajectories")})
    return result


def diagnostics(out, claims, interval):
    return {**instrument_diagnostics(out, claims, interval), **temporal_diagnostics(out, interval)}


def example_table(out,folder):
    from .render import esc
    ids=json.loads((out/"protocol.json").read_text())["figure_order"]
    cue=json.loads((out/"claims.json").read_text())["example"].get("cue","")
    quads={};decisions={}
    for file,container in (("quartet_scores.csv.gz",quads),("choice_scores.csv.gz",decisions)):
        with gzip.open(out/file,"rt") as inp:
            for r in csv.DictReader(inp):
                if r["pair"] not in ids or r["stage"]!="evaluate" or r["population"]!="natural" or r["anchor"]!="0":
                    continue
                k=(r["pair"],r["history"])
                if file.startswith("quartet") and r["quartet"]=="0":container[k]=float(r["q"])
                if file.startswith("choice") and r["cue"]==cue:container.setdefault(k,{})[int(r["order"])]=int(r["score"])
    rows=[]
    for pair in ids:
        if (pair,"A1") not in quads:continue
        contrasts=[quads[pair,"A"+str(i)]-quads[pair,"B"+str(i)] for i in (1,2)]
        choices=[]
        for label in ("A1","B1"):
            scores=decisions[pair,label]
            choices.append(", ".join(f"{scores[i]:+d}" for i in (0,1)))
        rows.append(" & ".join([esc(pair),num(contrasts[0],3),num(contrasts[1],3),*choices])+r" \\")
    (folder/"examples.tex").write_text("\n".join(rows)+"\n")


def temporal_table(out,folder):
    from .render import esc
    comp=read_rows(out/"dynamics_comparisons.csv")
    rows=[]
    for population in ("natural","supplied"):
        for outcome in ("Q","G","Y"):
            candidates=filtered(comp,population=population,outcome=outcome)
            whole=next((r for r in candidates if r["horizon"]=="whole" and r["competitor"]!="two_state"),None)
            if whole is None:continue
            step=next(r for r in candidates if r["horizon"]=="one_step" and r["competitor"]==whole["competitor"])
            def iv(row):
                scale,places=(1e5,2) if outcome=="G" else (1,4)
                point,lo,hi=(num(float(row[k])*scale,places) for k in ("advantage","low","high"))
                return point+" ["+lo+", "+hi+"]"
            name={"switch_hmm":"Switching","change_point":"One switch","last_nonneutral":"Last nonneutral",
                  "token_decay":"Token decay","last_two":"Last two"}.get(whole["competitor"],whole["competitor"].capitalize())
            rows.append(" & ".join([population.capitalize(),outcome,whole["n"],esc(name),iv(whole),iv(step)])+r" \\")
    (folder/"temporal.tex").write_text("\n".join(rows)+"\n")

    endpoints=filtered(read_rows(out/"matched_endings.csv"), population="supplied", outcome="Q")
    ending_rows=[]
    for r in endpoints:
        estimate=num(r["estimate"])+" ["+num(r["low"])+", "+num(r["high"])+"]"
        ending_rows.append(" & ".join((r["left"],r["right"],estimate))+r" \\")
    (folder/"endings.tex").write_text("\n".join(ending_rows)+"\n")

    models=json.loads((out/"dynamics_models.json").read_text())["models"]
    retention_rows=[]
    for outcome in ("Q","G","Y"):
        natural=models.get("natural/"+outcome)
        supplied=models["supplied/"+outcome]
        fits=[("Both",supplied)] if natural==supplied else [("Supplied",supplied),("Natural",natural)]
        for population,fit in fits:
            if fit is None:continue
            rho=fit["candidates"]["gradual"][1]
            life=math.log(.5)/math.log(rho) if rho>0 else 0.
            lo,hi=fit["calibration_uncertainty"]["half_life_interval"]
            retention_rows.append(" & ".join((population,outcome,num(rho,2),num(life,2),
                                              "["+num(lo,2)+", "+num(hi,2)+"]"))+r" \\")
    (folder/"retentions.tex").write_text("\n".join(retention_rows)+"\n")

def resource_table(out, folder):
    from collections import defaultdict
    groups=defaultdict(float)
    for r in read_rows(out/"resource_totals.csv"):
        name=r["stage"]
        if name.startswith("session_"):
            group="Anchor, representation and choice measurements"
        elif name.startswith("word_receipt_"):
            group="Complete-word likelihoods"
        elif name.startswith("alternates_"):
            group="Literal alternate-answer forks"
        elif name=="dynamics_receipt":
            group="Trajectory measurement and forecasting"
        elif name.startswith(("material_","review_","domain_","parser_")):
            group="Material generation, screening and judgment audits"
        else:
            group="Numerical analyses and independent replay checks"
        groups[group]+=float(r["seconds"])/60
    rows=[name+" & "+num(minutes,2)+r" \\" for name,minutes in groups.items()]
    (folder/"resources.tex").write_text("\n".join(rows)+"\n")
