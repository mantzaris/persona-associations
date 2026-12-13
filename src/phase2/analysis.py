import collections
import hashlib
import math
import torch
from .common import *
from .blocks import selection,metadata_path,unit_path,load_arrays,controls
from .statistics import *
from . import temporal_fit
from persona_associations.graphs import cross_effect

def design_rows():
    return json_at(OUT/"materials.json")
def by_family(model,split,anchors,graphs=False):
    return [family(model,f,anchors,graphs) for f in design_rows() if f["split"]==split]
def budget(dev):
    x=torch.stack([u["metrics"][2] for u in dev]);sd=x.std();n=32;sem=sd/n**.5
    gen=torch.Generator(device=GPU).manual_seed(SEED)
    draws=(x-x.mean())[torch.randint(len(x),(10000,n),device=GPU,generator=gen)]
    power=float(((draws.mean(1)+.01)>1.96*draws.std(1)/(n**.5)).double().mean())
    return dict(development_n=len(x),development_sd=float(sd),proposed_n=n,expected_95_halfwidth=float(1.96*sem),
                approximate_80pct_detectable=float(2.80*sem),resampled_power_at_001=power,simulations=10000)
def freeze():
    assert not list((OUT/"observations/qwen").glob("E*.json"))
    anchors,rates=selection();result={"anchors":anchors,"calibration":rates,"models":{}}
    for m in ("qwen","phi"):
        dev=by_family(m,"develop",anchors);match=[u for u in dev if u["natural"]]
        fitset=match if len(match)>=4 else dev
        models,cv=train(fitset)
        q=quality(fitset)
        result["models"][m]=dict(eligible_development=len(match),training_population="natural" if len(match)>=4 else "supplied",
            quality=q,budget=budget(fitset),development_D=interval(torch.stack([u["metrics"][2] for u in fitset])),
            predictors=models,cv_loss=cv,best_baseline=[min(("zero","lexical","recency","hidden"),key=lambda n:cv[n][j]) for j in range(2)],
            geometry_slopes={str(l):float(tensor([v["xy"] for u in fitset for v in u["geometry"] if v["layer"]==l]).sum()/tensor([v["xx"] for u in fitset for v in u["geometry"] if v["layer"]==l]).sum().clamp_min(1e-12)) for l in {v["layer"] for v in fitset[0]["geometry"]}})
    from .analogy import fit as fit_analogy
    result["analogy"]={m:fit_analogy("develop",m,anchors) for m in ("qwen","phi")}
    points,end,diag=temporal_fit.collect("develop")
    result["temporal_models"]=temporal_fit.fit(points)
    result["temporal_development_endpoints"]={k:interval([r["transfer"] for r in end if r["kind"]==k]) for k in ("ordinary","controlled")}
    result["registries"]={str(p.relative_to(ROOT)):file_hash(p) for p in (OUT/"materials.json",OUT/"panel.json",ROOT/"configs/phase2.json",ROOT/"src/phase2/reader.py",ROOT/"src/phase2/statistics.py",ROOT/"src/phase2/timecourse.py",ROOT/"src/phase2/temporal_fit.py")}
    atomic_json(OUT/"freeze.json",result)
    print("anchors",anchors,"development",[(m,v["development_D"],v["quality"]) for m,v in result["models"].items()],flush=True)

def estimation(units,indices):
    return {k:interval(torch.stack([u["metrics"][j] for u in units])) if units else interval([]) for k,j in indices.items()}
def reviews():
    files=[read_rows(OUT/f"review_{j}.csv") for j in ("qwen","phi")]
    votes=[{r["key"]:int(r["yes"]) for r in rows} for rows in files]
    conflicts=json_at(OUT/"review_conflicts.json")
    third={r["key"]:r["yes"] for r in conflicts["verdicts"]}
    decisions={}
    for key in votes[0]:
        x,y=(v[key] for v in votes)
        decisions[key]=(x,y,x if x==y else third[key])
    out={}
    for f in design_rows():
        fid=f["id"]
        out[fid]=[all(decisions[fid+"/"+key][j] for key in f["versions"]) and not decisions[fid+"/distance"][j] for j in range(3)]
    return out,dict(judgments=len(decisions),disagreements=len(third),families_passing=[sum(x[j] for x in out.values()) for j in range(3)])
def simultaneous(rows):
    # Family-by-layer tensors permit a common studentized maximum over the four layers.
    x=tensor(rows);n=len(x)
    gen=torch.Generator(device=GPU).manual_seed(SEED+23);ix=torch.randint(n,(10000,n),device=GPU,generator=gen)
    means=x[ix].mean(1);se=x.std(0)/n**.5
    q=((means-x.mean(0)).abs()/se.clamp_min(1e-12)).amax(1).quantile(.95)
    return torch.stack((x.mean(0),x.mean(0)-q*se,x.mean(0)+q*se),1).tolist()

def final():
    freeze=json_at(OUT/"freeze.json");anchors=freeze["anchors"];dev={};units={}
    allstats=[];grows=[];ggeom=[];family_rows=[];forecast=[];fcomp=[];layer_rows=[];free_rows=[]
    output={"models":{}}
    rev,output["review"]=reviews()
    for m in ("qwen","phi"):
        units[m]=by_family(m,"evaluate",anchors,True)
        cfg=freeze["models"][m];us=units[m];eligible=[u for u in us if u["natural"]]
        subset={"natural":eligible,"supplied":us}
        for i,label in enumerate(("judge_qwen","judge_phi","adjudicated")):subset[label]=[u for u in eligible if rev[u["id"]][i]]
        metrics={pop:estimation(v,{"relation":0,"order":1,"D":2,"signed_quartet":3}) for pop,v in subset.items()}
        output["models"][m]=dict(estimates=metrics,attempted=len(us),eligible=len(eligible),matched_anchors=sum(sum(u["anchor_eligible"]) for u in us),quality=quality(eligible or us))
        for u in us:
            allstats+=u["stats"];grows+=u["graphs"];ggeom+=u["geometry"]
            family_rows.append(dict(model=m,family=u["id"],natural=u["natural"],judge_qwen=rev[u["id"]][0],judge_phi=rev[u["id"]][1],adjudicated=rev[u["id"]][2],
                       relation=float(u["metrics"][0]),order=float(u["metrics"][1]),D=float(u["metrics"][2]),signed=float(u["metrics"][3]),**{k:float(v) for k,v in u["quality"].items()}))
            for name,param in cfg["predictors"].items():
                pred=design(u,name)@tensor(param["coef"])
                for j,k in enumerate(("open","closed")):
                    forecast.append(dict(model=m,family=u["id"],natural=u["natural"],outcome=k,forecast=name,
                        opposite_rewrite_1=float(pred[0,j]),target_1=float(u["y"][0,j]),opposite_rewrite_2=float(pred[1,j]),target_2=float(u["y"][1,j]),loss=float((pred[:,j]-u["y"][:,j]).square().mean())))
            ai=anchors[0];meta=json_at(metadata_path(m,u["id"],ai));words=json_at(OUT/"panel.json")[:32]
            for label,o in meta["observations"].items():
                logs=load_arrays(unit_path(m,u["id"],ai,label))["logp"][:32,:32]
                p=association(logs)[1]
                for item in o["free"]:
                    i=words.index(item["cue"]);text=normalized_word(item["text"]) if item["terminated"] else ""
                    free_rows.append(dict(model=m,family=u["id"],variant=label,cue=item["cue"],generated=item["text"],valid=bool(text),inside=text in words and text!=item["cue"],winner=words[int(p[i].argmax())],agrees=text==words[int(p[i].argmax())]))
        for j,k in enumerate(("open","closed")):
            rows=[r for r in forecast if r["model"]==m and r["outcome"]==k and r["natural"]]
            for name in MODELIST:
                for base in dict.fromkeys(("zero",cfg["best_baseline"][j])):
                    paired={r["family"]:r["loss"] for r in rows if r["forecast"]==base}
                    x=[paired[r["family"]]-r["loss"] for r in rows if r["forecast"]==name]
                    fcomp.append(dict(model=m,outcome=k,predictor=name,baseline=base,**interval(x)))
        layers=sorted({r["layer"] for r in ggeom if r["model"]==m})
        if eligible:
            values=[[float(tensor([r["rho"] for r in u["geometry"] if r["layer"]==l]).mean()) for l in layers] for u in eligible]
            for l,(val,lo,hi) in zip(layers,simultaneous(values)):
                slope=cfg["geometry_slopes"][str(l)]
                gain=[float(tensor([2*slope*r["xy"]-slope*slope*r["xx"] for r in u["geometry"] if r["layer"]==l]).mean()) for u in eligible]
                layer_rows.append(dict(model=m,layer=l,rho=val,simul_lo=lo,simul_hi=hi,development_slope=slope,**{"prediction_"+k:v for k,v in interval(gain).items()}))
    common=[i for i in range(len(units["qwen"])) if units["qwen"][i]["natural"] and units["phi"][i]["natural"]]
    output["common"]={m:estimation([units[m][i] for i in common],{"D":2}) for m in units}
    output["common"]["qwen_minus_phi"]=interval([float(units["qwen"][i]["metrics"][2]-units["phi"][i]["metrics"][2]) for i in common])
    for path,rows in [("family_estimates",family_rows),("anchor_effects",allstats),("network_metrics",grows),("geometry",ggeom),("layer_comparisons",layer_rows),("behavior_forecasts",forecast),("behavior_comparisons",fcomp),("unrestricted",free_rows)]:
        write_rows(OUT/(path+".csv"),rows)
    from .analogy import fit as fit_analogy
    output["analogy"]={m:fit_analogy("evaluate",m,anchors,freeze["analogy"][m]) for m in ("qwen","phi")}
    output["controls"]=diagnostic_results(anchors[0])
    points,end,diag=temporal_fit.collect("evaluate");rows,errors=temporal_fit.report(points,freeze["temporal_models"])
    dump_gz(OUT/"temporal_forecasts.csv.gz",rows);write_rows(OUT/"temporal_family_losses.csv",errors)
    write_rows(OUT/"temporal_endpoints.csv",end);write_rows(OUT/"temporal_paths.csv",diag)
    output["time"]={}
    for k in ("ordinary","controlled"):
        d={"endpoint":interval([r["transfer"] for r in end if r["kind"]==k]),"positive":sum(r["correct"] for r in end if r["kind"]==k)}
        for mode in ("schedule","checkpoint"):
            sub=[r for r in errors if r["kind"]==k and r["mode"]==mode]
            bucket={m:{r["family"]:r["loss"] for r in sub if r["forecast"]==m} for m in temporal_fit.GRID}
            d[mode]={m:interval(list(x.values())) for m,x in bucket.items()}
            for base,comp in (("last","equal"),("last_k","equal"),("switch","exponential"),("equal","exponential"),("equal","state_space"),("switch","state_space")):
                d[mode][base+"_minus_"+comp]=interval([v-bucket[comp][fid] for fid,v in bucket[base].items()])
        output["time"][k]=d
    output["intervention"]=gate(output,freeze,fcomp)
    atomic_json(OUT/"findings.json",output)
def diagnostic_results(ai):
    rows=[]
    for f in controls(design_rows()):
        fid=f["id"];meta=json_at(metadata_path("qwen",fid,ai))
        logs=torch.stack([load_arrays(unit_path("qwen",fid,ai,k))["logp"] for k in ("base1","base2","relation1","relation2")])
        r,p,ms=association(logs)
        rows.append(dict(family=fid.split("_",1)[0],control=fid.split("_",1)[1],natural=meta["matched"],T=float(cross_effect(r,offdiag(32))),
            mean_mass=float(ms.mean()),max_log_difference=float((logs[:2]-logs[2:]).abs().max())))
    write_rows(OUT/"controls.csv",rows)
    return {tag:{pop:interval([r["T"] for r in rows if r["control"]==tag and (pop=="supplied" or r["natural"])]) for pop in ("supplied","natural")} for tag in sorted({r["control"] for r in rows})}
def gate(out,freeze,fcomp):
    e=out["models"]["qwen"]["estimates"]["natural"];quality=freeze["models"]["qwen"]["quality"]
    checks=dict(increment=e["D"]["lo"] is not None and e["D"]["lo"]>.01,signed=e["signed_quartet"]["lo"] is not None and e["signed_quartet"]["lo"]>0)
    for j,k in enumerate(("open","closed")):
        rows=[r for r in fcomp if r["model"]=="qwen" and r["outcome"]==k and r["predictor"]=="network" and r["baseline"] in ("zero",freeze["models"]["qwen"]["best_baseline"][j])]
        checks[k]=quality[k+"_passes"] and len(rows)>0 and all(r["lo"] is not None and r["lo"]>0 for r in rows)
    return dict(checks=checks,eligible=checks["increment"] and checks["signed"] and (checks["open"] or checks["closed"]))
def run(stage,opts,device):
    if opts and opts[0]=="freeze":return freeze()
    final()
    from . import secondary
    secondary.run()
