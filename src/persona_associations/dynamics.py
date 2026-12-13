"""Prefix-fork trajectories and prospective schedule forecasts on independent families."""
from collections import defaultdict
import json
import math
import time
from pathlib import Path
import torch
from .graphs import association,quartet
from .io import ROOT,atomic_json,digest,file_hash,read_rows,settings,write_rows
from .model import Reader,association_prompt
from .stimuli import BANK,candidates,controlled_turn,ordinary,panel

SCHEDULES=sorted({"KKKKEEEE","EEEEKKKK","KKEEN","EEKKN","KEKE","KKEE","EKEK","EEKK","KKEENN","EEKKNN","NNNNNNNN"}
    |{k*n+"N"*wash for k in "KE" for n in range(1,5) for wash in (1,2,4)})
ORDINARY_SCHEDULES=("KKKEEE","EEEKKK","KKEENN","EEKKNN","KEKE","EKEK")
NAMES=("Q","G","Y")
GPU="cuda:0"


def script_bank(tok,entities,wording):
    """Select grammatical variants with one common token increment for all three inputs."""
    options={}
    for symbol in "KEN":
        for reverse in (False,True):
            u,a=controlled_turn(entities,symbol,wording,reverse)
            if symbol=="N":
                prompts=[u["content"],"Where is the note and where is its date?","What does the filing record say about the note?",
                         "Can you give the filing details from the current record?"]
                replies=[lead+" "+tail for lead in
                    ("The note is in the register.","The note is filed in the register.","The note has been entered in the current register.",
                     "The note has been filed under the current entry in the register.")
                    for tail in ("The date is on the cover.","The filing date appears on the front cover.",
                        "The filing date is recorded on the front cover of the file.","The date for this entry is written on the front cover of the file.")]
            else:
                prompts=[u["content"],"What do the two lines in the notebook say?","Could you read the two entries from the notes?"]
                replies=[a["content"],a["content"].replace("One line lists","One entry lists").replace("Another lists","The other entry lists").replace("appears alongside","is listed alongside")]
            by_length={}
            for i,question in enumerate(prompts):
                for j,response in enumerate(replies):
                    msgs=[dict(role="user",content=question),dict(role="assistant",content=response)]
                    length=len(tok.apply_chat_template(msgs))
                    cost=i+j
                    if length not in by_length or cost<by_length[length][0]:by_length[length]=(cost,msgs)
            options[(symbol,reverse)]=by_length
    common=set.intersection(*(set(v) for v in options.values()))
    if not common:raise ValueError("No grammatical equal-length trajectory turn for "+str(entities))
    n=min(common,key=lambda k:(sum(v[k][0] for v in options.values()),k))
    return {key:value[n][1] for key,value in options.items()}


def extract(reader,hist,split,item_ids,quartets):
    (question,ans)=BANK["anchors"][split][0]
    done,answer=reader.anchor([hist],question,ans)
    words=panel("primary")
    from .wordnet import measure_words
    full_q=quartet(measure_words(reader,done[0],words,True))[quartets]
    p=reader.measure(done[0],words,[BANK["choices"][split][i] for i in item_ids],split)
    choices=torch.tensor([x["score"] for x in p["choices"]],device=GPU,dtype=torch.double)
    return dict(Q=float(full_q.mean()),G=float(p["gq"][3][quartets].mean()),Y=float(choices.mean()),
                natural=answer["reason"]=="matched",input_tokens=answer["lengths"][0],answer=answer["outputs"][0]["text"])


def run(size,out,device):
    lock=json.loads((out/"protocol.json").read_text())
    if lock["dynamics_source"]!=file_hash(Path(__file__)):raise RuntimeError("Dynamics protocol changed")
    reader=Reader(size);then=time.perf_counter();total_tokens=reader.forward_tokens
    folder=ROOT/".local/dynamics"/lock["digest"]/size
    folder.mkdir(parents=True,exist_ok=True)
    rows=[];registry={};frozen=None;turn_manifest=[]
    for sp,name,*ent in BANK["scenarios"]:
        if sp=="pilot":continue
        if sp=="evaluate" and frozen is None:
            fit_path=out/"dynamics_models.json"
            if fit_path.exists():
                payload=json.loads(fit_path.read_text())
                if payload["protocol"]!=lock["digest"]:raise RuntimeError("Trajectory calibration protocol changed")
                frozen=payload["models"]
            else:
                frozen=forecast(rows,fit_only=True)
                atomic_json(fit_path,dict(protocol=lock["digest"],models=frozen,
                    selection="Leave-one-development-scenario-out squared error; full development refit."))
            print("Frozen trajectory competitors before the first held-out trajectory.",flush=True)
        scripts=script_bank(reader.tok,ent,int(digest(name)[:4],16)%2)
        lengths={len(reader.format(msgs))-len(reader.format([])) for msgs in scripts.values()}
        if len(lengths)!=1:raise RuntimeError("Native template changed relative token increments")
        for (symbol,rev),msgs in scripts.items():
            turn_manifest.append(dict(split=sp,scenario=name,symbol=symbol,reverse=rev,token_increment=next(iter(lengths)),
                                      user=msgs[0]["content"],assistant=msgs[1]["content"]))
        for seq in SCHEDULES:
            history=[]
            for t in range(len(seq)+1):
                if t:
                    history+=scripts[seq[t-1],bool((t-1)%2)]
                key=digest([lock["digest"],reader.format(history+[{"role":"user","content":BANK["anchors"][sp][0][0]}],True),sp])
                path=folder/(key+".json")
                if key not in registry:
                    if path.exists():v=json.loads(path.read_text())
                    else:
                        start=time.perf_counter();v=extract(reader,history,sp,lock["items"][sp],lock["quartets"]["primary"]);torch.cuda.synchronize()
                        v["seconds"]=time.perf_counter()-start;v["key"]=key;atomic_json(path,v)
                    assert v["key"]==key
                    registry[key]=v
                v=registry[key]
                rows.append(dict(split=sp,scenario=name,schedule=seq,turn=t,input=seq[t-1] if t else "0",
                                 **{k:v[k] for k in (*NAMES,"natural","input_tokens")}))
        print(f"dynamics {sp} {name}, {len(registry)} unique prefixes",flush=True)
    write_rows(out/"trajectory_turns.csv",turn_manifest)
    write_rows(out/"trajectories.csv",rows)
    forecasts,errors,comparisons=forecast(rows,registered=frozen)
    from .analysis import write_compact
    write_compact(out/"dynamics_forecasts.csv.gz",forecasts);write_rows(out/"dynamics_errors.csv",errors);write_rows(out/"dynamics_comparisons.csv",comparisons)
    ordinary_rows=ordinary_transfer(reader,out,folder,lock)
    write_rows(out/"ordinary_trajectories.csv",ordinary_rows)
    write_rows(out/"ordinary_forecasts.csv",ordinary_forecasts(ordinary_rows,errors))
    write_rows(out/"dynamics_resolution.csv",path_resolution(out,lock,rows))
    torch.cuda.synchronize()
    atomic_json(out/"dynamics_receipt.json",dict(model=size,seconds=time.perf_counter()-then,forward_tokens=reader.forward_tokens-total_tokens,
             peak_mib=torch.cuda.max_memory_allocated()/2**20,unique_controlled=len(registry),trajectory_rows=len(rows),
             open_loop="Input schedule known to current exchange, no measured values used.",one_step="Uses measured past residuals only; HMM uses filtered state.",
             condition="Natural requires the canonical complete answer at every turn in all schedules of a scenario.",digest=lock["digest"]))


def design(seq,mode,param=0,token_lengths=None):
    us=[{"K":1.,"E":-1.,"N":0.}[t] for t in seq]
    x=[];z=0.;last=0.;first=0.;switch=False;cnt=0
    for t,u in enumerate(us):
        if mode=="length":v=t+1.
        elif mode=="last":v=u
        elif mode=="last_nonneutral":
            if u:last=u
            v=last
        elif mode=="last_two":v=(u+(us[t-1] if t else 0))/2
        elif mode=="equal":v=sum(us[:t+1])/(t+1)
        elif mode=="change_point":
            if u and not first:first=u
            cnt=cnt+1 if u and first and u!=first else 0
            if cnt>=param:switch=True
            v=-first if switch else first
        elif mode=="switch_hmm":
            qk,qe,qn=param
            target=u
            retain=1-(qk if u>0 else qe if u<0 else qn)
            z=retain*z+(1-retain)*target;v=z
        else:
            rho=param if mode!="token_decay" else math.exp(-max(1,token_lengths[t+1]-token_lengths[t])/param)
            z=rho*z+(1-rho)*u;v=z
        x.append(v)
    return x


def forecast(rows,registered=None,fit_only=False):
    from .analysis import ci,vector
    seqs=defaultdict(list)
    for r in rows:seqs[(r["split"],r["scenario"],r["schedule"])].append(r)
    natural={s:all(r["natural"] for r in rows if r["scenario"]==s) for s in {r["scenario"] for r in rows}}
    results=[];errors=[];comparisons=[];acquired={}
    for outcome in NAMES:
        for population in ("supplied","natural"):
            use={k:rs for k,rs in seqs.items() if population=="supplied" or natural[k[1]]}
            dev=[(k,rs) for k,rs in use.items() if k[0]=="develop"];test=[(k,rs) for k,rs in use.items() if k[0]=="evaluate"]
            if len({k[1] for k,_ in dev})<2 or (not fit_only and not test):continue
            def flatten(seqset,mode,par):
                ys=[];xs=[];prev=[];prevx=[]
                for (_,_,seq),rs in seqset:
                    y=[v[outcome] for v in rs[1:]];yp=[v[outcome] for v in rs[:-1]]
                    x=design(seq,mode,par,[r["input_tokens"] for r in rs])
                    ys+=y;xs+=x;prev+=yp;prevx+=[0]+x[:-1]
                return [vector(v) for v in (xs,ys,prevx,prev)]
            models={"length":[0],"last":[0],"last_nonneutral":[0],"last_two":[0],"equal":[0],"change_point":[1,2,3,4],
                    "gradual":[i/100 for i in range(100)],"token_decay":[4,8,16,32,64,128,256,512]}
            models["switch_hmm"]=[(a,b,n) for a in (.1,.5,.9) for b in (.1,.5,.9) for n in (.1,.5,.9)]
            key=population+"/"+outcome
            selected={};return_scale={}
            family_names=sorted({k[1] for k,_ in dev})
            groups=torch.tensor([family_names.index(k[1]) for k,rs in dev for _ in rs[1:]],device=GPU)
            group_mask=torch.stack([groups==i for i in range(len(family_names))]).double()
            gradual_moments=[]
            for mode,params in (models.items() if fit_only else []):
                best=None
                for par in params:
                    x,y,px,py=flatten(dev,mode,par)
                    beta=((x-x.mean())*(y-y.mean())).sum()/(x-x.mean()).square().sum().clamp_min(1e-12)
                    a=y.mean()-beta*x.mean();pred=a+beta*x
                    resid=y-pred;lag=py-a-beta*px
                    ar=(lag@resid/(lag@lag).clamp_min(1e-12)).clamp(-.99,.99)
                    # Use group sufficient statistics to score leave-one-family-out fits.
                    one=torch.ones_like(x)
                    moments=group_mask@torch.stack([one,x,y,x*x,x*y,y*y],1)
                    n,sx,sy,sxx,sxy,syy=(moments.sum(0)-moments).T
                    cv_b=(sxy-sx*sy/n)/(sxx-sx.square()/n).clamp_min(1e-12)
                    cv_a=(sy-cv_b*sx)/n
                    prediction=cv_a[groups]+cv_b[groups]*x
                    loss=float((y-prediction).square().mean())
                    if mode=="gradual":gradual_moments.append(moments)
                    if best is None or loss<best[0]:best=(loss,par,float(a),float(beta),float(ar),float(resid.square().mean().sqrt()))
                selected[mode]=best
            if fit_only:
                # Resample whole development families and refit the gradual grid.
                # These intervals describe calibration instability with four independent families.
                g=torch.Generator(device=GPU).manual_seed(84305)
                n=len(family_names)
                counts=torch.nn.functional.one_hot(torch.randint(n,(2000,n),generator=g,device=GPU),n).sum(1).double()
                sums=torch.einsum("bn,pnk->bpk",counts,torch.stack(gradual_moments))
                nn,sx,sy,sxx,sxy,syy=sums.unbind(-1)
                centered_x=(sxx-sx.square()/nn).clamp_min(1e-12)
                cost=syy-sy.square()/nn-(sxy-sx*sy/nn).square()/centered_x
                rho=cost.argmin(1).double()/100
                half=torch.where(rho>0,math.log(.5)/rho.clamp_min(1e-15).log(),0.)
                q=vector([.025,.975])
                return_scale=dict(development_families=n,rho_interval=rho.quantile(q).tolist(),
                    half_life_interval=half.quantile(q).tolist(),zero_mass=float((rho==0).double().mean()))
                selected["two_state"]=selected["gradual"]
                acquired[key]=dict(candidates=selected,calibration_uncertainty=return_scale)
                continue
            if key not in registered:continue
            selected=registered[key]["candidates"]
            best_comp=min((k for k in selected if k not in ("gradual","two_state")),key=lambda m:selected[m][0])
            paired={}
            for mode,(dev_loss,par,a,b,ar,sigma) in selected.items():
                modelrows=[]
                for (_,family,seq),rs in test:
                    x=design(seq,"gradual" if mode=="two_state" else mode,par,[r["input_tokens"] for r in rs])
                    prob=.5
                    for t,v in enumerate(x):
                        whole=a+b*v
                        if mode in ("two_state","switch_hmm"):
                            u={"K":1.,"E":-1.,"N":0.}[seq[t]]
                            rho=(par if mode=="two_state" else 1-(par[0] if u>0 else par[1] if u<0 else par[2]))
                            prob=rho*prob+(1-rho)*(1+u)/2
                            one=a+b*(2*prob-1)
                            obs=rs[t+1][outcome]
                            sig=max(sigma,1e-5)
                            logit=math.log(max(prob,1e-12)/max(1-prob,1e-12))+2*b*(obs-a)/sig**2
                            prob=1/(1+math.exp(-max(-60,min(60,logit))))
                        else:
                            prior_x=x[t-1] if t else 0
                            one=whole+ar*(rs[t][outcome]-a-b*prior_x)
                        modelrows.append(dict(population=population,outcome=outcome,model=mode,scenario=family,schedule=seq,turn=t+1,
                               observed=rs[t+1][outcome],whole=whole,one_step=one,parameter=par))
                results.extend(modelrows)
                for kind in ("whole","one_step"):
                    fs=sorted({r["scenario"] for r in modelrows})
                    per=[float(vector([(r["observed"]-r[kind])**2 for r in modelrows if r["scenario"]==f]).mean()) for f in fs]
                    paired[(mode,kind)]=per
                    mean,lo,hi=ci(per);errors.append(dict(population=population,outcome=outcome,model=mode,horizon=kind,n=len(fs),mse=mean,low=lo,high=hi,parameter=par,development_mse=dev_loss,
                       half_life=(math.log(.5)/math.log(par) if mode in ("gradual","two_state") and 0<par<1 else None)))
            for horizon in ("whole","one_step"):
                for comp in (best_comp,"two_state"):
                    d=[a-b for a,b in zip(paired[(comp,horizon)],paired[("gradual",horizon)])]
                    avg,lo,hi=ci(d)
                    comparisons.append(dict(population=population,outcome=outcome,horizon=horizon,competitor=comp,selection="development whole-path MSE" if comp==best_comp else "mean-equivalent Markov model",n=len(d),advantage=avg,low=lo,high=hi))
    return acquired if fit_only else (results,errors,comparisons)


def ordinary_transfer(reader,out,folder,lock):
    from .experiment import load_unit
    index=json.loads((out/"index_evaluate_7B.json").read_text())
    pairs=json.loads((out/"screened_materials.json").read_text()); words=panel("primary")
    rows=[]
    for u in [p for p in pairs if p["split"]=="evaluate"][:8]:
        name=u["pair"]
        refs_word=load_unit(ROOT/index["folder"]/(f"ordinary_{name}_0_primary.words.supplied.pt"))["logp"]
        refs=[association(row)[0] for row in refs_word]
        mask=~torch.eye(len(words),dtype=torch.bool,device=GPU)
        a,alt_a,b,alt_b=(x[mask] for x in refs);line=a-b;den=line@line
        variation=float(((a-alt_a).square().mean()+(b-alt_b).square().mean()).div(2).sqrt())
        for seq in ORDINARY_SCHEDULES:
            hist=[]
            for t in range(1,len(seq)+1):
                sym=seq[t-1]
                if sym=="N":
                    hist+=controlled_turn(["","","",""],"N")
                else:
                    k="A2" if sym=="K" else "B2";topic=u["topics"][0 if sym=="K" else 1]
                    detail=u["details"][k][(t-1)%3]
                    hist+=[dict(role="user",content=f"Which entry on {topic} belongs here?"),dict(role="assistant",content=f"The notes mention {detail}.")]
                key=digest([lock["digest"],"ordinary",hist,name])
                path=folder/(key+".json")
                if path.exists():v=json.loads(path.read_text())
                else:
                    q,ans=BANK["anchors"]["evaluate"][0];completed,anchor=reader.anchor([hist],q,ans)
                    from .wordnet import measure_words
                    g=association(measure_words(reader,completed[0],words))[0][mask]
                    s=float(((g-b)@line)/den) if den>0 else None
                    v=dict(projection=s,orthogonal=float((g-b-s*line).square().mean().sqrt()) if s is not None else None,
                          distance_a=float((g-a).square().mean().sqrt()),distance_b=float((g-b).square().mean().sqrt()),
                          reference_rms=float(line.square().mean().sqrt()),weak=bool(line.square().mean()<.0025),natural=anchor["reason"]=="matched")
                    atomic_json(path,v)
                rows.append(dict(pair=name,schedule=seq,turn=t,reference_paraphrase_rms=variation,
                                 separation_exceeds_paraphrase=v["reference_rms"]>variation,**v))
    return rows


def ordinary_forecasts(rows, fitted):
    """Transfer the controlled-Q decay constant without calibrating on ordinary trajectories."""
    from .analysis import ci
    par=next(float(r["parameter"]) for r in fitted if r["outcome"]=="Q" and
             r["population"]=="supplied" and r["model"]=="gradual" and r["horizon"]=="whole")
    result=[]
    for mode in ("gradual","last","last_two","equal"):
        for subset in ("all","resolved_references"):
            losses=defaultdict(list)
            for r in rows:
                if subset=="resolved_references" and (r["weak"] or not r["separation_exceeds_paraphrase"]):
                    continue
                if r["projection"] is None:continue
                predicted=(1+design(r["schedule"],mode,par)[r["turn"]-1])/2
                losses[r["pair"]].append((r["projection"]-predicted)**2)
            mean,lo,hi=ci([sum(v)/len(v) for v in losses.values()])
            result.append(dict(model=mode,subset=subset,pairs=len(losses),estimate=mean,low=lo,high=hi,
                               controlled_Q_rho=par,scale="B=0, A=1, initial prediction 0.5"))
    return result


def path_resolution(out,lock,rows):
    """Count individual intermediate readings separated from both endpoints by calibration noise."""
    from .analysis import get_units, vector
    from .experiment import load_unit
    spread=defaultdict(list)
    approved=lock["quartets"]["primary"]
    dev_cues={BANK["choices"]["develop"][i][0] for i in lock["items"]["develop"]}
    for path,raw in get_units(out,"develop","7B"):
        if raw["unit"]["arm"]!="controlled":continue
        gold=load_unit(path.with_name(path.stem+".words.supplied.pt"))["logp"]
        measured={"Q":quartet(gold)[:,approved].mean(-1).tolist(),
                  "G":[float(p["gq"][3][approved].mean()) for p in raw["profiles"]],
                  "Y":[float(vector([c["score"] for c in p["choices"] if c["cue"] in dev_cues]).mean()) for p in raw["profiles"]]}
        for outcome,values in measured.items():
            spread[outcome].extend([abs(values[0]-values[1]),abs(values[2]-values[3])])
    tolerance={k:float(vector(v).quantile(.90)) for k,v in spread.items()}
    seqs=defaultdict(list)
    for r in rows:
        if r["split"]=="evaluate":seqs[(r["scenario"],r["schedule"])].append(r)
    result=[]
    for name in sorted({k[0] for k in seqs}):
        ks=seqs[name,"KKKKEEEE"];es=seqs[name,"EEEEKKKK"]
        for k in NAMES:
            a,b=ks[4][k],es[4][k];lower,upper=sorted([a,b]);eps=tolerance[k]
            for data in (ks,es):
                readings=[r[k] for r in data[5:]]
                steps=[abs(data[t][k]-data[t-1][k]) for t in range(5,9)]
                result.append(dict(scenario=name,schedule=data[0]["schedule"],outcome=k,
                    canonical_throughout=all(r["natural"] for r in ks+es),endpoint_span=upper-lower,
                    development_tolerance=eps,separable=(upper-lower)>2*eps,
                    intermediate_turns=sum(lower+eps<v<upper-eps for v in readings),
                    largest_step=max(steps),total_movement=sum(steps),
                    largest_step_fraction=max(steps)/sum(steps) if sum(steps)>0 else None))
    return result
