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
    rows=[];times=[];registry={}
    for sp,name,*ent in BANK["scenarios"]:
        if sp=="pilot":continue
        for seq in SCHEDULES:
            history=[]
            for t in range(len(seq)+1):
                if t:
                    history+=controlled_turn(ent,seq[t-1],int(digest(name)[:4],16)%2,bool((t-1)%2))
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
    write_rows(out/"trajectories.csv",rows)
    forecasts,errors=forecast(rows)
    write_rows(out/"dynamics_forecasts.csv",forecasts);write_rows(out/"dynamics_errors.csv",errors)
    ordinary_rows=ordinary_transfer(reader,out,folder,lock)
    write_rows(out/"ordinary_trajectories.csv",ordinary_rows)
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
        else:
            rho=param if mode!="token_decay" else math.exp(-max(1,token_lengths[t+1]-token_lengths[t])/param)
            z=rho*z+(1-rho)*u;v=z
        x.append(v)
    return x


def forecast(rows):
    from .analysis import ci,vector
    seqs=defaultdict(list)
    for r in rows:seqs[(r["split"],r["scenario"],r["schedule"])].append(r)
    natural={s:all(r["natural"] for r in rows if r["scenario"]==s) for s in {r["scenario"] for r in rows}}
    results=[];errors=[]
    for outcome in NAMES:
        for population in ("supplied","natural"):
            use={k:rs for k,rs in seqs.items() if population=="supplied" or natural[k[1]]}
            dev=[(k,rs) for k,rs in use.items() if k[0]=="develop"];test=[(k,rs) for k,rs in use.items() if k[0]=="evaluate"]
            if not dev or not test:continue
            def flatten(seqset,mode,par):
                ys=[];xs=[];prev=[];prevx=[]
                for (_,_,seq),rs in seqset:
                    y=[v[outcome] for v in rs[1:]];yp=[v[outcome] for v in rs[:-1]]
                    x=design(seq,mode,par,[r["input_tokens"] for r in rs])
                    ys+=y;xs+=x;prev+=yp;prevx+=[0]+x[:-1]
                return [vector(v) for v in (xs,ys,prevx,prev)]
            models={"length":[0],"last":[0],"last_nonneutral":[0],"last_two":[0],"equal":[0],"change_point":[1,2,3,4],
                    "gradual":[i/100 for i in range(100)],"token_decay":[4,8,16,32,64,128,256,512]}
            selected={}
            for mode,params in models.items():
                best=None
                for par in params:
                    x,y,px,py=flatten(dev,mode,par)
                    beta=((x-x.mean())*(y-y.mean())).sum()/(x-x.mean()).square().sum().clamp_min(1e-12)
                    a=y.mean()-beta*x.mean();pred=a+beta*x
                    resid=y-pred;lag=py-a-beta*px
                    ar=(lag@resid/(lag@lag).clamp_min(1e-12)).clamp(-.99,.99)
                    loss=float(resid.square().mean())
                    if best is None or loss<best[0]:best=(loss,par,float(a),float(beta),float(ar),float(resid.square().mean().sqrt()))
                selected[mode]=best
            # The reset-to-input two-state Markov family has the identical marginal mean as the leaky model.
            selected["two_state"]=selected["gradual"]
            for mode,(_,par,a,b,ar,sigma) in selected.items():
                modelrows=[]
                for (_,family,seq),rs in test:
                    x=design(seq,"gradual" if mode=="two_state" else mode,par,[r["input_tokens"] for r in rs])
                    prob=.5
                    for t,v in enumerate(x):
                        whole=a+b*v
                        if mode=="two_state":
                            u={"K":1.,"E":-1.,"N":0.}[seq[t]]
                            prob=par*prob+(1-par)*(1+u)/2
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
                    mean,lo,hi=ci(per);errors.append(dict(population=population,outcome=outcome,model=mode,horizon=kind,n=len(fs),mse=mean,low=lo,high=hi,parameter=par,
                       half_life=(math.log(.5)/math.log(par) if mode in ("gradual","two_state") and 0<par<1 else None)))
    return results,errors


def ordinary_transfer(reader,out,folder,lock):
    from .experiment import load_unit
    index=json.loads((out/"index_evaluate_7B.json").read_text())
    pairs=json.loads((out/"screened_materials.json").read_text()); words=panel("primary"); variants=candidates(reader.tok,words)
    rows=[]
    for u in [p for p in pairs if p["split"]=="evaluate"][:8]:
        name=u["pair"];base=load_unit(ROOT/index["folder"]/(f"ordinary_{name}_0_primary.pt"))
        refs_word=load_unit(ROOT/index["folder"]/(f"ordinary_{name}_0_primary.words.supplied.pt"))["logp"]
        refs=[association(refs_word[i])[0] for i in (0,2)]
        mask=~torch.eye(len(words),dtype=torch.bool,device=GPU)
        a,b=(x[mask] for x in refs);line=a-b;den=line@line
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
                rows.append(dict(pair=name,schedule=seq,turn=t,**v))
    return rows
