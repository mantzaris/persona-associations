import json
import gzip
import torch
import numpy as np
from .common import *
from .blocks import checkpoint,load_arrays
from .statistics import tensor,interval
from .timecourse import SIGNS,STEPS
from persona_associations.graphs import residual,offdiag

def pack(base):
    final=base/"matrices.npz"
    if final.exists() and (base/"records.json.gz").exists():return
    manifest=json_at(base/"complete.json")
    records={k:json_at(base/(k+".json")) for k in manifest["points"]}
    checkpoint(final,**{k:load_arrays(base/(k+".npz"))["logp"] for k in manifest["points"]})
    with (base/"records.json.gz").open("wb") as f, gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0) as out:
        out.write(json.dumps(records,separators=(",",":")).encode())
def collect(split):
    points=[];ends=[];diagnostics=[]
    for base in sorted((OUT/"time").iterdir()):
        m=json_at(base/"complete.json")
        if m["split"]!=split:continue
        pack(base)
        arrays=load_arrays(base/"matrices.npz")
        with gzip.open(base/"records.json.gz","rt") as file:records=json.load(file)
        vec={k:residual(x)[offdiag(len(x))] for k,x in arrays.items()}
        mid=(vec["ref0_1"]+vec["ref0_-1"])/2;gap=vec["ref0_1"]-vec["ref0_-1"]
        def position(x):return 2*((x-mid)@gap)/(gap@gap).clamp_min(1e-12)
        polarity=position(vec["ref1_1"])-position(vec["ref1_-1"])
        kind=m["kind"];fam=m["family"]
        ends.append(dict(kind=kind,family=fam,transfer=float(polarity),norm=float(gap.square().mean().sqrt()),correct=bool(polarity>0)))
        for schedule,u in SIGNS.items():
            prev=0.;prev_t=0;deltas=[]
            for t in (k for k in STEPS if k<=len(u)):
                key=f"{schedule}_{t:02d}";y=float(position(vec[key]));v=records[key]
                points.append(dict(kind=kind,family=fam,schedule=schedule,turn=t,target=y,previous=prev,previous_turn=prev_t,
                    natural=v["anchor"]["matched"],history_digest=v["history_digest"]))
                if prev_t:deltas.append(y-prev)
                prev=y;prev_t=t
            d=tensor(deltas)
            diagnostics.append(dict(kind=kind,family=fam,schedule=schedule,largest_jump=float(d.abs().max()),change_variance=float(d.var(unbiased=False)),final=prev))
    return points,ends,diagnostics

def basis(schedule,t,kind,param):
    if not t:return 0.
    u=tensor(SIGNS[schedule][:t]);ages=torch.arange(t-1,-1,-1,device=GPU)
    if kind=="last":return float(u[-1])
    if kind=="last_k":return float(u[-int(param):].mean())
    if kind=="equal":return float(u.mean())
    if kind in ("exponential","state_space"):
        return float(((1-param)*tensor(param).pow(ages)*u).sum())
    if kind=="switch":
        # A threshold crossing moves the state to one of three discrete levels.
        drive=torch.cumsum(u,0)-torch.cat([torch.zeros(min(int(param),t),device=GPU),torch.cumsum(u,0)[:max(0,t-int(param))]])
        crossed=drive.abs()>=max(1,int(param)//2)
        idx=torch.where(crossed)[0]
        return float(drive[idx[-1]].sign()) if len(idx) else 0.
    raise KeyError(kind)
GRID={"last":[1],"last_k":[2,4,8],"equal":[1],"exponential":[.25,.5,.75,.9,.97],"switch":[2,4,8],"state_space":[.25,.5,.75,.9,.97]}
def vectors(rows,k,p,cache):
    def get(s,t):
        key=(s,t,k,p)
        if key not in cache:cache[key]=basis(s,t,k,p)
        return cache[key]
    x=tensor([get(r["schedule"],r["turn"]) for r in rows])
    prevx=tensor([get(r["schedule"],r["previous_turn"]) for r in rows])
    return x,prevx
def prediction(rows,model,c,cache,mode):
    p,b0,b1,retain=c["parameter"],c["intercept"],c["slope"],c["persistence"]
    x,prev=vectors(rows,model,p,cache)
    out=b0+b1*x
    if mode=="checkpoint":
        observed=tensor([r["previous"] for r in rows]);elapsed=tensor([r["turn"]-r["previous_turn"] for r in rows])
        mask=tensor([r["previous_turn"]>0 for r in rows])
        out=out+mask*retain**elapsed*(observed-(b0+b1*prev))
    return out
def fit(points):
    cache={};models={}
    for kind in ("ordinary","controlled"):
        sub=[r for r in points if r["kind"]==kind];y=tensor([r["target"] for r in sub])
        weights=tensor([1/sum(v["family"]==r["family"] and v["schedule"]==r["schedule"] for v in sub) for r in sub]).sqrt()
        bucket={}
        for model,grid in GRID.items():
            bucket[model]={}
            for mode in ("schedule","checkpoint"):
                best=None
                for p in grid:
                    x,prev=vectors(sub,model,p,cache)
                    for retain in ([0,.5,.8,.95] if mode=="checkpoint" else [0]):
                        # State space models the residual as an AR(1) plus observation noise, with a fixed Kalman gain.
                        gains=[.25,.5,.75] if model=="state_space" and mode=="checkpoint" else [1.]
                        for gain in gains:
                            elapsed=tensor([r["turn"]-r["previous_turn"] for r in sub])
                            correction=gain*retain**elapsed*tensor([r["previous_turn"]>0 for r in sub])
                            target=y-correction*tensor([r["previous"] for r in sub])
                            mat=torch.stack([1-correction,x-correction*prev],1)
                            beta=torch.linalg.lstsq(mat*weights[:,None],target*weights).solution
                            err=float(((mat@beta-target).square()*weights.square()).mean())
                            if best is None or err<best[0]:
                                best=(err,dict(parameter=p,intercept=float(beta[0]),slope=float(beta[1]),persistence=retain,gain=gain))
                bucket[model][mode]=best[1]
        models[kind]=bucket
    return models
def report(points,models):
    rows=[];errors=[];cache={}
    for kind,bank in models.items():
        sub=[r for r in points if r["kind"]==kind];y=tensor([r["target"] for r in sub])
        for mode in ("schedule","checkpoint"):
            for model,params in bank.items():
                c=params[mode];pred=prediction(sub,model,c,cache,"schedule")
                if mode=="checkpoint":
                    assimilated=prediction(sub,model,c,cache,mode)
                    pred=pred+c["gain"]*(assimilated-pred)
                for r,v,l in zip(sub,pred.tolist(),(pred-y).square().tolist()):
                    rows.append(dict(**r,forecast=model,mode=mode,prediction=v,loss=l))
                for fid in sorted({r["family"] for r in sub}):
                    sched=[]
                    for s in SIGNS:
                        ix=[j for j,r in enumerate(sub) if r["family"]==fid and r["schedule"]==s]
                        sched.append((pred[ix]-y[ix]).square().mean())
                    errors.append(dict(kind=kind,mode=mode,forecast=model,family=fid,loss=float(torch.stack(sched).mean())))
    return rows,errors
