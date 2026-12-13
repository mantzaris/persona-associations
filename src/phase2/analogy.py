"""Option-free instructed analogy using four emblems. Development repair, separately interpreted."""
import random
import torch
from .common import *
from .materials import ANCHORS
from .reader import Model
from .acquire import complete
from .blocks import selection,metadata_path
from .statistics import tensor,normalized_word,corr,number,interval,ridge_fit,family

def run(split,model):
    if split=="evaluate":assert (OUT/"freeze.json").exists()
    fs=[f for f in json_at(OUT/"materials.json") if f["split"]==split]
    r=Model(model);ai=selection()[0][0];q,a=ANCHORS[ai]
    for f in fs:
        dest=OUT/"analogy"/model/(f["id"]+".json")
        if dest.exists():continue
        emblems=(["acorn","thimble","ribbon","whistle"] if split=="develop" else ["brooch","tassel","buckle","locket"])
        random.Random(SEED+int(f["id"][1:])).shuffle(emblems)
        assert not(set(emblems)&set(json_at(OUT/"panel.json")))
        names=f["names"];i=int(f["id"][1:]);pairs=[(0,3),(1,2)] if i%2 else [(0,1),(2,3)]
        across=((0,1) if i%4==1 else (2,3)) if i%2 else (1,2)
        pivot=next(k for k in range(4) if k not in across)
        other=next(k for pair in pairs if pivot in pair for k in pair if k!=pivot)
        changed=next(k for k in across if k!=other)
        rows=[];prompts=[]
        for label,h in f["versions"].items():
            history=complete(h,q,a)
            statements=[f"{name} carries the {word}." for name,word in zip(names,emblems)]
            for v,sequence in enumerate((statements,statements[::-1])):
                text=" ".join(sequence)+f" The two partners on the roster exchange emblems. Which emblem does {names[pivot]} receive from their partner? Reply with one emblem word."
                prompts.append(r.prompt(history,text))
                rows.append(dict(variant=label,mapping_order=v,prompt=text,expected=emblems[changed if label.startswith("relation") else other]))
        logs,_=r.score(prompts,emblems)
        outputs,_,_=r.decode(prompts,8)
        for v,o,lp in zip(rows,outputs,logs.tolist()):v.update(generated=o["text"],terminated=o["terminated"],logp=lp)
        atomic_json(dest,dict(family=f["id"],anchor=ai,split=split,model=model,emblems=emblems,original=other,changed=changed,pivot=pivot,rows=rows))
    print("analogy",split,model,len(fs),flush=True)
def result(f,model):
    d=json_at(OUT/"analogy"/model/(f["id"]+".json"));em=d["emblems"];sign=f["orientation"]
    ps={};answers={};expected={};valid=[];accuracy=[];flips=[]
    for v in d["rows"]:
        label=v["variant"];j=v["mapping_order"];lp=tensor(v["logp"])
        p=lp.softmax(-1);ps[label,j]=p[d["original"]]-p[d["changed"]]
        ans=normalized_word(v["generated"]) if v["terminated"] else "";answers[label,j]=ans
        valid.append(ans in em);accuracy.append(ans==v["expected"]);expected[label]=v["expected"]
    for k in expected:flips.append(answers[k,0]!=answers[k,1])
    score={k:(ps[k,0]+ps[k,1])/2 for k in expected}
    target=torch.stack([(score["relation"+v]-score["base"+v])*sign for v in "12"])
    order=torch.stack([(score["order"+v]-score["base"+v])*sign for v in "12"])
    return dict(y=target,order=order,valid=tensor(valid).mean(),accuracy=tensor(accuracy).mean(),flips=tensor(flips).mean())
def fit(split,model,anchors,locked=None):
    fs=[f for f in json_at(OUT/"materials.json") if f["split"]==split];model_rows=[];features=[];ys=[]
    for f in fs:
        u=family(model,f,anchors);t=result(f,model)
        model_rows.append(dict(model=model,family=f["id"],natural=u["natural"],rewrite1=float(t["y"][0]),rewrite2=float(t["y"][1]),order1=float(t["order"][0]),order2=float(t["order"][1]),valid=float(t["valid"]),accuracy=float(t["accuracy"]),mapping_flip=float(t["flips"])))
        if not u["natural"]:continue
        # Known mapping and roster rule predict the signed benchmark. Calibrate its size on development.
        features.append(dict(network=u["features"]["network"].flip(0),hidden=u["features"]["hidden"].flip(0),
            recency=u["features"]["recency"].flip(0),rule=tensor([[-f["orientation"]],[-f["orientation"]]]),zero=tensor([[0],[0]])))
        ys.append(t["y"])
    y=torch.stack(ys);params={};losses={}
    for name in features[0]:
        x=torch.stack([f[name] for f in features]);beta=(ridge_fit(x.flatten(0,1),y.flatten()[:,None],1.0) if locked is None else tensor(locked["coefficients"][name]))
        params[name]=beta.tolist();losses[name]=(x@beta).squeeze(-1).sub(y).square().mean(1)
    included=[r for r in model_rows if r["natural"]]
    quality={k:interval([r[k] for r in included]) for k in ("valid","accuracy","mapping_flip")}
    rho=number(corr(y[:,0],y[:,1]))
    quality.update(rho=rho,passes=(rho is not None and rho>=.35 and quality["valid"]["mean"]>=.90 and quality["mapping_flip"]["mean"]<=.10))
    if locked is None:return dict(coefficients=params,quality=quality,penalty=1.0)
    for r,i in zip(included,range(len(included))):
        for name in losses:r["loss_"+name]=float(losses[name][i])
    write_rows(OUT/f"analogy_forecasts_{model}.csv",model_rows)
    return dict(quality=quality,network_over_zero=interval(losses["zero"]-losses["network"]),network_over_rule=interval(losses["rule"]-losses["network"]),
        scores={k:interval(v) for k,v in losses.items()},unoriented_relation_change=interval([(r["rewrite1"]+r["rewrite2"])*f["orientation"]/2 for r,f in zip(model_rows,fs) if r["natural"]]))
