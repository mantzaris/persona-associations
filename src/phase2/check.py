import json
import torch
from .common import *
from .materials import ANCHORS
from .reader import Model,forms
from .blocks import selection,load_arrays,unit_path
from .acquire import complete
from persona_associations.model import association_prompt
from persona_associations.graphs import residual,offdiag,association,theory

def standard(reader,h,words):
    """Ordinary teacher forcing on independent, left-padded full sequences. No branched masks."""
    rows=[];path=[]
    for i,cue in enumerate(words):
        prefix=reader.prompt(h,association_prompt(cue))
        for j,w in enumerate(words):
            for text in forms(w):
                ids=reader.enc(text)
                rows.append(prefix+ids);path.append((i,j,ids+[reader.end]))
    result=torch.zeros(len(words),len(words),4,device=GPU,dtype=torch.double)
    for b in range(0,len(rows),32):
        paths=path[b:b+32];ids,mask=reader._batch(rows[b:b+32])
        steps=max(len(z) for _,_,z in paths)
        out=reader.net(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0),use_cache=False,logits_to_keep=steps).logits.float().log_softmax(-1)
        for k,(i,j,z) in enumerate(paths):
            result[i,j,(b+k)%4]=out[k,-len(z):].gather(1,torch.tensor(z,device=GPU)[:,None]).sum()
    return result.logsumexp(-1)

def numerical(model):
    reader=Model(model);words=json_at(OUT/"panel.json")[:8]
    families=json_at(OUT/"materials.json")[:2];ai=selection()[0][0];rows=[];cond=[]
    for f in families:
        mats={k:[] for k in ("direct","packed","single")}
        for k in ("base1","relation1","order1","base2","relation2","order2"):
            h=complete(f["versions"][k],*ANCHORS[ai])
            prompts=[reader.prompt(h,association_prompt(w)) for w in words]
            mats["direct"].append(standard(reader,h,words))
            for key,width in (("packed",8),("single",1)):
                mats[key].append(reader.score(prompts,words,batch_size=width)[0])
            err=mats["packed"][-1]-mats["direct"][-1]
            cond.append(dict(family=f["id"],arm=k,mean_abs_log_difference=float(err.abs().mean()),max_abs_log_difference=float(err.abs().max())))
        for k,l in mats.items():
            r=residual(torch.stack(l)).reshape(2,3,8,8);d=r[:,1:]-r[:,:1]
            t=(d[0]*d[1])[:,offdiag(8)].mean(1)
            rows.append(dict(family=f["id"],backend=k,relation=float(t[0]),order=float(t[1]),D=float(t[0]-t[1])))
    atomic_json(OUT/f"numerical_{model}.json",dict(anchor=ai,concepts=words,comparisons=cond,estimands=rows))

def verify():
    obs=read_rows(OUT/"anchor_effects.csv");rows=[]
    for m in ("qwen","phi"):
        for r in [r for r in obs if r["model"]==m and r["m"]=="32"][::17]:
            fid=r["family"];i=int(r["anchor"]);logs=torch.stack([load_arrays(unit_path(m,fid,i,k))["logp"][:32,:32] for k in ("base1","relation1","order1","base2","relation2","order2")]).double()
            mask=offdiag(32);c,t=torch.where(mask)
            # Independent dummy-coded solve instead of the closed-form missing-diagonal residual.
            X=torch.cat((torch.ones(len(c),1,device=GPU),torch.nn.functional.one_hot(c,32)[:,1:],torch.nn.functional.one_hot(t,32)[:,1:]),1).double()
            y=logs[:,mask].T;z=(y-X@torch.linalg.lstsq(X,y).solution).T
            effect=(z[1]-z[0])@(z[4]-z[3])-(z[2]-z[0])@(z[5]-z[3])
            err=abs(float(effect/992)-float(r["D"]));assert err<1e-9
            rows.append(dict(model=m,family=fid,anchor=i,error=err))
    fixture=theory()
    atomic_json(OUT/"independent_checks.json",dict(dummy_coded_cases=rows,smooth_equals_staggered=fixture["smooth"]==fixture["jump"],algebra=fixture["checks"]))
def run(stage,opts,device):
    if opts and opts[0] in ("qwen","phi"):return numerical(opts[0])
    verify()
