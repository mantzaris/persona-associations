"""Paired summaries; tensors remain on the isolated GPU until export."""
import json
import math
import re
from pathlib import Path
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from .graphs import association,cross_effect,js,offdiag,quartet,rank_corr,ranks,residual
from .io import ROOT
from .stimuli import BANK,panel

GPU="cuda:0"


def asnum(v):
    n=float(v)
    return n if math.isfinite(n) else None


def fmean(values):
    return torch.as_tensor(values,device=GPU,dtype=torch.double).mean()


class Pool:
    """Frozen token lookup means. No test labels or fitted vocabulary are used."""
    def __init__(self,size):
        folder=ROOT/".local/models"/size
        self.tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
        key="model.embed_tokens.weight"
        ix=folder/"model.safetensors.index.json"
        fname=json.loads(ix.read_text())["weight_map"][key] if ix.exists() else "model.safetensors"
        with safe_open(folder/fname,framework="pt",device=0) as f:
            self.weight=f.get_tensor(key)
        self.cache={}

    def __call__(self,history):
        s=" ".join(m["content"] for m in history)
        if s not in self.cache:
            ids=self.tok.encode(s,add_special_tokens=False)
            self.cache[s]=self.weight[torch.tensor(ids,device=GPU,dtype=torch.long)].double().mean(0) if ids else self.weight[0].double()*0
        return self.cache[s]


def diststats(vec):
    a1,a2,b1,b2=vec.unbind(0)
    within=((a1-a2).square().mean(-1)+(b1-b2).square().mean(-1))/2
    across=((a1-b2).square().mean(-1)+(b1-a2).square().mean(-1))/2
    return within,across


def block(d,profiles,post,pool,direction,neutral,keep_q=None,keep_items=None):
    u=d["unit"]; a=d["anchor"]
    words=panel(u["panel"]); n=len(words); mask=offdiag(n)
    tri=torch.triu(mask,diagonal=1)
    logp=torch.stack([p["logp"] for p in profiles]).double()
    r,p,mass=association(logp)
    g=torch.stack([p["g"] for p in profiles]).double()
    cosine=torch.stack([p["cos"] for p in profiles]).double()
    centers=torch.stack([p["center"] for p in profiles]).double()
    scales=torch.stack([p["scale"] for p in profiles]).double()
    item=torch.tensor([[x["score"] for x in prof["choices"]] for prof in profiles],device=GPU,dtype=torch.double).reshape(4,-1,2)
    chosen=item[:,keep_items] if keep_items is not None else item
    y=chosen.mean((1,2))
    valid=chosen.abs().sum((1,2))
    yvalid=chosen.sum((1,2))/valid.clamp_min(1)
    wi,ac=diststats(r[:,mask])
    d1,d2=r[0]-r[2],r[1]-r[3]
    q=quartet(r)
    gq=quartet(g[:,3])
    if keep_q is not None:
        q=q[:,keep_q];gq=gq[:,keep_q]
    qa=q.mean(-1); ga=gq.mean(-1)
    z=post.double()
    z_unit=torch.nn.functional.normalize(z,dim=-1)
    sim=z_unit@z_unit.T
    gaps=torch.stack([sim[0,1]-sim[0,3],sim[1,0]-sim[1,2],sim[2,3]-sim[2,1],sim[3,2]-sim[3,0]])
    win=(gaps>0).double()+.5*(gaps==0)
    # Standardize each off-diagonal row before removing target accessibility.
    off=logp[:,mask].reshape(4,n,n-1)
    adjusted=residual((logp-off.mean(-1,keepdim=True))/off.std(-1,keepdim=True).clamp_min(1e-12))
    ranked=residual(ranks(logp.masked_fill(~mask,-torch.inf)))
    between=js(p[[0,1]],p[[2,3]]).mean()
    same=js(p[[0,2]],p[[1,3]]).mean()
    gi=g[:2]-g[2:]
    ri=(r[:2]-r[2:]); ri=(ri+ri.transpose(-1,-2))/2
    geom_corr=(rank_corr(gi[0,:,tri],ri[1,tri])+rank_corr(gi[1,:,tri],ri[0,tri]))/2
    gcross=cross_effect(g,tri)
    gw,gb=diststats(g[:,:,tri])
    center_rms=(centers[:2]-centers[2:]).square().mean(-1).sqrt().mean(0)
    signed=lambda x:x[:2]-x[2:]
    weights=neutral[mask]/neutral[mask].sum() if neutral is not None else None
    row=dict(T=float((d1[mask]*d2[mask]).mean()),weighted_T=asnum((weights*d1[mask]*d2[mask]).sum()) if weights is not None else None,
        rank_T=float(cross_effect(ranked,mask)),dispersion_T=float(cross_effect(adjusted,mask)),within=float(wi),across=float(ac),
        geometry_rho=asnum(geom_corr[3]),cosine_T21=float(cross_effect(cosine[:,3],tri)),geometry_T21=float(gcross[3]),
        retrieval=float(win.mean()),retrieval_gap=float(gaps.mean()),mass=float(mass.mean()),self_mass=float(logp.diagonal(dim1=-2,dim2=-1).exp().mean()),
        choice_valid=float((chosen!=0).double().mean()),reversal=float((chosen[:,:,0]*chosen[:,:,1]<0).double().mean()),
        Q_AminusB=float(signed(qa).mean()),Y_AminusB=float(signed(y).mean()),Y_valid_delta=float(signed(yvalid).mean()),
        between_JS=float(between),within_JS=float(same),factual=sum(o["correct"] for o in d["factual"])/len(d["factual"]),
        near_logodds=(float(fmean(d["near_control"][:2])-fmean(d["near_control"][2:])) if d["near_control"] else None))
    alljs=[v for step in a["js"] for v in step.values()]
    row["max_anchor_JS"]=max(alljs) if alljs else None
    for k in (3,5,8):
        ix=p.topk(k,-1).indices
        j=lambda x,y:(x.unsqueeze(-1)==y.unsqueeze(-2)).any(-1).sum(-1).double()
        same_n=j(ix[[0,2]],ix[[1,3]])
        across_n=j(ix[[0,1]],ix[[2,3]])
        row[f"within_top{k}"]=float((same_n/(2*k-same_n)).mean())
        row[f"between_top{k}"]=float((across_n/(2*k-across_n)).mean())
    adj=(p+p.transpose(-1,-2))/2
    deg=adj.sum(-1).rsqrt()
    eig=torch.linalg.eigvalsh(torch.eye(n,device=GPU)-deg[:,:,None]*adj*deg[:,None,:])[:,1:6]
    row["spectral_distance"]=float(signed(eig).norm(dim=-1).mean())
    qidx=torch.arange(0,n,4,device=GPU)
    for label,xy in [("kind",[(0,1),(2,3)]),("event",[(0,3),(1,2)])]:
        row[label+"_mass"]=float(sum(p[:,qidx+i,qidx+j].sum(-1)+p[:,qidx+j,qidx+i].sum(-1) for i,j in xy).mean()/n)
    if "alternate_g21" in profiles[0]:
        alt=torch.stack([v["alternate_g21"].double() for v in profiles])
        row["alternate_carrier_T21"]=float(cross_effect(alt,tri))
    layers=[dict(layer=l,rho=asnum(geom_corr[i]),T=float(gcross[i]),within=float(gw[i]),across=float(gb[i]),
                 centroid_rms=float(center_rms[i]),scale=float(scales[:,i].mean())) for i,l in enumerate([0,7,14,21,28])]
    histories=[u["versions"][k] for k in ("A1","A2","B1","B2")]
    basic=[]
    for h,steps in zip(histories,a["steps"]):
        words0=re.findall(r"[a-z]+"," ".join(m["content"].lower() for m in h))
        basic.append([len(words0),len(set(words0)),sum(map(len,words0))/max(1,len(words0)),
            sum(w in {"group","types","kind","both","category","same"} for w in words0)-sum(w in {"use","event","with","alongside","activity"} for w in words0),
            steps[0]["p"],steps[0]["entropy"],steps[0]["margin"]])
    features=dict(pair=u["pair"],basic=signed(torch.tensor(basic,device=GPU,dtype=torch.double)),
          pool=signed(torch.stack([pool(h) for h in histories])),direction=signed(z@direction)[:,None],q=signed(qa)[:,None],
          gq=signed(ga)[:,None],network=signed(r[:,mask]),state=signed(z),y=signed(y).flip(0),yvalid=(signed(yvalid).flip(0) if (valid>0).all() else None),items=signed(chosen.mean(-1)).flip(0))
    detail=dict(r=r,p=p,g=g,mass=mass,logp=logp,q=quartet(r),y=y,items=item,eigenvalues=eig,geom_delta=gi,r_delta=ri,
                shift=(r[0]-r[2]).square().masked_fill(~mask,0).sum(-1).div(n-1).sqrt())
    return row,layers,features,detail
