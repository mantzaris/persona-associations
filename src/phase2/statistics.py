"""Family-level estimands. All reductions, uncertainty and fits run on the isolated Ada."""
import re
import torch
from persona_associations.graphs import association,residual,offdiag,quartet,rank_corr
from .common import *
from .blocks import metadata_path,unit_path,load_arrays

def tensor(x):return torch.as_tensor(x,device=GPU,dtype=torch.float64)
def interval(x,seed=SEED):
    x=tensor(x).reshape(-1);x=x[torch.isfinite(x)]
    if not x.numel():return dict(n=0,mean=None,lo=None,hi=None)
    if x.numel()==1:return dict(n=1,mean=float(x[0]),lo=None,hi=None)
    gen=torch.Generator(device=GPU).manual_seed(seed)
    ix=torch.randint(len(x),(10000,len(x)),device=GPU,generator=gen)
    lo,hi=x[ix].mean(1).quantile(tensor([.025,.975])).tolist()
    return dict(n=len(x),mean=float(x.mean()),lo=lo,hi=hi)
def corr(x,y):
    x=x.flatten().double();y=y.flatten().double();x=x-x.mean();y=y-y.mean()
    d=x.norm()*y.norm()
    return (x@y)/d if d>1e-15 else x.new_tensor(float("nan"))
def number(v):
    return float(v) if torch.isfinite(v) else None
def normalized_word(text):
    s=text.strip().lower()
    m=re.fullmatch(r"([a-z]+)[.!]?",s)
    return m.group(1) if m else ""
def behavior(records):
    # Each item branches from the same factual exchange. Retain open responses outside the two scored words.
    logs=tensor([r["logp"] for r in records])
    free=logs[:,:2].exp()
    closed=logs[:,2:].softmax(-1)
    texts=[[normalized_word(t) if end else "" for t,end in zip(r["generated"],r["terminated"])] for r in records]
    valid=tensor([[bool(t) for t in row] for row in texts])
    order=tensor([row[2]!=row[3] for row in texts])
    choices=tensor([[row[k] in (r["left"],r["right"]) for k in (2,3)] for row,r in zip(texts,records)])
    return dict(open=free.diff(dim=2).neg().squeeze(2).mean(),closed=(2*closed[:,:,0]-1).mean(),
        order_flip=order.mean(),score_flip=(closed[:,0].argmax(1)!=closed[:,1].argmax(1)).double().mean(),
        free_agree=tensor([bool(t[0]) and t[0]==t[1] for t in texts]).mean(),free_valid=valid[:,:2].mean(),closed_valid=choices.mean(),
        open_mass=free.sum(-1).mean(),closed_mass=logs[:,2:].exp().sum(-1).mean(),
        order_score_mad=(closed[:,0,0]-closed[:,1,0]).abs().mean())
def graph_metrics(p,q):
    from .network import community,node_metrics
    n=len(p);mask=offdiag(n);top_1=(p.argmax(1)==q.argmax(1)).double().mean()
    ki=min(5,n-1);pi=p.topk(ki,1).indices;qi=q.topk(ki,1).indices
    overlap=(pi[:,:,None]==qi[:,None,:]).any(-1).double().mean()
    si,pr,e=node_metrics(p);sj,qr,f=node_metrics(q)
    fied=[];cl=[]
    for mat in (p,q):
        w=(mat+mat.T)/2;d=w.sum(1).rsqrt()
        fied.append(torch.linalg.eigvalsh(torch.eye(n,device=GPU)-d[:,None]*w*d[None,:]))
        # Onnela geometric mean of triangle intensities, symmetric strongest-five skeleton.
        keep=torch.zeros_like(w,dtype=torch.bool).scatter_(1,mat.topk(ki,1).indices,True)
        keep=keep|keep.T;degree=keep.sum(1)
        w=(w/w.max()).pow(1/3)*keep
        cl.append(((w@w@w).diagonal()/(degree*(degree-1)).clamp_min(1)).mean())
    cp,cq=community(p),community(q)
    co=lambda g:g[:,None]==g[None,:]
    alt=community(p,SEED+1)
    return dict(leader_agreement=float(top_1),top5_overlap=float(overlap),rank_spearman=float(rank_corr(p.masked_select(mask).reshape(n,-1),q.masked_select(mask).reshape(n,-1)).mean()),
        entropy_A=float(e.mean()),entropy_B=float(f.mean()),incoming_l1=float((si-sj).abs().mean()),pagerank_l1=float((pr-qr).abs().sum()),
        normalized_laplacian_rms=float((fied[0]-fied[1]).square().mean().sqrt()),clustering_A=float(cl[0]),clustering_B=float(cl[1]),
        comembership_agreement=float((co(cp)[mask]==co(cq)[mask]).double().mean()),community_seed_agreement=float((co(cp)[mask]==co(alt)[mask]).double().mean()),
        community_count_A=int(cp.max()+1),community_count_B=int(cq.max()+1))
def family(model,f,anchors,graphs=False):
    fid=f["id"];order=["base1","relation1","order1","base2","relation2","order2"]
    data=[];stats=[];grows=[];geometry_rows=[];features=[];outcomes=[];reliability=[];qualified=[]
    for ai in anchors:
        meta=json_at(metadata_path(model,fid,ai));obs=meta["observations"];qualified.append(meta["matched"])
        arrays=[load_arrays(unit_path(model,fid,ai,k)) for k in order]
        total=meta["concepts"];logs=torch.stack([v["logp"] for v in arrays]).reshape(2,3,total,total)
        geom=torch.stack([v["geometry"] for v in arrays]).reshape(2,3,4,32,32).double()
        proj=torch.stack([v["projection"] for v in arrays]).reshape(2,3,4,4,48).double()
        for m in [n for n in (32,64,128,256) if n<=total]:
            r,p,mass=association(logs[:,:,:m,:m]);mask=offdiag(m)
            d=r[:,1:]-r[:,:1];dt=(d[0]*d[1])[:,mask].mean(1)
            raw=logs[:,1:,:m,:m]-logs[:,:1,:m,:m]
            single=(d**2)[:,:,mask].mean((0,2))
            stat=dict(model=model,family=fid,anchor=ai,m=m,natural=meta["matched"],relation=float(dt[0]),order=float(dt[1]),D=float(dt[0]-dt[1]),
                    raw_D=float((raw[0]*raw[1])[:,mask].mean(1).diff().neg()[0]),relation_energy=float(single[0]),order_energy=float(single[1]),
                    mass=float(mass.mean()),min_mass=float(mass.min()))
            if graphs:
                for j,arm in enumerate(("relation","order"),1):
                    row=graph_metrics(p[:,0].mean(0),p[:,j].mean(0))
                    grows.append(dict(model=model,family=fid,anchor=ai,m=m,arm=arm,**row))
            stats.append(stat)
            if m!=32:continue
            # Summarize predictive features on the opposite writing pass, oriented by the registered sign.
            ori=f["orientation"];delta=d[:,0]*ori;dv=(proj[:,1]-proj[:,0])*ori
            gdelta=(geom[:,1]-geom[:,0])*ori
            netq=quartet(delta).mean(1)
            pres=p.mean(0)
            bez=[behavior(obs[k]["behavior"]) for k in order]
            br={key:torch.stack([b[key] for b in bez]).reshape(2,3) for key in bez[0]}
            bind=[obs[k]["binding"] for k in order]
            bindacc=tensor([int(tensor(z["logp"]).argmax())==z["correct"] for z in bind]).mean()
            target=torch.stack([(br[k][:,1]-br[k][:,0])*ori for k in ("open","closed")],1)
            feats=[]
            for v in range(2):
                # Name movement is exact; recency uses name identity at the final changed slot.
                names=f["names"];h0=f["versions"]["base"+str(v+1)][1]["content"];h1=f["versions"]["relation"+str(v+1)][1]["content"]
                ranked0=sorted(names,key=h0.index);ranked1=sorted(names,key=h1.index)
                rec=tensor([ranked1.index(name)-ranked0.index(name) for name in names])*ori/3
                qfeatures=torch.cat([netq[v:v+1],quartet(delta[v])[:4],delta[v,mask].square().mean().sqrt()[None]])
                feats.append(dict(lexical=tensor([0.]),recency=rec,network=qfeatures,hidden=dv[v,2,1,:8],signed=netq[v:v+1]))
            features.append(feats);outcomes.append(target)
            reliability.append({k:vv.mean() for k,vv in br.items()}|{"binding_accuracy":bindacc})
            tri=torch.triu(mask,1)
            for li,l in enumerate(([7,14,21,28] if model=="qwen" else [8,16,24,32])):
                sym=(delta+delta.transpose(-1,-2))/2
                xc=geom[:,0,li];yc=geom[:,1,li]
                def kernel(z):
                    return (z-z.mean(-1,keepdim=True)-z.mean(-2,keepdim=True)+z.mean((-2,-1),keepdim=True))/2
                gx,gy=kernel(xc),kernel(yc)
                cka=((gx*gy).sum((1,2))/(gx.norm(dim=(1,2))*gy.norm(dim=(1,2)))).mean()
                eigen=torch.linalg.eigvalsh(gx).clamp_min(0)
                x=gdelta[:,li,tri];y=sym[:,tri].flip(0)
                geometry_rows.append(dict(model=model,family=fid,anchor=ai,layer=l,
                    rho=float(rank_corr(x,y).mean()),same_pass_rho=float(rank_corr(x,sym[:,tri]).mean()),cue_geometry_repeat=number(corr(x[0],x[1])),
                    network_repeat=number(corr(sym[0,tri],sym[1,tri])),symmetric_energy=float(sym.square().sum()/delta.square().sum().clamp_min(1e-15)),cka=float(cka),shape_rms=float(x.square().mean().sqrt()),
                    retained_2d=float((eigen[:,-2:].sum(1)/eigen.sum(1)).mean()),
                    xy=float((x*y).mean()),xx=float(x.square().mean()),yy=float(y.square().mean()),
                    **{s:float(dv[:,li,j].square().sum(-1).mean().sqrt()) for j,s in enumerate(("context_displacement","answer_displacement","end_displacement","cue_centroid_displacement"))}))
            data.append(torch.stack([dt[0],dt[1],dt[0]-dt[1],(quartet(d[:,0])-quartet(d[:,1])).mean()*ori]))
    flat=torch.stack(data).mean(0)
    feat={k:torch.stack([torch.stack([pas[k] for pas in pair]) for pair in features]).mean(0) for k in features[0][0]}
    return dict(id=fid,natural=all(qualified),anchor_eligible=qualified,metrics=flat,stats=stats,graphs=grows,geometry=geometry_rows,
                features=feat,y=torch.stack(outcomes).mean(0),quality={k:torch.stack([v[k] for v in reliability]).mean() for k in reliability[0]})
def ridge_fit(x,y,lam):
    # No intercept: a zero signed contrast predicts zero; feature scaling uses development rows only.
    s=x.square().mean(0).sqrt().clamp_min(1e-7);a=x/s
    coef=torch.linalg.solve(a.T@a+lam*len(a)*torch.eye(a.shape[1],device=GPU,dtype=a.dtype),a.T@y)/s[:,None]
    return coef
MODELIST=("zero","lexical","recency","signed","hidden","network","combined")
def design(u,name):
    if name=="combined":return torch.cat([u["features"][j] for j in ("recency","network","hidden")],-1).flip(0)
    if name=="zero":return torch.zeros(2,1,device=GPU,dtype=torch.double)
    return u["features"][name].flip(0)
def train(dev):
    y=torch.stack([u["y"] for u in dev]);models={};cv={}
    for name in MODELIST:
        x=torch.stack([design(u,name) for u in dev])
        losses=[];grid=[.01,.1,1.,10.]
        for lam in grid:
            fold=[]
            for i in range(len(dev)):
                trainmask=torch.arange(len(dev),device=GPU)!=i
                b=ridge_fit(x[trainmask].flatten(0,1),y[trainmask].flatten(0,1),lam)
                if name=="signed":b=b.clamp_min(0)
                fold.append((x[i]@b-y[i]).square().mean(0))
            losses.append(torch.stack(fold).mean(0))
        val=torch.stack(losses);idx=val.argmin(0);coef=[]
        for j in range(2):
            b=ridge_fit(x.flatten(0,1),y.flatten(0,1)[:,j:j+1],grid[int(idx[j])])[:,0]
            coef.append(b.clamp_min(0) if name=="signed" else b)
        models[name]=dict(coef=torch.stack(coef,1).tolist(),ridge=[grid[k] for k in idx.tolist()])
        cv[name]=val.gather(0,idx[None,:]).flatten().tolist()
    return models,cv
def quality(dev):
    ans={k:float(torch.stack([u["quality"][k] for u in dev]).mean()) for k in dev[0]["quality"]}
    y=torch.stack([u["y"] for u in dev]);raw=[number(corr(y[:,0,j],y[:,1,j])) for j in range(2)]
    for j,k in enumerate(("open","closed")):
        nominal=(ans["free_valid"]>=.9 and ans["free_agree"]>=.5 and ans["open_mass"]>=.01) if j==0 else (ans["closed_valid"]>=.9 and ans["order_flip"]<=.10)
        ans[k+"_rho"]=raw[j];ans[k+"_passes"]=bool(nominal and raw[j] is not None and raw[j]>=.35)
    return ans
