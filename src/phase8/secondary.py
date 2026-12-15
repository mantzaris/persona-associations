"""Secondary prediction, sampling, concentration, single-history and distractor experiments."""
from .inference import *


def describe(pred,y,eps=1e-8):
    v=cos(pred,y)
    if v.ndim==2:v=v.mean(1)
    return dict(n=len(v),cosine=interval(v,530),accuracy=interval(orient(v,eps),531))


def packed(m):
    p=load_arrays(OUT/"operators"/(m+".npz"))
    return p,pick(p,"graph"),pick(p,"global"),pick(p,"ridge")


def restrict(p,ss,tt):
    return torch.stack([p[:,2*w:2*w+2][:,:,ids][:,:,:,ids] for w,ids in enumerate((ss,tt))],1)


def descriptive(m,z,ids,fs,phase):
    pack,g,gl,r=packed(m);eps=read(OUT/"precision"/m/"tolerance.json")["tolerance"] if phase=="fresh" else 1e-8
    metrics_,sim,signed,x,y=metrics(m,z,ids,pack)
    groups=[]
    for k in (2,4,8,16,32):
        # Retain exact four-family topic-category blocks wherever possible. Larger pools relax matching explicitly.
        if phase=="fresh":
            if k<=4:levels=[("author_anchor_bookend_suffix_domains",lambda f:f["block"])]
            else:levels=[("author_anchor_bookend_suffix",lambda f:(f["source"],f["anchor"],f["bookend"],f["suffix"])),
                         ("author_anchor_bookend",lambda f:(f["source"],f["anchor"],f["bookend"])),
                         ("author_anchor",lambda f:(f["source"],f["anchor"]))]
        else:levels=[("schedule_mod16",lambda f:f["index"]%16),("schedule_mod4",lambda f:f["index"]%4),("matched_anchor",lambda f:f["index"]%2)]
        for label,key in levels:
            by={}
            for i,f in enumerate(fs):by.setdefault(key(f),[]).append(i)
            blocks=[tensor(v[j:j+k],torch.long) for v in by.values() for j in range(0,len(v)-k+1,k)]
            if not blocks:continue
            scores=[retrieval(sim[b][:,b],eps) for b in blocks]
            summary={q:interval(torch.stack([r[q].mean() for r in scores]),538) for q in scores[0]}
            groups.append(dict(k=k,matching=label,blocks=len(blocks),top1=summary["top1"]["mean"],top1_lo=summary["top1"]["lo"],
                top1_hi=summary["top1"]["hi"],top2=summary["top2"]["mean"],mrr=summary["mrr"]["mean"],excess=summary["excess"]["mean"],
                bits=fano(summary["top1"]["mean"],k)))
            break
    # Coarse-grained temperature fit uses local cue/response support and a single complement.
    ss,tt=partitions()[0];base=refs(m)["a"][:64,:64]
    def beta(p,neutral):
        p=torch.cat((p,(1-p.sum(-1,keepdim=True)).clamp_min(0)),-1)
        u=torch.cat((neutral,(1-neutral.sum(-1,keepdim=True)).clamp_min(0)),-1)
        grid=torch.linspace(.35,2.4,83,device=GPU,dtype=torch.float64)
        temp=(u.clamp_min(1e-40).log()[None]*grid[:,None,None]).softmax(-1)
        # Average Bhattacharyya agreement with the measured row including its own complement.
        score=torch.einsum("fhij,bij->fhb",p.sqrt(),temp.sqrt())
        which=score.argmax(-1)
        return grid[which],temp[which][...,:-1],score.gather(-1,which[:,:,None]).squeeze(-1)/p.shape[-2]
    s=z[:,0];t=z[:,1];bs,pr,fit=beta(s,base[ss][:,ss]);bt,pt,fit_t=beta(t,base[tt][:,tt])
    _,p0,ok=archive(m,6);train=restrict(p0[ok],ss,tt)
    bs0,*_=beta(train[:,0],base[ss][:,ss]);bt0,*_=beta(train[:,1],base[tt][:,tt])
    dx=bs0[:,0]-bs0[:,1];dy=bt0[:,0]-bt0[:,1]
    scale=(dx@dy)/(dx@dx).clamp_min(1e-80)
    tangent=neutral_basis(pack["t"],base,"temperature")
    # Exact unit-temperature derivative for each local target row (including complement).
    v=base[tt][:,tt];u=torch.cat((v,(1-v.sum(-1,keepdim=True)).clamp_min(1e-30)),-1)
    dl=.5*v.sqrt()*(v.clamp_min(1e-30).log()-(u*u.clamp_min(1e-30).log()).sum(-1,keepdim=True))
    off=~eye(32).bool();yp=(bs[:,0]-bs[:,1])[:,None]*scale*dl[off]
    temp=dict(delta_beta_correlation=float(torch.corrcoef(torch.stack((bs[:,0]-bs[:,1],bt[:,0]-bt[:,1])))[0,1].nan_to_num()),
        mean_source_historical_fit=float(fit.mean()),mean_target_fit=float(fit_t.mean()),predicted=describe(yp,y),
        beta_grid=[.35,2.4,83],archived_source_target_slope=float(scale),coarse_complement=True)
    # One anonymous target history enters each call. Its complementarily ordered target is unavailable to the decision.
    src0=base[ss][:,ss].sqrt()[off];dst0=base[tt][:,tt].sqrt()[off]
    train_s=train[:,0].sqrt()[:,:,off]-src0;train_t=train[:,1].sqrt()[:,:,off]-dst0
    a,b=train_s.flatten(0,1),train_t.flatten(0,1)
    mu,nu=a.mean(0),b.mean(0);ll,rr=ridge_factors(a-mu,b-nu,.3)
    src=s.sqrt()[:,:,off]-src0;tar=t.sqrt()[:,:,off]-dst0
    refs_=(src-mu)@ll@rr+nu
    single=[]
    for o in (0,1):
        distance=(refs_-tar[:,o,None,:]).square().mean(-1)
        single.append(orient(distance[:,1-o]-distance[:,o],1e-16))
    # Finite responses are sampled from the exact named-and-other law independently for each arm and cue.
    budgets=[];gen=rng(500+MODELS.index(m));law=torch.cat((z,(1-z.sum(-1,keepdim=True)).clamp_min(0)),-1)
    for budget in (1,4,16,64,256):
        replicates=[]
        for j in range(8):
            counts=[]
            for chunk in law.reshape(-1,33).split(1024):
                draws=torch.multinomial(chunk,budget,replacement=True,generator=gen)
                bins=chunk.new_zeros(chunk.shape).scatter_add_(1,draws,torch.ones_like(draws,dtype=chunk.dtype))
                counts.append(bins[:,:-1]/budget)
            measured=torch.cat(counts).reshape_as(z)
            xx=(measured[:,0,0].sqrt()-measured[:,0,1].sqrt())[:,off]
            yy=(measured[:,1,0].sqrt()-measured[:,1,1].sqrt())[:,off]
            angle_=cos(graph_predict(xx,g,len(pack["t"])),yy)
            replicates.append(orient(angle_,eps))
        vals=torch.stack(replicates).mean(0)
        budgets.append(dict(budget=budget,**interval(vals,541)))
    # Deletion removes entire matchings in magnitude order, retaining all remaining signed links.
    deletion=[]
    for frac in (0.,.25,.5,.75,1.):
        w=g["weights"].clone();cut=int(len(w)*frac)
        w[w.abs().argsort(descending=True)[:cut]]=0
        v=cos(graph_predict(x,g,len(pack["t"]),weights=w),y)
        deletion.append(dict(fraction=frac,removed_layers=cut,agreement=float(v.mean()),accuracy=float(orient(v,eps).mean())))
    return dict(retrieval=groups,temperature=temp,single_history=interval(torch.stack(single).mean(0),539),finite=budgets,deleted=deletion)


def aggregation(m,p):
    _,train,ok=archive(m,6);d=contrast(train[ok]);q=contrast(p)
    cfg=read(OUT/"development.json")["models"][m]["selection"]
    a=refs(m)["a"][:64,:64];views=[]
    for ss,tt in partitions():
        s,t=coordinates(ss,"off"),coordinates(tt,"off")
        x,y=matrices(d,s,t);xx,yy=matrices(q,s,t)
        par=cfg["graph"]
        g=fit_graph(x,y,a.flatten()[s],a.flatten()[t],par["k"],par["layers"])
        pred=graph_predict(xx,g,len(t))
        views+=list(cos(pred,yy.flip(1)).unbind(1))
    out={}
    for n in (1,2,4,8,16):
        v=torch.stack(views[:n]).mean(0);out[str(n)]=dict(cosine=interval(v,540),accuracy=interval(orient(v),541))
    return out


def run(args,device):
    phase=args[0];out={}
    for m in MODELS:
        if phase=="historical":
            fs,p,ok=archive(m,7);fs=[f for f,b in zip(fs,ok.tolist()) if b];p=p[ok]
            ids=[f["id"] for f in fs];z=restrict(p,*partitions()[0]);pfull=p
        else:
            design=read(OUT/"design.json");ids=design["assigned"];z,ok,_=observations(m,ids)
            ids=[i for i,b in zip(ids,ok.tolist()) if b];z=z[ok]
            by={f["id"]:f for f in read(DATA/"families.json")};fs=[by[i] for i in ids]
            _,pfull=full_cohort(m,"core")
        out[m]=descriptive(m,z,ids,fs,phase)
        out[m]["view_aggregation"]=aggregation(m,pfull)
        if phase=="fresh":
            more={};base=read(OUT/"design.json")
            for lane in ("different","within"):
                ids=base[lane];z,b,_=observations(m,ids,lane);std,c,_=observations(m,ids)
                ok=b&c;keep=[i for i,v in zip(ids,ok.tolist()) if v]
                pa,g,gl,rr=packed(m)
                def score(zz):
                    out=metrics(m,zz[ok],keep,pa)[0]
                    diag=zz[ok].diagonal(dim1=-2,dim2=-1)
                    return out,diag.mean((1,2,3)),(diag[:,:,0]-diag[:,:,1]).abs().mean((1,2))
                u,di,dy=score(z);v,dj,dz=score(std)
                more[lane]=dict(assigned=len(ids),eligible=len(keep),self_probability=interval(di,546),unrestricted_self=interval(dj,546),
                    self_change=interval(di-dj,546),absolute_self_delta=interval(dy,546),unrestricted_absolute_self_delta=interval(dz,546),
                    cosine=interval(u["graph"],546),unrestricted_cosine=interval(v["graph"],546),difference=interval(u["graph"]-v["graph"],546))
            out[m]["paired_prompt_controls"]=more
        print(m,phase,out[m]["single_history"],flush=True)
    put(OUT/("secondary_"+phase+".json"),dict(device=device,models=out))
