"""Equal-rank, equal-information pooling comparisons and disaggregated self effects."""
from .development import *
from phase6.graph import communities
from phase7.structure import thresholds
from phase7.observer import forecast,preprocess,split_views,measures


def pooled_basis(labels,sign,idx,n):
    b=onehot(labels[idx],n)*sign[idx,None]
    return b/b.norm(dim=0,keepdim=True).clamp_min(1)


def pool_metrics(x,y,xh,yh,labels,sign,s,t,a,rank=8):
    n=64
    bs=pooled_basis(labels,sign,s,n);bt=pooled_basis(labels,sign,t,n)
    xs,yt=x@bs,y@bt
    r=fit_ridge(xs,yt,.30,rank)
    z=((xh@bs)@r["l"]@r["r"])@bt.T
    cosines=angle(z,yh)
    unsigned=bs.abs();mass=xh.abs()@unsigned
    support=mass>1e-30
    cancellation=1-(xh@bs).abs()/mass.clamp_min(1e-40)
    signbalance=((xh.sign()@bs).abs()/unsigned.sum(0).clamp_min(1))[support].mean()
    energy=(xh@bs).square().sum(-1)/xh.square().sum(-1).clamp_min(1e-60)
    proj=xh@bs
    shared=(proj[:,0]*proj[:,1]).sum()/((xh[:,0]*xh[:,1]).sum().clamp_min(1e-60))
    eig=torch.linalg.svdvals(xs.flatten(0,1))
    ev=eig.square();p=ev/ev.sum().clamp_min(1e-80);eff=torch.special.entr(p).sum().exp()
    active=eig>eig[0]*1e-9
    neutral=a.flatten()[s].sqrt()
    occupancy=bs.abs().sum(0)>0;dst=bt.abs().sum(0)>0
    return cosines,dict(dimension=n,operator_rank=rank,source_supported=int(occupancy.sum()),unsupported_target=int((dst&~occupancy).sum()),
        effective_rank=float(eff),condition=float(eig[0]/eig[active][-1]),within_block_sign_agreement=float((1+signbalance)/2),
        cancellation=float(cancellation[support].mean()),captured_energy=float(energy.mean()),cross_wording_energy=float(shared),
        neutral_relative_error=float((neutral-neutral@bs@bs.T).norm()/neutral.norm()),mean_cosine=float(cosines.mean()),
        order_accuracy=float(orient(cosines).mean()),coefficient_bytes=(r["l"].numel()+r["r"].numel())*8,
        support_bytes_packed=4096*7//8)


def randomized_labels(a,seed,matched,base):
    g=rng(4000+seed);n=len(a)
    feature=(a.sum(0)+a.sum(1)).argsort(stable=True)
    if matched:
        slices=feature.reshape(8,8)
        p=arange(n).clone()
        p[slices]=slices.gather(1,torch.rand(8,8,device=GPU,generator=g).argsort(1))
    else:p=torch.randperm(n,device=GPU,generator=g)
    u,v=base
    return (u[p,None]*8+v[p][None,:]).flatten()


def populations(m,d,q,s,t,a):
    x,y=matrices(d,s,t);xh,yh=matrices(q,s,t)
    book=load_arrays(V7/"population"/(m+".npz"))
    u=book["co_dc_8_u"].argmax(1);v=book["co_dc_8_v"].argmax(1)
    z=d.flatten(2);train=z.flatten(0,1)
    span=torch.linalg.svd(train-train.mean(0),full_matrices=False).Vh[:12].T
    signs=span[:,0].sign();signs[signs==0]=1
    same=torch.ones_like(signs)
    labels=[("neutral_coblock",(8*u[:,None]+v[None,:]).flatten(),same)]
    un=communities(a,8,"directed",352)
    labels.append(("neutral_degree_corrected",(8*un[:,None]+un[None,:]).flatten(),same))
    uc=cluster(unit(span.reshape(64,64,-1).flatten(1)),8,354)
    vc=cluster(unit(span.reshape(64,64,-1).transpose(0,1).flatten(1)),8,357)
    labels.append(("context_word_blocks",(8*uc[:,None]+vc[None,:]).flatten(),same))
    labels.append(("context_edge_modules",cluster(unit(span),64,358),same))
    labels.append(("signed_edge_modules",cluster(unit(span*signs[:,None]),64,359),signs))
    # Supervised features describe each association's cross-wording relationship to fixed target factors.
    a1,b=stack(z,z)
    vv=torch.linalg.svd(b,full_matrices=False).Vh[:8].T
    profiles=a1.T@(b@vv)
    ls=cluster(unit(profiles),64,361)
    labels.append(("supervised_edge_modules",ls,same))
    for k in range(24):
        for name,matched in (("random",False),("strength_matched",True)):
            labels.append((name+"_"+str(k),randomized_labels(a,k,matched,(u,v)),same))
    rows=[];scores=[];assign={}
    for lab,l,sig in labels:
        c,summary=pool_metrics(x,y,xh,yh,l,sig,s,t,a)
        rows.append(dict(model=m,name=lab,**summary));scores.append(c)
        if lab in ("neutral_coblock","random_0","context_edge_modules","signed_edge_modules","supervised_edge_modules"):
            assign[lab]=l
    sc=torch.stack(scores)
    base=sc[0].mean();null=sc[[i for i,r in enumerate(rows) if r["name"].startswith("random_")]]
    return rows,dict(semantic_percentile=float((null.mean(1)<=base).double().mean()),
        random_seed_range=[float(null.mean(1).min()),float(null.mean(1).max())],
        equal_seed_estimand="Each partition fits one rank-eight operator at the same penalty. The null distribution averages family scores separately for each of 24 seeds."),assign


def self_retrained(m,d,q,development,valid,ev,a):
    si,ti=partitions()[0]
    tr,va=panels(m);rows=[]
    def evaluate(name,s,t,scale=None):
        x,y=matrices(development,s,t);xh,yh=matrices(q,s,t)
        sc=torch.ones(len(s),device=GPU,dtype=x.dtype) if scale is None else scale
        best=None
        for alpha in (.03,.3,3.):
            r=fit_ridge(x[tr]*sc,y[tr],alpha)
            v=float(angle((x[va]*sc)@r["l"]@r["r"],y[va]).mean())
            if best is None or v>best[0]:best=(v,alpha)
        rr=fit_ridge(x[valid]*sc,y[valid],best[1])
        pred=(xh*sc)@rr["l"]@rr["r"]
        c=angle(pred,yh)
        rows.append(dict(model=m,method=name,source=len(s),target=len(t),alpha=best[1],validation=best[0],
            agreement=float(c.mean()),accuracy=float(orient(c).mean()),lo=interval(orient(c),260)["lo"],hi=interval(orient(c),260)["hi"]))
        return rr
    for sm,tm in (("diag","diag"),("diag","off"),("off","diag"),("off","off"),("all","all")):
        s,t=coordinates(si,sm),coordinates(ti,tm)
        r=evaluate(sm+"_to_"+tm,s,t)
        if sm=="all":
            rr=r;sa=s;ta=t
    source_mask=(sa//64!=sa%64).double();target_mask=(ta//64!=ta%64).double()
    xh,yh=matrices(q,sa,ta)
    score=angle(((xh*source_mask)@rr["l"]@rr["r"])*target_mask,yh*target_mask)
    rows.append(dict(model=m,method="mask_after_all_fit",source=int(source_mask.sum()),target=int(target_mask.sum()),alpha=next(z["alpha"] for z in rows if z["method"]=="all_to_all"),validation=None,agreement=float(score.mean()),accuracy=float(orient(score).mean()),lo=interval(orient(score),260)["lo"],hi=interval(orient(score),260)["hi"]))
    for gamma in (.25,4.):
        sc=torch.where(source_mask.bool(),torch.ones_like(source_mask),gamma)
        evaluate("diagonal_relative_scale_"+str(gamma),sa,ta,sc)
    # Equal-count external removals match neutral strength, discovery variance and independent numerical-repeat discrepancy.
    alt=load_arrays(V6/"precision"/m/"N000.npz")["alternate"]
    orig=load_arrays(V6/"core"/m/"N000.npz")["p"]
    err=(contrast(alt[None])-contrast(orig[None])).abs().amax((0,1)).flatten()
    v=d.flatten(2).var((0,1))
    stats=torch.stack([a.flatten().clamp_min(1e-28).log(),v.clamp_min(1e-28).log(),err.clamp_min(1e-15).log()],1)
    stats=(stats-stats.mean(0))/stats.std(0).clamp_min(1e-10)
    def deleted(coords):
        diag=coords[coords//64==coords%64];other=coords[coords//64!=coords%64]
        dist=torch.cdist(stats[diag],stats[other])
        take=[]
        for i in arange(len(diag)):
            j=dist[i].argmin();take.append(other[j]);dist[:,j]=torch.inf
        return coords[~torch.isin(coords,torch.stack(take))]
    evaluate("matched_external_deletion",deleted(sa),deleted(ta))
    return rows


def run(args,device):
    ps=[];ss=[];record={}
    for m in MODELS:
        _,p,ok=archive(m,6);_,q,good=archive(m,7)
        dev=contrast(p);d=dev[ok];qq=contrast(q[good]);a=refs(m)["a"][:64,:64]
        s,t=[coordinates(w,"off") for w in partitions()[0]]
        rows,record[m],assign=populations(m,d,qq,s,t,a);ps.extend(rows)
        checkpoint(OUT/"representations"/(m+".npz"),**assign)
        ss.extend(self_retrained(m,d,qq,dev,ok,good,a))
        print(m,record[m],flush=True)
    table("population_geometry",ps);table("self_retraining",ss)
    put(OUT/"representations.json",dict(device=device,models=record))
