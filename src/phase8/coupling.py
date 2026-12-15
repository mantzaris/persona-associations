"""Discovery and independent historical replication of a signed graph on directed associations."""
from .operators import *
from phase4.design import original


def standard(x):
    return x-x.mean(0,keepdim=True)


def moments(x,center=True):
    z=standard(x) if center else x
    a,b=z.unbind(1);n=len(a)-int(center)
    cross=(a.T@b+b.T@a)/(2*n)
    within=(a.T@a+b.T@b)/(2*n)
    return cross,within


def scale_from(x):
    v=standard(x).square().sum((0,1))/(2*(len(x)-1))
    return (v+.025*v.quantile(.75)).clamp_min(1e-28).sqrt()


def normalized(x,floor=None):
    s=scale_from(x) if floor is None else floor
    return moments(x/s)[0]


def covars(p,fs):
    other=(1-p.sum(-1,keepdim=True)).clamp_min(0)
    q=torch.cat((p,other),-1)
    entropy=-torch.special.xlogy(q,q.clamp_min(1e-100)).sum(-1)
    selfmass=p.diagonal(dim1=-2,dim2=-1)
    absolute=torch.stack((p.sum(-1).mean(-1),entropy.mean(-1),selfmass.mean(-1),
        p.amax(-1).mean(-1),p.square().sum(-1).mean(-1),other.squeeze(-1).amax(-1)),dim=-1)
    v=absolute.reshape(len(p),2,2,-1)
    change=v[:,:,0]-v[:,:,1]
    text=tensor([[[sum(len(w.split()) for qa in original(f,i) for w in qa),sum(len(w) for qa in original(f,i) for w in qa),
        sum(len(set(" ".join(qa).lower().split())&set(WORDS)) for qa in original(f,i)),
        len(set(" ".join(word for qa in original(f,i) for word in qa).lower().split()))] for i in (0,1)] for f in fs])
    return torch.cat((change,text),-1)


def effect_residual(x,y,h,k):
    a,b=h.flatten(0,1),k.flatten(0,1)
    mu=a.mean(0);sd=a.std(0).clamp_min(1e-8)
    a=(a-mu)/sd;b=(b-mu)/sd
    lhs=a.T@a+eye(a.shape[1])*.02*len(a)
    coef=torch.linalg.solve(lhs,a.T@x.flatten(0,1))
    return x-(a@coef).reshape_as(x),y-(b@coef).reshape_as(y)


def nuisance(x,y,h,k,a,mode):
    if mode=="raw":return x,y
    if mode=="neutral":
        s=(a.flatten()+.01*a.flatten().median()).clamp_min(1e-16).sqrt()
        return x/s,y/s
    if mode=="generic":
        u=direction(x);return residual(x,u),residual(y,u)
    if mode in ("pc1","pc4"):
        v=torch.linalg.svd(x.flatten(0,1),full_matrices=False).Vh[:int(mode[2:])]
        return residual(x,v),residual(y,v)
    if mode in ("margins","joint"):
        def margins(z):
            zz=z.unflatten(-1,(64,64))
            return (zz-zz.mean(-2,keepdim=True)-zz.mean(-1,keepdim=True)+zz.mean((-2,-1),keepdim=True)).flatten(-2)
        x,y=margins(x),margins(y)
        if mode=="margins":return x,y
    if mode in ("off","joint"):
        keep=(1-eye(64)).flatten()
        x,y=x*keep,y*keep
        if mode=="off":return x,y
    return effect_residual(x,y,h,k)


def spectral(x):
    z=standard(x);a,b=z.unbind(1)
    f=torch.cat(((a+b)/2,(a-b)/2))
    q,r=torch.linalg.qr(f.T,mode="reduced")
    signed=torch.cat((a.new_ones(len(a)),-a.new_ones(len(a))))
    vals,basis=torch.linalg.eigh((r*signed)@r.T/(len(a)-1))
    ix=vals.abs().argsort(descending=True)
    return vals[ix],q@basis[:,ix[:12]]


def edges(nodes,c):
    i,j=torch.triu_indices(len(nodes),len(nodes),offset=1,device=GPU)
    a,b=nodes[i],nodes[j]
    dis=(a//64!=b//64)&(a//64!=b%64)&(a%64!=b//64)&(a%64!=b%64)
    return i,j,dis


def strata_ids(fs):
    return tensor([f["index"]%16 for f in fs],torch.long)


def remove_stratum(x,group):
    h=onehot(group,int(group.max())+1)
    mu=torch.einsum("fg,frp->grp",h,x)/h.sum(0)[:,None,None].clamp_min(1)
    return x-mu[group]


def validate_links(x,ij,groups,seed,draws=8191):
    left,right=ij
    z=remove_stratum(x,groups)
    a,b=z[:,:,left],z[:,:,right]
    # A whole-family target permutation retains dependency of the two rewrite measurements.
    denom=(a.square().mean((0,1))*b.square().mean((0,1))).sqrt().clamp_min(1e-60)
    def measure(aa,bb):return (aa*bb.flip(-2)).mean((-3,-2))/denom
    obs=measure(a,b)
    exceed=torch.zeros_like(obs);maximum=torch.zeros_like(obs)
    gen=rng(seed)
    strata=[arange(len(z))[groups==j] for j in groups.unique()]
    for start in range(0,draws,64):
        size=min(64,draws-start)
        perm=arange(len(z)).expand(size,-1).clone()
        for ids in strata:perm[:,ids]=ids[torch.rand(size,len(ids),device=GPU,generator=gen).argsort(1)]
        vals=measure(a[None],b[perm]).abs()
        exceed+=(vals>=obs.abs()-1e-14).sum(0)
        maximum+=(vals.max(1).values[:,None]>=obs.abs()-1e-14).sum(0)
    # Percentile family resampling within schedule, retaining both words and both rewrites.
    boot=[]
    for _ in range(16):
        ids=torch.cat([idx[torch.randint(len(idx),(128,len(idx)),device=GPU,generator=gen)] for idx in strata],1)
        aa,bb=a[ids],b[ids]
        aa=aa-aa.mean(1,keepdim=True);bb=bb-bb.mean(1,keepdim=True)
        den=(aa.square().mean((1,2))*bb.square().mean((1,2))).sqrt().clamp_min(1e-60)
        boot.append((aa*bb.flip(2)).mean((1,2))/den)
    bounds=torch.cat(boot).quantile(tensor([.025,.975]),dim=0)
    return obs,(exceed+1)/(draws+1),(maximum+1)/(draws+1),bounds


def corr(x,y):
    x=x-x.mean();y=y-y.mean()
    return cos(x,y)


def groups_from(c,k):
    val,vec=torch.linalg.eigh(c)
    ix=val.abs().argsort(descending=True)[:min(k,len(val))]
    return cluster(unit(vec[:,ix]*val[ix].abs().sqrt()),k,1360+k)


def discover(m):
    fs,p,ok=archive(m,6);ft,q,keep=archive(m,7)
    fs=[f for f,b in zip(fs,ok.tolist()) if b];ft=[f for f,b in zip(ft,keep.tolist()) if b]
    p,q=p[ok],q[keep];x=contrast(p).flatten(2);y=contrast(q).flatten(2)
    a=refs(m)["a"][:64,:64];h,k=covars(p,fs),covars(q,ft)
    v,agreement,rel=reliability(x)
    nodes=(agreement.clamp_min(0)+.10*v).argsort(descending=True,stable=True)[:256]
    i,j,dis=edges(nodes,None)
    cx=normalized(x[:,:,nodes]);cy=normalized(y[:,:,nodes])
    off=(nodes//64!=nodes%64);allow=dis&off[i]&off[j]
    ordered=cx[i,j].abs().argsort(descending=True,stable=True)
    # Prespecify 12 positive and 12 negative endpoints with four distinct words.
    ids=torch.cat([ordered[allow[ordered]&(cx[i[ordered],j[ordered]]*sgn>0)][:12] for sgn in (1,-1)])
    left,right=nodes[i[ids]],nodes[j[ids]]
    mask=arange(len(nodes));vals,basis=spectral(x)
    full=cx.clone();full.fill_diagonal_(0)
    groups=groups_from(full,8)
    communities={};topology=[];subgroups=[]
    for n in (4,8,16):
        ga=groups_from(cx,n);gb=groups_from(cy,n)
        communities[str(n)]=float(adjusted_rand(ga,gb))
    static=refs(m)["comm"].long().flatten()
    gc=(static[nodes//64]*int(static.max()+1)+static[nodes%64])
    raw_sign=cx[i,j].sign()
    for name,gp in (("source",sorted({f["source"] for f in ft})),("anchor",[0,1]),
                    ("suffix",list(range(4))),("domain",sorted({f["domains"][0] for f in ft}))):
        for val in gp:
            sel=tensor([(f["source"] if name=="source" else f["index"]%2 if name=="anchor" else f["index"]%4 if name=="suffix" else f["domains"][0])==val for f in ft],torch.bool)
            if sel.sum()<12:continue
            sub=normalized(y[sel][:,:,nodes]);u=sub[i[ids],j[ids]]
            subgroups.append(dict(factor=name,level=val,n=int(sel.sum()),candidate_sign_agreement=float((u.sign()==raw_sign[ids]).double().mean()),mean_abs=float(u.abs().mean())))
    hv={};linkrows=[];rawp=[];cache={}
    for mode in ("raw","generic","margins","off","neutral","pc1","pc4","output_text","joint","probability"):
        if mode=="probability":xx,yy=contrast(p,False).flatten(2),contrast(q,False).flatten(2)
        else:xx,yy=nuisance(x,y,h,k,a,mode)
        c,d=normalized(xx[:,:,nodes]),normalized(yy[:,:,nodes])
        v1,v2=c[i,j],d[i,j]
        ci=c[i[ids],j[ids]];di=d[i[ids],j[ids]]
        hv[mode]=dict(link_pattern_correlation=float(corr(v1,v2)),disjoint_correlation=float(corr(v1[dis],v2[dis])),
            mean_candidate_absolute=float(di.abs().mean()),candidate_sign_agreement=float((ci.sign()==di.sign()).double().mean()),
            signed_strength_correlation=float(corr(c.abs().sum(1),d.abs().sum(1))))
        if mode in ("raw","joint"):
            obs,pv,mx,bounds=validate_links(yy,(left,right),strata_ids(ft),1560+MODELS.index(m))
            rawp.extend(pv.tolist())
            for l in range(len(ids)):
                linkrows.append(dict(model=m,adjustment=mode,e=int(left[l]),g=int(right[l]),discovery=float(ci[l]),
                    historical=float(obs[l]),lo=float(bounds[0,l]),hi=float(bounds[1,l]),p=float(pv[l]),max_statistic_p=float(mx[l])))
    # Signed and unsigned conditional descriptions on an identifiable restricted panel.
    cc,ww=moments(x[:,:,nodes[:64]]/scale_from(x[:,:,nodes[:64]]))
    precision=torch.linalg.inv(ww+.30*eye(len(ww)))
    partial=-precision/(precision.diagonal()[:,None]*precision.diagonal()[None,:]).sqrt()
    iz,jz=edges(nodes[:64],cc)[:2]
    # Validate covariance estimators on independent Phase 6 panels and then Phase 7.
    train,val=panels(m);train=train[ok];val=val[ok]
    # The regularization panel and its feature list are determined solely by the development training families.
    vv,cv,_=reliability(x[train])
    panel=(cv.clamp_min(0)+.1*vv).argsort(descending=True,stable=True)[:128]
    scale=scale_from(x[train][:,:,panel])
    ca=normalized(x[train][:,:,panel],scale);cb=normalized(x[val][:,:,panel],scale)
    ce=normalized(y[:,:,panel],scale);cf=normalized(x[:,:,panel],scale)
    def transforms(c):
        e,u=torch.linalg.eigh(c);ordr=e.abs().argsort(descending=True)
        for alpha in (0,.25,.5,.75):yield "shrink_"+str(alpha),(1-alpha)*c+alpha*torch.diag(c.diagonal())
        for rank in (1,4,8,16):
            v=u[:,ordr[:rank]];low=(v*e[ordr[:rank]])@v.T
            yield "rank_"+str(rank),low
            left=c-low
            for cutoff in (.10,.25):yield f"factor_{rank}_{cutoff}",low+torch.where(left.abs()>=cutoff,left,0)
        for cutoff in (.05,.1,.25,.4):yield "threshold_"+str(cutoff),torch.where(c.abs()>=cutoff,c,0)
    estim=[]
    for (name,b),(_,trained) in zip(transforms(ca),transforms(cf)):
        estim.append(dict(method=name,validation_mse=float((b-cb).square().mean()),historical_mse=float((trained-ce).square().mean())))
    # Family-split support stability and weighted core occupancy.
    halves=[];gen=rng(999)
    for _ in range(32):
        take=torch.randperm(len(x),device=GPU,generator=gen)[:len(x)//2]
        sub=normalized(x[take][:,:,nodes]);w=sub[i,j].abs()
        halves.append(w>=w.quantile(.97))
    stability=torch.stack(halves).double().mean(0)
    display=ordered[:1600]
    ix,jx=i[display],j[display]
    strength=full.abs().sum(1);core=strength>=strength.quantile(.80)
    record=dict(n6=len(x),n7=len(y),possible_pairs=4096*4095//2,exact_rank_bound=2*(len(x)-1),
        positive_inertia=int((vals>vals.abs().max()*1e-10).sum()),negative_inertia=int((vals< -vals.abs().max()*1e-10).sum()),
        top12_abs_spectral_mass=float(vals[:12].abs().sum()/vals.abs().sum()),static_context_ari=float(adjusted_rand(groups,gc)),
        communities=communities,subgroups=subgroups,nuisance=hv,estimators=estim,selected_estimator=min(estim,key=lambda v:v["validation_mse"])["method"],
        mean_within_versus_cross=float(corr(ww[iz,jz],cc[iz,jz])),partial_versus_cross=float(corr(partial[iz,jz],cc[iz,jz])),
        uncentered_versus_centered=float(corr(moments(x[:,:,nodes],False)[0][i,j],moments(x[:,:,nodes])[0][i,j])),
        positive_edges=int((cx[ix,jx]>0).sum()),disjoint_display=float(dis[display].double().mean()),
        core_endpoints=float((core[ix].double()+core[jx].double()).mean()/2),core_fraction=float(core.double().mean()),
        display_stability=float(stability[display].mean()),selected_link_tests=len(ids))
    checkpoint(OUT/"coupling"/(m+".npz"),nodes=nodes,groups=groups,static=gc,strength=strength,
        edges=torch.stack((ix,jx)),weight=cx[ix,jx],historical=cy[ix,jx],disjoint=dis[display],stability=stability[display],
        reliability=rel[nodes],variance=v[nodes],neutral=a.flatten()[nodes],spectrum=vals,basis=basis.float(),
        hierarchy=torch.stack([groups_from(cx,n) for n in (4,8,16)]),partial=partial,examples=torch.stack((left,right)),
        candidate_x=x[:,:,left],candidate_y=x[:,:,right],hold_x=y[:,:,left],hold_y=y[:,:,right])
    return record,linkrows


def run(args,device):
    out={};allrows=[]
    for m in MODELS:
        out[m],rows=discover(m);allrows.extend(rows)
        print(m,out[m]["nuisance"]["raw"],flush=True)
    # All individual-link descriptions use simultaneous Holm across model, link and adjustment.
    for row,adj in zip(allrows,holm([r["p"] for r in allrows])):
        row["holm_96"]=adj
        row["replicated"]=adj<=.05 and row["discovery"]*row["historical"]>0
    table("validated_links",allrows)
    for m in MODELS:
        out[m]["replicated"]={kind:sum(r["replicated"] for r in allrows if r["model"]==m and r["adjustment"]==kind) for kind in ("raw","joint")}
    put(OUT/"coupling.json",dict(device=device,models=out,definition="Training 256-node energy/reliability panel and 24 nominated four-distinct-word pairs per model. Phase 7 validation conditions on index modulo 16. Individual family-pair exchangeability is required for permutation inference. Holm corrects 96 marginal two-sided tests across checkpoints and adjustments. Panel discovery and replication both remain exploratory in Phase 8."))
