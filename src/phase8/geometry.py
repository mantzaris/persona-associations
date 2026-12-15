"""Order-margin geometry, fixed sparse probes, energy and stability on new families."""
from .development import *
from phase7.structure import lorenz,thresholds


def gaussian_positive(rho,d):
    rho=rho.clamp(-1,1)
    if d==1:return .5+rho.asin()/torch.pi
    assert d%2==0
    a=d//2
    # For integer a, I_x(a,a) is P(Binomial(2a-1,x)>=a).
    j=arange(2*a)[a:].double()
    p=((1+rho)/2).clamp(1e-15,1-1e-15)[:,None]
    logchoose=torch.lgamma(tensor(2*a))-torch.lgamma(j+1)-torch.lgamma(2*a-j)
    result=(logchoose+j*p.log()+(2*a-1-j)*torch.log1p(-p)).logsumexp(-1).exp()
    return result.clamp(0,1)


def selection(m,d,a):
    x=d.flatten(2);v,c,rel=reliability(x)
    n=torch.arange(4096,device=GPU)
    amt=x.square().mean((0,1))
    strength=a.flatten()
    alt=load_arrays(V6/"precision"/m/"N000.npz")["alternate"]
    orig=load_arrays(V6/"core"/m/"N000.npz")["p"]
    noise=(contrast(alt[None])-contrast(orig[None])).abs().amax((0,1)).flatten()
    ind=torch.stack([x[torch.randperm(len(x),device=GPU,generator=rng(6600+s))[:len(x)//2]].prod(1).mean(0) for s in range(32)])
    stable=(ind>0).double().mean(0)*(c.clamp_min(0)+.01*v)
    # Absolute cross-covariance degree of every one of the 4096 directed associations.
    xc=x-x.mean(0)
    degrees=[]
    for cols in n.split(256):
        mat=(xc[:,0,cols].T@xc[:,1]+xc[:,1,cols].T@xc[:,0])/(2*(len(x)-1))
        degrees.append(mat.abs().sum(1)-mat[arange(len(cols)),cols].abs())
    degrees=torch.cat(degrees)
    ss=stable.reshape(64,64)
    per=ss.argsort(dim=1,descending=True,stable=True)
    # Cycle through every cue before taking another response from the same cue.
    cue=ss.max(1).values.argsort(descending=True,stable=True)
    diverse=(cue[:,None]*64+per[cue]).T.flatten()
    # Forward greedy signed-margin approximant, one nonnegative weight per actually retained coordinate.
    contribution=x[:,0]*x[:,1]
    target=contribution.sum(1);res=target.clone();chosen=[];eligible=torch.ones(4096,device=GPU,dtype=torch.bool)
    den=contribution.square().sum(0).sqrt().clamp_min(1e-20)
    for j in range(256):
        score=(res@contribution)/den
        ix=score.masked_fill(~eligible,-torch.inf).argmax()
        eligible[ix]=False;chosen.append(ix)
        col=contribution[:,ix]
        res=res-col*((res@col)/(col@col).clamp_min(1e-40)).clamp_min(0)
    return dict(neutral=strength.argsort(descending=True,stable=True),energy=amt.argsort(descending=True,stable=True),
        reproducible=c.argsort(descending=True,stable=True),centrality=degrees.argsort(descending=True,stable=True),
        stability=stable.argsort(descending=True,stable=True),diversity=diverse,supervised=torch.stack(chosen),
        random=torch.randperm(4096,device=GPU,generator=rng(7191))),dict(variance=v,reliability=rel,degree=degrees,noise=noise)


def overlap(a,b):
    inter=(a[:,:,None]==b[:,None,:]).any(-1).sum(1)
    return inter.double()/(a.shape[1]+b.shape[1]-inter)


def localization(m,d,p,q):
    x=d.flatten(2);y=q.flatten(2);k=32
    a=y.abs().topk(k,dim=-1).indices
    other=a.roll(1,0)
    same=overlap(a[:,0],a[:,1]);swapped=overlap(a[:,0],other[:,1])
    core=y.square().mean((0,1)).topk(k).indices
    z=y.sign().gather(2,a)
    shared=(a[:,0,:,None]==a[:,1,None,:])&(z[:,0,:,None]==z[:,1,None,:])
    v=dict(within_rewrite=interval(same,476),other_family=interval(swapped,477),
           signed_intersection_fraction=interval(shared.any(2).double().mean(1),478),
           fraction_top32_in_pooled_core=float(torch.isin(a,core).double().mean()),
           cumulative_mean=lorenz(y.square()).mean((0,1))[[j-1 for j in (1,2,4,8,16,32,64,128,256,512)]].tolist(),
           ninety_percent=interval(thresholds(y.square())[:,:,2].double().mean(1),479))
    # Alternative order-specific supports use deviations from the independent neutral law.
    base=refs(m)["a"][:64,:64].sqrt().flatten()
    z=(p.sqrt().flatten(2)-base).abs().topk(k,dim=-1).indices
    v["opposite_orders_absolute"]=interval(overlap(z[:,0],z[:,1]),480)
    lags=[]
    for loc in sorted((V6/"lags"/m).glob("*.npz")):
        meta=read(loc.with_suffix(".json"));zz=load_arrays(loc)["p"][...,:64]
        vals={};rows=meta["rows"]
        for lag in sorted({r["lag"] for r in rows}):
            idx=[j for j,r in enumerate(rows) if r["lag"]==lag]
            if len(idx)==4:
                rd=contrast(zz[idx][None]).flatten(2).abs().topk(k,dim=-1).indices
                vals[lag]=rd
        if len(vals)>=2:
            for lag,bb in vals.items():
                if lag>min(vals):lags.append(dict(family=loc.stem,lag=lag,reference=min(vals),jaccard=float(overlap(vals[min(vals)][0],bb[0]).mean())))
    v["lag_overlap"]=lags
    return v,a[:,0]


def evaluate(m,p,q,phase,ids=None):
    _,oldp,ok=archive(m,6);d=contrast(oldp[ok]);a=refs(m)["a"][:64,:64]
    x=q.flatten(2);left,right=x.unbind(1)
    original=cos(left,right);truth=orient(original)
    selectors,stats=selection(m,d,a)
    sparse=[];project=[]
    for key,idx in selectors.items():
        for k in (4,8,16,32,64,128,256):
            i=idx[:k];score=cos(left[:,i],right[:,i]);acc=interval(orient(score),821)
            sparse.append(dict(model=m,phase=phase,selector=key,cells=k,unique_cues=int((i//64).unique().numel()),
                absolute_histories=4,logical_cue_prompts=int((i//64).unique().numel())*4,
                accuracy=acc["mean"],lo=acc["lo"],hi=acc["hi"],agreement_with_full=float((orient(score)==truth).double().mean()),
                captured_energy=float((left[:,i].square().sum(1)/left.square().sum(1).clamp_min(1e-80)).mean())))
    dims=(1,2,4,8,16,32,64,128,256,512)
    pc=torch.linalg.svd(d.flatten(0,1).flatten(1),full_matrices=False).Vh.T
    centered=d.flatten(0,1).flatten(1);pca=torch.linalg.svd(centered-centered.mean(0),full_matrices=False).Vh.T
    cases={}
    def line(kind,seed,a,b,orth=False):
        c=(a*b).cumsum(1)
        va=a.square().cumsum(1);vb=b.square().cumsum(1)
        for dim in dims:
            if dim>a.shape[1]:continue
            score=c[:,dim-1]/(va[:,dim-1]*vb[:,dim-1]).sqrt().clamp_min(1e-80)
            ratio=va[:,dim-1]/left.square().sum(1).clamp_min(1e-100) if orth else None
            cases.setdefault((kind,dim),[]).append((orient(score),(orient(score)==truth).double(),score,
                ratio if ratio is not None else torch.full_like(score,torch.nan)))
    line("pca",0,left@pca,right@pca,True);line("svd",0,left@pc,right@pc,True)
    for seed in range(12):
        gen=rng(6410+seed)
        gaussian=torch.randn(4096,512,device=GPU,dtype=torch.float64,generator=gen)
        haar=torch.linalg.qr(gaussian,mode="reduced").Q
        rad=torch.randint(2,(4096,512),generator=gen,device=GPU).double()*2-1
        sparseop=rad*(torch.rand(4096,512,generator=gen,device=GPU)<1/6)*6**.5
        for k,b,orth in (("gaussian",gaussian,False),("orthogonal",haar,True),("rademacher",rad,False),("sparse_random",sparseop,False)):
            line(k,seed,left@b,right@b,orth)
        order=torch.randperm(4096,device=GPU,generator=gen)
        line("individual_edges",seed,left[:,order[:512]],right[:,order[:512]],True)
        cues=torch.randperm(64,device=GPU,generator=gen)
        for count in (1,2,4,8,16,32,64):
            jj=(cues[:count,None]*64+arange(64)).flatten()
            score=cos(left[:,jj],right[:,jj])
            cases.setdefault(("whole_cues",count),[]).append((orient(score),(orient(score)==truth).double(),score,left[:,jj].square().sum(1)/left.square().sum(1).clamp_min(1e-90)))
    for (kind,dim),samples in cases.items():
        hits,signs,angles,energy=[torch.stack(v) for v in zip(*samples)]
        ac=interval(hits.mean(0),802);sg=interval(signs.mean(0),803)
        pre=gaussian_positive(original,dim) if kind=="gaussian" else None
        ps=gaussian_positive(original.abs(),dim) if kind=="gaussian" else None
        project.append(dict(phase=phase,model=m,method=kind,dimension=dim,seeds=len(samples),accuracy=ac["mean"],lo=ac["lo"],hi=ac["hi"],
            sign_agreement=sg["mean"],sign_lo=sg["lo"],sign_hi=sg["hi"],seed_min=float(hits.mean(1).min()),seed_max=float(hits.mean(1).max()),
            projection_cosine=float(angles.mean()),reconstruction_relative_squared=float(1-energy.mean()) if torch.isfinite(energy).all() else None,
            gaussian_predicted_accuracy=float(pre.mean()) if pre is not None else None,gaussian_predicted_sign=float(ps.mean()) if ps is not None else None))
    info,top=localization(m,d,p,q)
    info.update(full=interval(truth,790),family_ids=ids)
    return sparse,project,info,selectors,stats,top


def run(args,device):
    phase=args[0] if args else "historical"
    out={};ss=[];gg=[];ssels={};tops={}
    for m in MODELS:
        if phase=="historical":
            fs,p,ok=archive(m,7);ids=[f["id"] for f,b in zip(fs,ok.tolist()) if b];p=p[ok]
        else:
            from .inference import full_cohort
            ids,p=full_cohort(m,"core")
        sparse,project,out[m],sel,stats,top=evaluate(m,p,contrast(p),phase,ids)
        tops[m]=top;ssels[m]=sel
        if phase=="historical":
            checkpoint(OUT/"selectors"/(m+".npz"),**{k:v[:256] for k,v in sel.items()},**stats)
        ss+=sparse;gg+=project
        print(phase,m,out[m]["full"],flush=True)
    common=sorted(set(out["qwen"]["family_ids"])&set(out["phi"]["family_ids"]))
    indices=[[out[m]["family_ids"].index(k) for k in common] for m in MODELS]
    out["cross_architecture_family_support"]=interval(overlap(tops["qwen"][indices[0]],tops["phi"][indices[1]]),483)
    out["cross_architecture_fixed_support"]={k:float(overlap(ssels["qwen"][k][:32][None],ssels["phi"][k][:32][None])[0]) for k in ssels["qwen"]}
    table("projection_"+phase,gg);table("fixed_probes_"+phase,ss)
    put(OUT/("geometry_"+phase+".json"),dict(device=device,models=out,seed_estimand="Family bootstrap averages the same fixed projection seeds per family. Min/max describe independent map seeds without counting them as families."))
