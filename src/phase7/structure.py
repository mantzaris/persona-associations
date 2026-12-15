"""Effective density, order-perturbation concentration, and finite vocabulary scaling."""
from .common import *
from phase6.network_stats import roles
from phase6.graph import no_self


def gini(x):
    n=x.shape[-1]
    ix=torch.arange(1,n+1,device=GPU,dtype=x.dtype)
    return ((2*ix-n-1)*x.sort(-1).values).sum(-1)/(n*x.sum(-1)).clamp_min(1e-100)


def lorenz(x):
    return x.sort(dim=-1,descending=True).values.cumsum(-1)/x.sum(-1,keepdim=True).clamp_min(1e-100)


def thresholds(x):
    curve=lorenz(x)
    return torch.stack([(curve<s).sum(-1).add(1).clamp(max=x.shape[-1]) for s in (.50,.75,.90,.95)],-1)


def weighted_corr(x,y,w):
    w=w/w.sum((-1,-2),keepdim=True).clamp_min(1e-100)
    x=x-(x*w).sum((-1,-2),keepdim=True)
    y=y-(y*w).sum((-1,-2),keepdim=True)
    return (x*y*w).sum((-1,-2))/((x.square()*w).sum((-1,-2))*(y.square()*w).sum((-1,-2))).sqrt().clamp_min(1e-100)


def descriptors(a,groups):
    mass=a.sum(-1);q=prob(a)
    entropy=-phi(q).sum(-1)
    w=a*(1-torch.eye(a.shape[-1],device=GPU))
    ins=w.sum(-2);outs=w.sum(-1)
    s=torch.linalg.svdvals(a)
    e=prob(s.square())
    off=w/w.amax((-1,-2),keepdim=True).clamp_min(1e-100)
    cube=off.pow(1/3)+off.transpose(-1,-2).pow(1/3)
    deg=(w>0).sum(-1)+(w>0).sum(-2)
    mutual=((w>0)&(w.transpose(-1,-2)>0)).sum(-1)
    clust=(cube@cube@cube).diagonal(dim1=-2,dim2=-1)/(2*(deg*(deg-1)-2*mutual)).clamp_min(1)
    h=onehot(groups,int(groups.max())+1)
    sym=(w+w.transpose(-1,-2))/2
    flow=h.T@sym@h
    vol=flow.sum(-1)
    cut=vol-flow.diagonal(dim1=-2,dim2=-1)
    conduct=(cut/torch.minimum(vol,vol.sum(-1,keepdim=True)-vol).clamp_min(1e-100)).mean(-1)
    return dict(density=(a>0).double().mean((-1,-2)),capture=mass.mean(-1),top1=q.amax(-1).mean(-1),
        top5=q.topk(5,dim=-1).values.sum(-1).mean(-1),ipr=(1/q.square().sum(-1)).mean(-1),
        entropy_size=entropy.exp().mean(-1),conditional_entropy=entropy.mean(-1),
        row_entropy_with_other=(-phi(a).sum(-1)-phi((1-mass).clamp_min(0))).mean(-1),
        in_gini=gini(ins),out_gini=gini(outs),edge_gini=gini(a.flatten(-2)),
        weighted_reciprocity=torch.minimum(w,w.transpose(-1,-2)).sum((-1,-2))/w.sum((-1,-2)),
        asymmetry=(w-w.transpose(-1,-2)).abs().sum((-1,-2))/(2*w.sum((-1,-2))),
        weighted_clustering=clust.mean(-1),strength_assortativity=weighted_corr(outs[..., :,None],ins[...,None,:],w),
        conductance=conduct, effective_rank=(-phi(e).sum(-1)).exp(),first_singular_energy=e[...,0])


def model(m):
    _,p,ok=load_cohort(m,"evaluation")
    ref=load_arrays(V6/"calibration"/(m+".npz"))
    a=p[ok,:,:,:64];n=len(a)
    group=ref["comm"]
    ds=descriptors(a,group)
    stats={k:summary(v.mean(1),821) for k,v in ds.items()}
    r0=descriptors(ref["a"],group)
    null=descriptors(ref["nulls"],group)
    ref_null={k:dict(neutral=float(r0[k]),null_mean=float(v.mean()),null_range=[float(v.min()),float(v.max())]) for k,v in null.items()}
    role=roles(ref["a"],group)
    node={k:v.tolist() for k,v in role.items()}
    sq=contrast(p[ok]);raw=contrast(p[ok],sqrt=False)
    alt=load_arrays(V6/"precision"/m/"N000.npz")["alternate"]
    p0=load_arrays(V6/"core"/m/"N000.npz")["p"]
    noise=(contrast(alt[None],False)-contrast(p0[None],False)).abs().amax((0,1)).clamp_min(2.5e-13)*4
    shared=sq[:,0]*sq[:,1]
    spectra={}; concentration={}
    for name,d in (("order_sqrt",sq),("order_probability",raw),("against_neutral",a-ref["a"]),
                   ("above_precision",sq*(raw.abs()>noise)),("positive_rewrite_product",shared.clamp_min(0)[:,None].sqrt()),
                   ("reversal_magnitude",(-shared).clamp_min(0)[:,None].sqrt())):
        en=d.square()
        sv=torch.linalg.svdvals(d).square()
        axes={"edges":en.flatten(-2),"cues":en.sum(-1),"responses":en.sum(-2),"singular_modes":sv}
        concentration[name]={}
        for key,wt in axes.items():
            count=thresholds(wt).double().mean(1)
            concentration[name][key]=[summary(x,113) for x in count.T]
            if key in ("singular_modes","edges"):
                spectra[name+"_"+key]=lorenz(wt).mean((0,1))
    mass=a.sum(-1)
    q=prob(a)
    ck=dict(mean_matrix=a.mean((0,1)),reference=ref["a"],null_example=ref["nulls"][0],
            row_coverage=mass.mean((0,1)),neff=(1/q.square().sum(-1)).mean((0,1)),
            nent=(-phi(q).sum(-1)).exp().mean((0,1)),conditional_concentration=lorenz(q).mean((0,1,2)),
            weight_quantiles=a.flatten().quantile(tensor([0.,.001,.01,.1,.25,.5,.75,.9,.99,.999,1.])),**spectra)
    checkpoint(OUT/"structure"/(m+".npz"),**ck)
    sizes={}
    for size in (64,128,256):
        pilot=V6/"pilots"/m/("n"+str(size)+".npz")
        x=load_arrays(pilot)["p"]
        words=read(pilot.with_suffix(".json"))["cues"]
        assert words[:64]==WORDS
        sk=tensor([1,4,16,64]).long().clamp(max=size)
        flat=x.flatten()
        sizes[str(size)]=dict(n=size,mean_mass=float(x.sum(1).mean()),unnormalized_l1=float(x.mean()),
            normalized_l1=float(x.sum(1).mean()),max_cell=float(x.max()),max_scaled=float(size*x.max()),
            largest_row_mass=float(x.sum(1).max()),top_percent_mass=float(flat.topk(max(1,flat.numel()//100)).values.sum()/flat.sum()),
            matched_original64_mass=float(x[:64,:64].sum(1).mean()),
            mass_above_kernel_1_4_16_64=[float((x*(size*x>threshold)).sum()/size) for threshold in sk],
            first64_max_difference=float((x[:64,:64]-load_arrays(V6/"pilots"/m/"n64.npz")["p"]).abs().max()))
    return dict(n=n,stats=stats,neutral_null=ref_null,neutral_roles=node,concentration=concentration,
        reproducible_positive_total=summary(shared.clamp_min(0).sum((-1,-2)),115),
        reproducible_negative_total=summary((-shared).clamp_min(0).sum((-1,-2)),115),
        above_numeric_fraction=summary((raw.abs()>noise).double().mean((1,2,3)),116),pilot_sizes=sizes)


def run(args,device):
    result={m:model(m) for m in MODELS}
    put(OUT/"structure.json",dict(device=device,models=result,
        definition="Density includes measured self weights. Weighted reciprocity, assortativity, clustering and conductance exclude self. The entropy and inverse-participation neighborhood sizes condition on named mass. Positive and negative rewrite products are kept separate. Their singular spectra refer to the square root of the corresponding positive mass."))
    print({m:{k:v["mean"] for k,v in r["stats"].items() if k in ("ipr","entropy_size","capture","top5")} for m,r in result.items()})
