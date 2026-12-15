"""Exercise all candidate observers on neutral-derived fixtures before opening the cohort."""
from .graph import *
from .finite import observed_scores,single_history_costs
from .network_stats import roles
from .robustness import reduced

def run(args,device):
    m="qwen";n=read(OUT/"instrument.json")["size"]
    a=load_arrays(OUT/"reference"/m/"neutral_0.npz")["p"][:,:n]
    emb=load_arrays(OUT/"features/text.npz")["emb"];g=generator(81)
    h=torch.randn(5,4,n,n,device=GPU,dtype=torch.double,generator=g)
    p=(a[None,None]*(.015*h).exp()).clamp_max(1)
    p=p/p.sum(-1,keepdim=True).clamp_min(1.0)
    parts=partitions(n);x,y,d=boundary(p,parts)
    cov=torch.einsum("frik,frjk->ij",d,d)
    ref=dict(a=a,comm=communities(a,8,"directed",315),emb=emb,cov=cov,cross_cov=cov,parts=parts)
    nulls,report=balanced_nulls(a,4);permutation=torch.randperm(n,generator=g,device=GPU)
    ops=make_operators(ref,parts,nulls,a[permutation][:,permutation])
    ref.update({"W_"+name:v for name,v in ops.items()});fit=dict(scales={},floors={})
    for name in ops:
        key=name+".neutral_gain";fit["scales"][key]=1.;fit["floors"][key]=1e-12
        paired,single,vec=observed_scores(p,ref,fit,key)
        assert all(q.shape==(5,) and torch.isfinite(q).all() and q.min()>=0 and q.max()<=1 for q in (paired,single,vec)),key
    r=roles(a,ref["comm"])
    assert all(z.shape==(n,) and torch.isfinite(z).all() for z in r.values())
    keep=torch.arange(n,device=GPU)%3!=0
    margin,err=reduced(d,ref,parts,"out.neutral_gain",1.,keep)
    assert margin.shape==err.shape==(5,)
    put(OUT/"observer_fixtures.json",dict(device=device["device_id"],operators=len(ops),mock_families=5,
        no_evaluation_data=True,null_audit=report,single_history_interface="two labeled references and exactly one target network",
        source_interface="only observed cue rows and frozen reference-derived tensors"))
