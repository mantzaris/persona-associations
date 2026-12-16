"""Test frozen four-word covariance weights on independent matched groups."""
from .cohort import *
from .stats import permutations
from phase8.coupling import covars,nuisance,scale_from,moments,remove_stratum,corr,normalized
from phase8.template_generalization import coordinates4

DRAWS=32767
def material(m,phase,adjustment):
    train,p=full(m,6);fs,q=full(m,phase);groups=strata(fs,phase)
    keep=torch.bincount(groups)[groups]>=2
    fs=[f for f,k in zip(fs,keep.tolist()) if k];q=q[keep];groups=strata(fs,phase)
    x,y=contrast(p).flatten(2),contrast(q).flatten(2)
    book=load_arrays(V8/"coupling"/(m+".npz"));nodes=book["nodes"];i,j=coordinates4(nodes)
    x,y=nuisance(x,y,covars(p,train),covars(q,fs),refs(m)["a"][:64,:64],adjustment)
    unconditioned=corr(normalized(x[:,:,nodes])[i,j],normalized(y[:,:,nodes])[i,j])
    x=remove_stratum(x[:,:,nodes],strata(train,6));y=remove_stratum(y[:,:,nodes],groups)
    scale=scale_from(x);fit=moments(x/scale)[0];y=y/scale
    wt=torch.zeros_like(fit);wt[i,j]=fit[i,j];wt[j,i]=fit[i,j];wt/=wt.norm().clamp_min(1e-60)
    lookup=torch.full((4096,),-1,device=GPU,dtype=torch.long);lookup[nodes]=arange(len(nodes))
    left,right=lookup[book["examples"]].unbind(0)
    return fs,groups,y,wt,left,right,fit,book["examples"],float(unconditioned)

def sample_indices(group,n,gen):
    out=arange(len(group)).expand(n,-1).clone()
    for g in group.unique():
        idx=arange(len(group))[group==g]
        out[:,idx]=idx[torch.rand(n,len(idx),device=GPU,generator=gen).argsort(1)]
    return out

def test(m,phase,adj):
    fs,g,y,wt,l,r,fit,ex,profile=material(m,phase,adj)
    ids=[arange(len(g))[g==j] for j in g.unique()];row=arange(len(g))
    weights=1/torch.bincount(g)[g].double()/len(ids)
    mat=y[:,0]@wt@y[:,1].T
    vals=torch.stack([mat.diagonal()[v].mean() for v in ids]);obs=vals.mean()
    # Symmetrize the two independent wordings for each nominated association pair.
    sym=.5*(y[:,0,l,None]*y[:,1,r,None].transpose(0,2)+y[:,1,l,None]*y[:,0,r,None].transpose(0,2))
    links=(sym[row,:,row]*weights[:,None]).sum(0)
    a=0;b=torch.zeros_like(links);gen=rng(2130+MODELS.index(m));sigmas=[]
    for j in range(0,DRAWS,96):
        ix=sample_indices(g,min(96,DRAWS-j),gen)
        stat=(mat[row,ix]*weights).sum(-1)
        a+=int((stat>=obs-1e-13).sum())
        perm=(sym[row[None],:,ix]*weights[None,:,None]).sum(1)
        b+=(perm.abs()>=links.abs()-1e-13).sum(0)
        if j==0:sigmas=torch.stack([mat[v][:,v].square().sum()/(len(v)**2*(len(v)-1)) for v in ids]).sqrt()
    out=dict(estimate=ci(vals,2102),p=(a+1)/(DRAWS+1),families=len(fs),block_sizes=[len(v) for v in ids],
             full_profile_r=profile,strict_pairs=int(wt.count_nonzero())//2,mean_conditional_sd=float(sigmas.mean()))
    records=[dict(model=m,adjustment=adj,source=int(ex[0,k]),target=int(ex[1,k]),training=float(fit[l[k],r[k]]),
             held=float(links[k]),p=float((1+b[k])/(1+DRAWS))) for k in range(len(l))]
    checkpoint(OUT/"template_scores"/f"{phase}_{m}_{adj}.npz",block=vals,conditional_sd=sigmas,groups=g,mat=mat)
    return out,records

def run(args,device):
    phase=int(args[0]);summary={};rows=[]
    for m in MODELS:
        summary[m]={}
        for adj in ("raw","joint"):
            summary[m][adj],records=test(m,phase,adj);rows+=records
    for r,h in zip(rows,holm([r["p"] for r in rows])):
        r.update(holm_96=h,replicated=h<=.05 and r["training"]*r["held"]>0)
    table("template_links_"+str(phase),rows)
    put(OUT/f"templates_{phase}.json",dict(device=device,models=summary,replicated_links=sum(r["replicated"] for r in rows),
        description="Aggregate uses wording-2 permutations. Individual tests reassign both wordings of the second association together. Eligible groups have at least two families. Estimate and resampling give each group unit weight."))