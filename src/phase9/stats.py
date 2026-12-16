"""Block statistics for a single independent source and target wording."""
import itertools
from .common import *

def permutations(k):
    return tensor(list(itertools.permutations(range(k))),torch.long)

def exact(accuracy):
    """Uniformly reassign target labels within each quartet, retaining all 16 cells."""
    n,k,_=accuracy.shape
    assert k==4 and torch.equal(2*accuracy,(2*accuracy).round())
    outcomes=(2*accuracy[:,arange(k),permutations(k)]).sum(-1).long()
    observed=int((2*accuracy.diagonal(dim1=1,dim2=2)).sum())
    pmf=tensor([1.])
    for row in outcomes:
        kernel=torch.bincount(row,minlength=9).double()/24
        pmf=torch.nn.functional.conv1d(pmf[None,None],kernel.flip(0)[None,None],padding=8).flatten()
    assert (pmf.sum()-1).abs()<1e-11
    return dict(p=float(pmf[observed:].sum().clamp(0,1)),half_hits=observed,blocks=n,
                null_variance_total=float(outcomes.double().var(1,correction=0).sum()))

def wild(v,seed,two_sided=False,draws=32767):
    """Studentized wild bootstrap of a block mean, centered under the null."""
    v=v.double(); n=len(v)
    assert n>=2
    t=v.mean()/(v.std().clamp_min(1e-30)/n**.5);z=v-v.mean(); g=rng(seed); exceed=0
    for j in range(0,draws,512):
        s=torch.randint(2,(min(512,draws-j),n),device=GPU,generator=g)*2-1
        q=s*z; b=q.mean(1)/(q.std(1).clamp_min(1e-30)/n**.5)
        exceed+=int(((b.abs()>=t.abs()-1e-12) if two_sided else (b>=t-1e-12)).sum())
    return (exceed+1)/(draws+1)

def centered_contributions(pred,target,blocks):
    x=unit(pred[blocks]);y=unit(target[blocks]);xc=x-x.mean(1,keepdim=True);yc=y-y.mean(1,keepdim=True)
    parts=(xc*yc).sum(1)/(blocks.shape[1]-1)
    direct=advantages(x@y.transpose(1,2))[2]
    assert float((parts.sum(-1)-direct).abs().max())<2e-12
    return parts,xc,yc

def cluster_interval(values,clusters,seed):
    if clusters is None:return ci(values,seed)
    labels,ix=clusters.unique(return_inverse=True)
    groups=torch.nn.functional.one_hot(ix,len(labels)).double()
    counts=groups.sum(0);sums=groups.T@values
    draw=torch.randint(len(labels),(8192,len(labels)),device=GPU,generator=rng(seed))
    means=sums[draw].sum(1)/counts[draw].sum(1)
    lo,hi=means.quantile(tensor([.025,.975])).tolist()
    return dict(n=len(values),clusters=len(labels),mean=float(values.mean()),lo=lo,hi=hi)

def retrieval(mat,eps=1e-9,clusters=None):
    k=mat.shape[-1];true=mat.diagonal(dim1=-2,dim2=-1).unsqueeze(-1)
    better=(mat>true+eps).sum(-1);tied=((mat-true).abs()<=eps).sum(-1)
    ranks=arange(k)+1
    w=((ranks>better[:,:,None])&(ranks<=better[:,:,None]+tied[:,:,None])).double()/tied[:,:,None]
    a=w[:,:,0].mean(1)
    accuracy=cluster_interval(a,clusters,131)
    def bound(value):
        p=tensor(max(1/k,value));e=1-p
        bits=(tensor(k).log()+torch.special.xlogy(p,p)+torch.special.xlogy(e,e)-e*tensor(k-1).log())/tensor(2.).log()
        return max(0.,float(bits))
    return dict(top1=accuracy,top2=cluster_interval(w[:,:,:2].sum(2).mean(1),clusters,132),mrr=cluster_interval((w/ranks).sum(2).mean(1),clusters,133),
                matched_advantage=cluster_interval(advantages(mat)[2],clusters,134),fano_bits=bound(accuracy["mean"]),fano_lower_endpoint_bits=bound(accuracy["lo"]))
