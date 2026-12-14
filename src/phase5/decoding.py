"""Decoders operate on anonymous CUDA tensors. The independent scorer holds the answer key."""
import itertools
import math
from functools import lru_cache
from .common import *

@lru_cache(None)
def permutations(k):
    return tensor(list(itertools.permutations(range(k))),torch.long)

def unit(x):
    x=x-x.mean(-1,keepdim=True)
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-30)
def distances(a,b):
    z=coarsen(a).sqrt().flatten(1);v=coarsen(b).sqrt().flatten(1)
    return (z[:,None]-v[None]).square().sum(-1)/(2*a.shape[1])
def minimizers(cost):
    # A fixed numerical equality tolerance handles exact isometries deterministically.
    return (cost<=cost.min()+1e-13*max(1.,float(cost.abs().max()))).nonzero().flatten()
def solve(reference,anonymous,temperature):
    cost=distances(anonymous,reference)
    k=cost.shape[0];ix=torch.arange(k,device=GPU);perms=permutations(k)
    near=(cost<=cost.amin(1,keepdim=True)+1e-13)
    joint=cost[ix,perms].sum(1)
    j=minimizers(joint)
    return near/near.sum(1,keepdim=True),perms[j],(-cost/temperature).log_softmax(-1),cost
def solve_geometry(reference_rdm,anonymous_rdm):
    # Only two square distance matrices reach this routine.
    k=len(reference_rdm);perms=permutations(k);i,j=tri(k)
    ref=reference_rdm[perms[:,i],perms[:,j]]
    q=anonymous_rdm[i,j]
    loss=(ref-q).square().sum(-1)
    # Scale by joint RMS for numerical tie comparisons across lags.
    loss=loss/(q.square().sum()+reference_rdm[i,j].square().sum()).clamp_min(1e-30)
    return perms[minimizers(loss)]
def evaluate(a,b,seed,temperature):
    k=len(a);g=rng(seed);ref=torch.randperm(k,device=GPU,generator=g);qry=torch.randperm(k,device=GPU,generator=g)
    truth=ref.argsort()[qry];n,j,lp,cost=solve(a[ref],b[qry],temperature)
    geo=solve_geometry(rdm(a[ref]),rdm(b[qry]));ix=torch.arange(k,device=GPU)
    def score(solution):
        hit=solution==truth
        return float(hit.double().mean()),float(hit.all(-1).double().mean()),len(solution)
    ji,je,jn=score(j);gi,ge,gn=score(geo)
    return dict(k=k,D1=float(n[ix,truth].mean()),D2=ji,D2_exact=je,D2_ties=jn,D3=gi,D3_exact=ge,D3_ties=gn,CE_bits=float(-lp[ix,truth].mean()/math.log(2)),geometry_r=float(corr(upper(rdm(a)),upper(rdm(b)))) if k>2 else None)

def fano(acc,k):
    a=tensor(acc).clamp(0,1);e=1-a
    h=-(torch.special.xlogy(a,a)+torch.special.xlogy(e,e))/math.log(2)
    return (math.log2(k)-h-e*math.log2(k-1)).clamp_min(0)
def bit_interval(acc,k):
    lo,hi=acc["lo"],acc["hi"];vals=fano([lo,hi],k)
    return dict(estimate=float(fano(acc["mean"],k)),lo=0. if lo<=1/k<=hi else float(vals.min()),hi=float(vals.max()),chance=1/k)
