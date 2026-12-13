import torch
from .common import GPU
def community(p,seed=713209):
    """Greedy modularity agglomeration on symmetric directed shares. Shuffle tie order."""
    gen=torch.Generator(device=GPU).manual_seed(seed)
    n=p.shape[0]
    order=torch.randperm(n,device=GPU,generator=gen)
    w=(p+p.T)[order][:,order].double()
    w=w/w.sum()
    deg=w.sum(1)
    gain=w-deg[:,None]*deg[None,:]
    clusters=torch.eye(n,dtype=torch.bool,device=GPU)
    alive=torch.ones(n,dtype=torch.bool,device=GPU)
    upper=torch.triu(torch.ones_like(clusters),diagonal=1)
    for _ in range(n-1):
        choices=gain.masked_fill(~(upper & alive[:,None] & alive[None,:]),-torch.inf)
        a,b=divmod(int(choices.argmax()),n)
        if choices[a,b]<=1e-14: break
        gain[a]+=gain[b]
        gain[:,a]=gain[a].clone()
        clusters[a]|=clusters[b]
        alive[b]=False
    groups=clusters[alive][:,order.argsort()]
    return groups[groups.float().argmax(1).argsort()].long().argmax(0)
def node_metrics(p):
    strength=p.sum(0)
    transition=.85*p.T+.15/len(p)
    pr=torch.ones(len(p),device=GPU,dtype=p.dtype)/len(p)
    for _ in range(80): pr=transition@pr
    return strength,pr,-torch.special.xlogy(p,p).sum(1)
def leading_union(a,b,count):
    keep=torch.zeros_like(a,dtype=torch.bool)
    for v in (a,b): keep.scatter_(1,v.topk(min(count,len(a)-1),1).indices,True)
    keep.fill_diagonal_(False)
    return keep
