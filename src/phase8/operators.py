"""Fitted observers for disjoint, anonymous association contrasts.

The sparse graph is a union of edge-disjoint signed perfect matchings in
training-standardized coordinates. A source-label permutation preserves each
vertex's signed in/out degree and signed strength in those coordinates.
"""
from .common import *


def matrices(d,s,t):
    z=d.flatten(2)
    return z[:,:,s],z[:,:,t]


def stack(x,y):
    return x.flatten(0,1),y.flip(1).flatten(0,1)


def ridge_factors(x,y,alpha):
    # Dimensionless ridge scaled to mean nonzero source eigenvalue.
    g=x@x.T
    penalty=alpha*g.diagonal().mean().clamp_min(1e-24)
    return x.T,torch.linalg.solve(g+penalty*eye(len(g)),y)


def residual(x,u):
    return x-(x@u.T)@u


def direction(x):
    return unit(x.flatten(0,1).mean(0,keepdim=True))


def reliability(x):
    z=x-x.mean(0,keepdim=True)
    v=z.square().mean((0,1))
    cov=(z[:,0]*z[:,1]).mean(0)
    return v,cov,cov/v.clamp_min(1e-30)


def matching(c):
    """Greedy one-to-one ordering, selecting all mutual maxima each round."""
    left=arange(len(c));right=arange(len(c))
    out=left.clone()
    while len(left):
        sub=c[left][:,right]
        best=sub.argmax(1)
        take=sub.argmax(0)[best]==arange(len(left))
        aligned=best[take]
        out[left[take]]=right[aligned]
        available=torch.ones(len(right),dtype=torch.bool,device=GPU)
        available[aligned]=False
        left=left[~take];right=right[available]
    return out


def strata(x,step=4):
    """Place nearest neighbors in training log strength, variance and reliability together."""
    x=(x-x.mean(0))/x.std(0).clamp_min(1e-12)
    dist=torch.cdist(x,x)
    remaining=arange(len(x));groups=[]
    while len(remaining):
        # Extreme first avoids leaving two unrelated outliers to form the last stratum.
        seed=remaining[(x[remaining].square().sum(1)).argmax()]
        ordering=dist[seed,remaining].argsort(stable=True)
        groups.append(remaining[ordering[:step]])
        remaining=remaining[ordering[step:]]
    return torch.stack(groups)


def fit_graph(x,y,ns,nt,k,layers):
    vx,cx,rx=reliability(x);vy,cy,ry=reliability(y)
    # Reward repeatability while retaining a small variance term for uncertain estimates.
    def select(v,c):
        return (c.clamp_min(0)+.15*v).argsort(descending=True,stable=True)[:k]
    i=select(vx,cx);j=select(vy,cy)
    sx=(vx[i]+.03*vx[i].median()).clamp_min(1e-24).sqrt()
    sy=(vy[j]+.03*vy[j].median()).clamp_min(1e-24).sqrt()
    xx=x[:,:,i]/sx;yy=y[:,:,j]/sy
    xc,yc=stack(xx-xx.mean(0),yy-yy.mean(0))
    c=xc.T@yc/len(xc)
    # Ordering by contextual loadings makes neighboring cyclic shifts meaningful.
    u=torch.linalg.svd(c,full_matrices=False).U[:,0]
    order=u.argsort(stable=True)
    paired=matching(c)
    target=paired[order]
    rows=order[:,None].expand(k,k)
    cols=target[(arange(k)[:,None]+arange(k)[None,:])%k]
    strength=c[rows,cols].mean(0)
    top=strength.argsort(descending=True,stable=True)
    selected=torch.cat((top[:(layers+1)//2],top[k-layers//2:])) if layers>1 else top[:1]
    # source_for_target[h,j] encodes one perfect matching. No retained pair repeats.
    indices=torch.empty(layers,k,dtype=torch.long,device=GPU)
    indices.scatter_(1,cols[:,selected].T,rows[:,selected].T)
    a,b=stack(xx,yy)
    z=a[:,indices].permute(0,2,1).reshape(-1,layers)
    normal=z.T@z
    weights=torch.linalg.solve(normal+.05*normal.diagonal().mean().clamp_min(1e-24)*eye(layers),z.T@b.flatten())
    desc=torch.stack((ns[i].clamp_min(1e-28).log(),vx[i].clamp_min(1e-28).log(),rx[i]),1)
    groups=strata(desc)
    return dict(i=i,j=j,sx=sx,sy=sy,indices=indices,weights=weights,groups=groups,
                mean_x=direction(x),mean_y=direction(y),source_descriptor=desc)


def random_routes(g,seed):
    groups=g["groups"];k=len(g["i"])
    order=torch.rand(groups.shape,device=GPU,generator=rng(7000+seed)).argsort(1)
    # A nonzero cyclic displacement in each randomly ordered stratum is a derangement.
    shuffled=groups.gather(1,order)
    offsets=torch.randint(1,groups.shape[1],(len(groups),1),device=GPU,generator=rng(8200+seed))
    moved=shuffled.gather(1,(arange(groups.shape[1])[None,:]+offsets)%groups.shape[1])
    perm=arange(k).clone()
    perm[shuffled.flatten()]=moved.flatten()
    return perm[g["indices"]]


def graph_predict(x,g,size,routes=None,weights=None):
    a=x[...,g["i"]]/g["sx"]
    ix=g["indices"] if routes is None else routes
    w=g["weights"] if weights is None else weights
    out=x.new_zeros(*x.shape[:-1],size)
    out[...,g["j"]]=(a[...,ix]*w[:,None]).sum(-2)*g["sy"]
    return out


def neutral_basis(coords,neutral,mode):
    src,dst=coords//64,coords%64
    a=neutral.flatten()[coords].clamp_min(1e-28)
    # Original conditional laws have a complement. Use only the block's cells
    # and its independent neutral complement for a coarse temperature tangent.
    mass=torch.zeros(64,device=GPU,dtype=a.dtype).scatter_add_(0,src,a)
    entropy=torch.zeros_like(mass).scatter_add_(0,src,a*a.log())
    other=(1-mass).clamp_min(1e-28)
    elog=entropy+other*other.log()
    temp=.5*a.sqrt()*(a.log()-elog[src])
    patterns=[torch.ones_like(a),a.sqrt(),temp,a,(a==a.max()).double()]
    if mode=="marginals":
        for ids in (src,dst):
            labels=ids.unique()
            patterns.extend((ids==i).double()*a.sqrt() for i in labels)
    z=torch.stack(patterns)
    _,s,v=torch.linalg.svd(z,full_matrices=False)
    return v[s>s[0]*1e-9]


def fit_global(x,y,coords,neutral,name,alpha):
    if name.startswith("pc"):
        n=int(name[2:])
        a=x.flatten(0,1)
        basis=torch.linalg.svd(a-a.mean(0),full_matrices=False).Vh[:n]
    else:
        basis=neutral_basis(coords,neutral,name)
    a,b=stack(x@basis.T,y)
    left,right=ridge_factors(a,b,alpha)
    return dict(basis=basis,coef=left@right)


def global_predict(x,g):
    return (x@g["basis"].T)@g["coef"]


def fit_ridge(x,y,alpha,rank=None):
    a,b=stack(x,y)
    l,r=ridge_factors(a,b,alpha)
    if rank is None:return dict(l=l,r=r)
    z=a@l@r
    v=torch.linalg.svd(z,full_matrices=False).Vh[:rank]
    return dict(l=l@(r@v.T),r=v)


def partitions():
    # Same vocabulary and partition on both subjects. The first Phase 7 partition
    # is fixed independently of all Phase 8 outcomes and all model comparisons here.
    return parts("qwen").long()


def panels(m):
    _,_,ok,g=old(m)
    return ok&(g["train"]|g["test"]),ok&g["validate"]


def prefixed(d,name,v):
    d.update({name+"_"+k:t for k,t in v.items()})


def pick(d,name):
    return {k[len(name)+1:]:v for k,v in d.items() if k.startswith(name+"_")}
