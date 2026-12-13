"""All numerical reductions are evaluated on CUDA, including the small fixtures."""
import torch
from .device import gpu_tree


def offdiag(n):
    return ~torch.eye(n, dtype=torch.bool, device="cuda:0")


def residual(x):
    """Closed-form constrained least squares with a missing diagonal."""
    gpu_tree([x])
    x = x.double()
    n = x.shape[-1]
    if n < 3:
        raise ValueError("At least three nodes required")
    mask = offdiag(n)
    y = (x - x[...,mask].mean(-1)[...,None,None]).masked_fill(~mask, 0.)
    r, c = y.sum(-1), y.sum(-2)
    a = ((n-1)*r+c)/(n*(n-2))
    b = ((n-1)*c+r)/(n*(n-2))
    return (y-a.unsqueeze(-1)-b.unsqueeze(-2)).masked_fill(~mask, 0.)


def quartet(w):
    sym = (w + w.transpose(-2,-1))/2
    a = torch.arange(0,w.shape[-1],4,device=w.device)
    return (sym[...,a,a+1]+sym[...,a+2,a+3]-sym[...,a,a+3]-sym[...,a+1,a+2])/2


def geometry(h):
    gpu_tree([h])
    x = h.double()
    centered = x-x.mean(-2,keepdim=True)
    d = torch.cdist(centered,centered,compute_mode="donot_use_mm_for_euclid_dist").square()
    scale = d[...,offdiag(d.shape[-1])].mean(-1)
    if (scale <= 0).any():
        raise ValueError("Degenerate concept geometry")
    u = torch.nn.functional.normalize(centered,dim=-1)
    cosine = 1-u@u.transpose(-2,-1)
    return -d/scale[...,None,None], scale, x.mean(-2), cosine


def association(logp):
    mask=offdiag(logp.shape[-1])
    p=logp.double().exp()
    mass=p.masked_fill(~mask,0.).sum(-1)
    if (mass<=0).any() or (p.sum(-1)>1.00001).any():
        raise ValueError("Invalid candidate mass")
    normalized=p.masked_fill(~mask,0.)/mass.unsqueeze(-1)
    return residual(logp), normalized, mass


def ranks(x):
    """Average ranks for ties along last dimension, including a constant vector."""
    order=torch.argsort(x,dim=-1,stable=True)
    s=x.gather(-1,order).contiguous()
    lo=torch.searchsorted(s,s,right=False)
    hi=torch.searchsorted(s,s,right=True)
    return torch.empty_like(x,dtype=torch.float64).scatter_(-1,order,(lo+hi+1).double()/2)


def rank_corr(a,b):
    x,y=ranks(a),ranks(b)
    x=x-x.mean(-1,keepdim=True)
    y=y-y.mean(-1,keepdim=True)
    den=x.norm(dim=-1)*y.norm(dim=-1)
    return (x*y).sum(-1)/den  # NaN explicitly flags constant contrasts.


def cross_effect(x,mask):
    a1,a2,b1,b2=x[...,mask].unbind(0)
    return ((a1-b1)*(a2-b2)).mean(-1)


def js(p,q):
    mid=(p+q)/2
    return (torch.special.xlogy(p,p/mid.clamp_min(1e-300))+torch.special.xlogy(q,q/mid.clamp_min(1e-300))).sum(-1)/2


def theory():
    gen=torch.Generator(device="cuda:0").manual_seed(871)
    def rand(*shape):
        return torch.randn(shape,dtype=torch.float64,generator=gen,device="cuda:0")
    l=rand(8,8)
    shift=(l+rand(8,1)+rand(1,8)).log_softmax(-1)
    altered=l.clone()
    altered[0,3]+=1
    x=rand(8,5)
    g=geometry(x)[0]
    local=x.clone()
    local[0]=(x[0]+x[3])/2
    rot=torch.linalg.qr(rand(5,5)).Q
    props={"additive_invariance":(residual(l)-residual(shift)).abs().max(),
           "quartet_invariance":(quartet(l)-quartet(residual(l))).abs().max(),
           "row_balance":residual(l).sum(-1).abs().max(),"column_balance":residual(l).sum(-2).abs().max(),
           "similarity_invariance":(geometry(3*x@rot+rand(1,5))[0]-g).abs().max(),
           "edge_survives":(residual(altered)-residual(l)).abs().max(),
           "local_deformation":(geometry(local)[0]-g).abs().max(),
           "temperature_survives":(residual(l*torch.arange(1,9,device=l.device)[:,None])-residual(l)).abs().max()}
    for key,v in props.items():
        assert v.item() < 1e-10 if "invariance" in key or "balance" in key else v.item() > .001
    v=rand(4,56)
    a,b,c,d=v
    cross=((a-c)*(b-d)).mean()
    dist=lambda x,y:(x-y).square().mean()
    err=(cross-(dist(a,d)+dist(c,b)-dist(a,b)-dist(c,d))/2).abs().item()
    assert err<1e-12
    types=[]
    for label,amp,sign,shared in [("independent noise",0,1,0),("shared signal",1,1,0),("reversal",1,-1,0),("shared nuisance",0,1,1)]:
        signal=rand(2048,56)
        nuisance=shared*rand(2048,56)
        e=amp*signal+nuisance+rand(2048,56)
        f=sign*amp*signal+nuisance+rand(2048,56)
        types.append(dict(case=label,cross=(e*f).mean().item(),single=e.square().mean().item()))
    t=torch.arange(9,device="cuda:0")
    jump=(t[None,:]>=torch.arange(1,9,device=t.device)[:,None]).double()
    gradual=t.double()/8
    assert torch.equal(jump.mean(0),gradual)
    return dict(checks={k:v.item() for k,v in props.items()}|{"distance_identity":err},noise=types,
                smooth=gradual.tolist(),jump=jump.tolist(),adjusted_additive=(residual(shift)-residual(l)).tolist(),
                adjusted_edge=(residual(altered)-residual(l)).tolist(),
                cloud=x[:,:2].tolist(),translated=(x[:,:2]+2).tolist(),deformed=local[:,:2].tolist())
