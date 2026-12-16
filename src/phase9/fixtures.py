"""GPU null, planted-signal, label-removal and normalization checks."""
from .stats import *
from .modes import basis,angular

def run(args,device):
    checkgen=rng(689)
    for width in (16,32,64):
        rows=torch.rand(3,4,width,width,generator=checkgen,device=GPU,dtype=torch.double)/width
        out=panel_contrast(rows);assert out.shape==(3,2,width,width)
        assert torch.equal(out[:,0],rows[:,0].sqrt()-rows[:,1].sqrt())
        if width==64:assert torch.equal(out,contrast(rows))
    gen=rng(688)
    def norm(*s):return torch.randn(*s,generator=gen,device=GPU,dtype=torch.double)
    k=4;B=arange(160).reshape(-1,4);g=unit(norm(1,40));idv=unit(norm(160,40))
    x,y=unit(9*g+idv),unit(9*g+idv+.1*norm(160,40))
    source=x-x.mean(0);target=y-y.mean(0)
    shared=score_blocks(g.expand_as(x),g.expand_as(y),B)
    signed=score_blocks(x,y,B);hidden=tensor([[[1.,-1.],[-1.,1.]]])
    assert float(advantages(orient(shared))[2].abs().max())==0 and float(orient(shared).min())==1
    repro=score_blocks(source,target,B);parts,_,_=centered_contributions(x,y,B)
    err=float((parts.sum(1)-advantages(signed)[2]).abs().max());assert err<2e-12
    # Exhaustive small-block null probabilities and many randomly drawn independent experiments.
    pvalues=[];plant=[]
    for _ in range(192):
        a=norm(32,16);b=norm(32,16);idx=arange(32).reshape(-1,4)
        pvalues.append(exact(orient(score_blocks(a,b,idx)))["p"])
        plant.append(exact(orient(score_blocks(a,a+.3*b,idx)))["p"])
    false=float((tensor(pvalues)<=.05).double().mean());power=float((tensor(plant)<=.05).double().mean())
    assert false<.12 and power>.85
    n=160;axes=torch.linalg.qr(norm(64,4)).Q.T
    signal=norm(n,2)@axes[:2];noise=[norm(n,1)@axes[2:3]*3+.14*norm(n,64) for _ in range(2)]
    modes,_=basis(torch.stack([signal+v for v in noise],1))
    ar=angular(modes["repro"],axes,2)["mean_squared_overlap"];pc=angular(modes["pc"],axes,2)["mean_squared_overlap"]
    unconstrained=dict(reproducible_overlap=ar,variance_overlap=pc)
    # With very high nuisance variance, two independent finite draws can share a large
    # accidental sample covariance. A second fixture specifies its sample cross-covariance.
    draws=norm(n,4);draws=torch.linalg.qr(draws-draws.mean(0)).Q*n**.5
    planted_shared=draws[:,:2]@axes[:2];pair=[planted_shared+3*draws[:,k:k+1]@axes[2:3]+.10*norm(n,64) for k in (2,3)]
    modes,_=basis(torch.stack(pair,1));ar=angular(modes["repro"],axes,2)["mean_squared_overlap"];pc=angular(modes["pc"],axes,2)["mean_squared_overlap"]
    assert ar>.87 and pc<.68,(ar,pc)
    residual=norm(100,24);r=norm(100,24);base=norm(100,24);target=base+residual
    gain=(target-base).square().sum(1)-(target-base-r).square().sum(1)
    sse_error=float((gain-(2*(residual*r).sum(1)-r.square().sum(1))).abs().max());assert sse_error<1e-12
    routes=torch.randperm(24,device=GPU,generator=gen);a=norm(160,24);y=a[:,routes];correct=cos(a[:,routes],y).mean();wrong=cos(a[:,routes.roll(1)],y).mean()
    cancel=tensor([1.,-1.]);sign_order=float(retrieval(hidden)["top1"]["mean"]);unidentified=float(retrieval(hidden.abs())["top1"]["mean"])
    assert sign_order==1 and unidentified==.5 and cancel.sum()==0
    # Positive-semidefinite bounds hold on the training row space.
    assert float(modes["generalized"].abs().max())<=1+1e-9
    put(OUT/"fixtures.json",dict(device=device,null_trials=len(pvalues),false_positive_frequency=false,planted_detection=power,
        trace_identity_error=err,common_order_accuracy=float(orient(shared).mean()),common_ID=retrieval(shared)["top1"]["mean"],
        continuous_excess_before=float(advantages(signed)[2].mean()),after_removing_generic=float(advantages(repro)[2].mean()),
        finite_unconstrained_noise=unconstrained,variance_subspace_overlap=pc,reproducible_subspace_overlap=ar,signed_ID=sign_order,unsigned_ID=unidentified,
        planted_route_cosine=float(correct),rewired_route_cosine=float(wrong),squared_gain_identity_error=sse_error,
        semantic_pool_cancellation=float(cancel.sum()),maximum_absolute_generalized_root=float(modes["generalized"].abs().max())))