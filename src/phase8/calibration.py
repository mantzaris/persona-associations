"""Synthetic ground truth, exact test calibration and algebraic invariants."""
from .statistics import *
from .geometry import gaussian_positive
from .coupling import moments


def run(args,device):
    gen=rng(745);n=72;p=18
    gaussian=lambda *shape:torch.randn(*shape,device=GPU,dtype=torch.double,generator=gen)
    x=gaussian(n,2,p);y=gaussian(n,2,12)
    xc=x-x.mean(0);a,b=xc.unbind(1)
    m=(a+b)/2;noise=(a-b)/2
    c,w=moments(x)
    inertia_error=float((c-(m.T@m-noise.T@noise)/(n-1)).abs().max())
    aa,bb=stack(x,y);l,r=ridge_factors(aa,bb,.3)
    pen=.3*aa.square().sum()/len(aa)
    b1=torch.linalg.solve(aa.T@aa+pen*eye(p),aa.T@bb)
    ridge_error=float((l@r-b1).abs().max())
    assert max(inertia_error,ridge_error)<1e-10
    # Calibration of independent target assignment, including repeated top choices and numerical ties.
    maps=gaussian(24,4,4)
    maps[:3,0,0]=maps[:3,0,1]=10
    exact,_,vals=permutation_law(maps,1e-8)
    pmf=tensor([1.])
    for v in vals:
        new=pmf.new_zeros(len(pmf)+48)
        for off in range(49):
            new[off:off+len(pmf)]+=pmf*(v==off).double().mean()
        pmf=new
    ix=torch.randint(24,(12000,len(vals)),device=GPU,generator=gen)
    observed=vals[arange(len(vals)),ix].sum(1)
    pv=pmf.flip(0).cumsum(0).flip(0)[observed]
    sign_table=exact_binomial(48)
    # Unequal positive/negative magnitudes make the sign-null distribution strongly asymmetric.
    draw=gaussian(12000,48);diff=torch.where(draw>0,3*draw,draw)
    ps=sign_table[48,(diff>0).sum(1)]
    controls={}
    for strength in (0.,.6,1.2):
        # A rank-one global component and a planted independent signed pair on dimensions 0 and 9.
        load=unit(gaussian(1,p))[0];load[[0,9]]=0;load=unit(load[None])[0]
        truth=gaussian(512,n,1)*load[None,None,:]
        latent=gaussian(512,n)
        truth[:,:,0]+=strength*latent;truth[:,:,9]-=strength*latent
        z=truth[:,:,None,:]+gaussian(512,n,2,p)
        z=z-z.mean(1,keepdim=True)
        z=z-(z@load)[:,:,:,None]*load
        cross=(z[:,:,0].transpose(1,2)@z[:,:,1]+z[:,:,1].transpose(1,2)@z[:,:,0])/(2*(n-1))
        iii,jjj=torch.triu_indices(p,p,1,device=GPU);order=cross[:,iii,jjj].abs().argsort(1,descending=True)
        ix=((iii==0)&(jjj==9)).nonzero()[0,0]
        controls[str(strength)]=dict(planted_covariance=-strength**2,observed=float(cross[:,0,9].mean()),
            top1_recovery=float((order[:,0]==ix).double().mean()),sign_recovery=float((cross[:,0,9]<0).double().mean()))
    # Gaussian sign law and variance, evaluated independently at prescribed angles.
    geometry=[]
    for dim in (1,4,16,64):
        for rho in (-.5,0.,.25,.75):
            first=gaussian(10000,dim);second=rho*first+(1-rho*rho)**.5*gaussian(10000,dim)
            value=(first*second).mean(1)
            theory=float(gaussian_positive(tensor([rho]),dim)[0])
            geometry.append(dict(d=dim,rho=rho,mean=float(value.mean()),expected=rho,variance=float(value.var()),theory_variance=(1+rho*rho)/dim,
                positive=float((value>0).double().mean()),predicted=theory))
    # Construct nondegenerate disjoint blocks and falsify direct access to hidden coordinates.
    law=gaussian(30,2,64,64);s,t=[coordinates(v,"off") for v in partitions()[0]]
    a,b=matrices(law,s,t);g=fit_graph(a,b,tensor([.1]*len(s)),tensor([.1]*len(t)),16,4)
    before=graph_predict(a,g,len(t));tampered=law.flatten(2).clone()
    tampered[:,:,t]=gaussian(*tampered[:,:,t].shape);aa,_=matrices(tampered.unflatten(2,(64,64)),s,t)
    assert torch.equal(before,graph_predict(aa,g,len(t))) and before.norm()>0 and not torch.isin(s,t).any()
    delta=gaussian(*a.shape)*.01;yp=graph_predict(a+delta,g,len(t));op=graph_predict(eye(len(s)),g,len(t))
    clipped=g["weights"].clone();clipped[0]=0
    alt=graph_predict(a+delta,g,len(t),weights=clipped);op2=graph_predict(eye(len(s)),g,len(t),weights=clipped)
    bound=a.norm(dim=-1)*torch.linalg.matrix_norm(op-op2,2)+delta.norm(dim=-1)*torch.linalg.matrix_norm(op2,2)
    assert ((before-alt).norm(dim=-1)<=bound+1e-10).all()
    put(OUT/"calibration.json",dict(device=device,cross_indefinite_identity_error=inertia_error,ridge_identity_error=ridge_error,
        assignment_type1_05=float((pv<=.05).double().mean()),assignment_type1_0125=float((pv<=.0125).double().mean()),
        asymmetric_sign_type1_05=float((ps<=.05).double().mean()),experiments=12000,ground_truth=controls,projection=geometry,
        boundary_probe_unchanged=True,explicit_matrix_action_error=float((a@op-before).abs().max()),maximum_deletion_bound_ratio=float(((before-alt).norm(dim=-1)/bound).max())))
