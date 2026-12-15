"""Weighted nested projections, constructive counterexamples, and leakage fixtures."""
from .graph import *
from .statistics import sign_tail


def basis(x):
    u,s,_=torch.linalg.svd(x,full_matrices=False)
    cutoff=max(x.shape)*torch.finfo(x.dtype).eps*s.max()
    return u[:,s>cutoff]


def project_mask(values,groups,mask,weight):
    n=len(groups);i,j=torch.where(mask);k=int(groups.max())+1
    src=torch.nn.functional.one_hot(i,n)
    dst=torch.nn.functional.one_hot(j,n)
    block=torch.nn.functional.one_hot(groups[i]*k+groups[j],k*k)
    root=weight[i,j].sqrt()
    x=torch.cat((src,dst),1).double()*root[:,None]
    z=torch.cat((x,block.double()*root[:,None]),1)
    a,b=basis(x),basis(z)
    y=values[...,i,j]*root
    first=(y@a)@a.T;both=(y@b)@b.T
    return (first,both-first,y-both),[a.shape[1],b.shape[1]]


def parts_complete(d,groups):
    k=int(groups.max())+1
    g=torch.nn.functional.one_hot(groups,k).double();g=g/g.sum(0).clamp_min(1)
    node=d.mean(-1,keepdim=True)+d.mean(-2,keepdim=True)-d.mean((-2,-1),keepdim=True)
    centered=d-node
    means=g.T@centered@g
    block=means[...,groups[:,None],groups[None,:]]
    return node,block,centered-block


def run(args,device):
    g=generator(11);n=12
    v=torch.randn(128,2,n,n,device=GPU,dtype=torch.double,generator=g)
    group=torch.arange(n,device=GPU)%3
    mask=torch.rand(n,n,device=GPU,generator=g)>.3
    mask.fill_diagonal_(False);mask[0]=False
    w=torch.rand(n,n,device=GPU,generator=g,dtype=torch.double)+.05
    parts,ranks=project_mask(v,group,mask,w)
    observed=(v[:,0]*v[:,1]*w*mask).sum((-2,-1))
    approx=sum((x[:,0]*x[:,1]).sum(-1) for x in parts)
    err=float((approx-observed).abs().max())
    full=torch.ones_like(mask)
    ortho,_=project_mask(v,group,full,torch.ones_like(w))
    simple=parts_complete(v,group)
    analytical=float(torch.stack([(x-y.flatten(-2)).abs().max() for x,y in zip(ortho,simple)]).max())
    additive=v.mean(-1,keepdim=True)+v.mean(-2,keepdim=True)
    _,middle,remain=parts_complete(additive,group)
    assert err<1e-11 and analytical<1e-11 and max(float(middle.abs().max()),float(remain.abs().max()))<1e-12
    a=torch.rand(n,n,device=GPU,dtype=torch.double,generator=g)+.005
    nulls,null_info=balanced_nulls(a,5)
    part=partitions(n);s,t=part[0];out=weights("out",{"a":a},part[0]);reverse=weights("in",{"a":a},part[0])
    assert torch.allclose(out,normalized(a[t][:,s])) and not torch.allclose(out,reverse)
    x=v[:,0,s];y=v[:,1,t]
    dot=((out@x)*y).sum((-2,-1))
    expanded=torch.einsum("ij,fjk,fik->f",out,x,y)
    assert torch.allclose(dot,expanded,atol=1e-12)
    d=v[:32,0];d2=d.clone();d2[:,t]=float("nan")
    assert torch.equal(out@d[:,s],out@d2[:,s])
    null=a.new_ones(n,n)
    uniform=weights("out",{"a":null},part[0])
    assert torch.allclose(uniform@x,x.mean(1,keepdim=True).expand_as(y))
    individual=torch.eye(n,device=GPU,dtype=torch.double)
    assert torch.equal(individual@d,d)
    perturb=.0001*v[:32,1,s];ex=.0001*v[:32,0,t]
    change=(((out@(x[:32]+perturb))*(y[:32]+ex)).sum((-2,-1))-dot[:32]).abs()
    norm=lambda z:torch.linalg.vector_norm(z,dim=(-2,-1))
    limit=torch.linalg.matrix_norm(out,ord=2)*(norm(perturb)*norm(y[:32])+norm(x[:32])*norm(ex)+norm(perturb)*norm(ex))
    assert (change<=limit+1e-14).all()
    difference=tensor([1,.5,-1,0]);p=sign_tail(difference)["p"]
    brute=torch.cartesian_prod(*([tensor([-1.,1.])]*3))
    assert abs(p-float(((brute@difference[:3].abs())>=difference.sum()).double().mean()))<1e-14
    put(OUT/"theory.json",dict(device=device["device_id"],random_fixtures=len(v),masked_ranks=ranks,
        masked_projection_error=err,complete_projection_error=analytical,max_triple_identity_error=float((dot-expanded).abs().max()),
        sign_fixture=p,unchanged_observer_after_poisoning_targets=True,uniform_graph_is_mean=True,
        stability_fixtures=len(change),null_fixture=null_info))
