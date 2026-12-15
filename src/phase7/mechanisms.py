"""Competing history models with common neutral labels and cross-wording validation."""
from math import factorial
from .common import *
from .inference import cohort
from .compression import cos

def conditional(u,v,q):
    return prob((u.transpose(-1,-2)@q@v).clamp_min(1e-18))

def predict(f):
    mass,u,v,b,prop=f
    emission=prob(v.transpose(-1,-2)*prop.unsqueeze(-2))
    return mass.unsqueeze(-1)*(u@b@emission)

def prepare(ref,pop,k):
    a=ref["neutrals"][:3].mean(0)
    q=prob(a);u,v=[pop[f"co_dc_{k}_{z}"] for z in ("u","v")]
    b=conditional(u,v,q)
    prop=q.sum(0)
    return a.sum(-1),u,v,b,prop

def fitted(a,base,model,penalty):
    m0,u0,v0,b0,p0=base
    q=prob(a)
    def ext(v):return v.expand(len(q),*v.shape)
    mass=a.sum(-1) if model in ("D","F") else ext(m0)
    pr=q.sum(-2) if model in ("D","F") else ext(p0)
    u,v=ext(u0),ext(v0);k=u.shape[-1]
    base_b=ext(b0)
    b=conditional(u,v,q) if model in ("A","C","F") else base_b
    if model in ("A","D","neutral"):return mass,u,v,b,pr
    assert model in ("B","C","F")
    ai=u0.argmax(1);aj=v0.argmax(1)
    anchors_out=u0.argmax(0);anchors_in=v0.argmax(0)
    # Fixed anchors tie each context's labels to the learned reference. Destinations have
    # exactly one anchor per group even under a change in their marginal probability.
    def labels(score,base_onehot,anchors):
        score=score+penalty*base_onehot
        label=score.argmax(-1)
        label[:,anchors]=torch.arange(k,device=GPU)
        return onehot(label,k)
    def cost(uu,vv,bb):
        h=predict((torch.ones_like(mass),uu,vv,bb,pr))
        loss=-(q*h.clamp_min(1e-25).log()).sum((-1,-2))
        switch=(uu.argmax(-1)!=ai).sum(1)+((vv.argmax(-1)!=aj)*q.sum(-2)).sum(1)
        return loss+penalty*switch
    prev=cost(u,v,b)
    for j in range(5):
        nu=labels(q@v@b.clamp_min(1e-18).log().transpose(-1,-2),u0,anchors_out)
        nb=conditional(nu,v,q) if model in ("C","F") else b
        col=q.transpose(-1,-2)@nu@nb.clamp_min(1e-18).log()
        sizes=(pr.unsqueeze(-2)@v).clamp_min(1e-18).log()
        nv=labels(col/q.sum(-2).clamp_min(1e-15).unsqueeze(-1)-sizes,v0,anchors_in)
        nb=conditional(nu,nv,q) if model in ("C","F") else b
        loss=cost(nu,nv,nb)
        accept=loss<prev-1e-9
        if not accept.any():break
        u,v,b=[torch.where(accept[:,None,None],x,orig) for x,orig in ((nu,u),(nv,v),(nb,b))]
        prev=torch.where(accept,loss,prev)
    return mass,u,v,b,pr

def normalized_comparison(fitted_sqrt,actual):
    z=fitted_sqrt.unflatten(1,(2,2));x=z[:,:,0]-z[:,:,1]
    y=actual.sqrt().unflatten(1,(2,2)).flip(1)
    actual_diff=y[:,:,0]-y[:,:,1]
    mid=actual.sqrt().unflatten(1,(2,2));own=mid[:,:,0]-mid[:,:,1]
    en=x.square().mean((1,2,3));dp=(x*actual_diff).mean((1,2,3))
    alignment=cos(x.flatten(2),actual_diff.flatten(2)).mean(1)
    return dict(mse=(x-actual_diff).square().mean((1,2,3)),cos=alignment,
        accuracy=(torch.where(alignment.abs()<=1e-9,0.,alignment).sign()+1)/2,
        energy=en,dot=dp,in_sample_delta_mse=(x-own).square().mean((1,2,3)),
        absolute_rewrite_h2=.5*((z-y)**2).sum(-1).mean((1,2,3)),
        absolute_own_h2=.5*((z-mid)**2).sum(-1).mean((1,2,3)))

def attribution(actual,factors):
    n=len(actual)
    arms=[x.reshape(n,2,2,*x.shape[1:]) for x in factors]
    def state(mask):
        return predict(tuple(x[:,:,0 if mask&(1<<i) else 1] for i,x in enumerate(arms)))
    states=[state(mask) for mask in range(32)]
    contrib=[]
    for j in range(5):
        value=torch.zeros_like(states[0])
        for mask in range(32):
            if mask&(1<<j):continue
            s=mask.bit_count();weight=factorial(s)*factorial(4-s)/factorial(5)
            value+=weight*(states[mask|(1<<j)]-states[mask])
        contrib.append(value)
    a=actual.unflatten(1,(2,2));observed=a[:,:,0]-a[:,:,1]
    contrib.append(observed-(states[31]-states[0]))
    cs=torch.stack(contrib,2)
    err=float((cs.sum(2)-observed).abs().max());assert err<2e-12
    # Signed covariance attribution sums exactly to the cross-rewrite inner product.
    cov=(cs*observed.flip(1)[:,:,None]).sum((-1,-2)).mean(1)
    self_cov=(cs*cs.flip(1)).sum((-1,-2)).mean(1)
    cross=torch.einsum("nfkij,nflij->nkl",cs,cs.flip(1))/2
    vs=(observed*observed.flip(1)).sum((-1,-2)).mean(1)
    assert (cov.sum(1)-vs).abs().max()<1e-10
    names=["source_mass","source_membership","destination_membership","interaction","destination_propensity","edge_residual"]
    return dict(max_conservation_error=err,total_cross_wording=summary(vs,612),cross_term_matrix=cross.mean(0).tolist(),
        factors={k:dict(covariance=summary(cov[:,i],613),own_reproducible_energy=summary(self_cov[:,i],614),
        mean_energy=summary(cs[:,:,i].square().sum((-1,-2)).mean(1),615)) for i,k in enumerate(names)})

def evaluate(m,stage):
    _,p,ok,sp=old(m);p=p[...,:64]
    if stage=="fresh":
        test,elig=cohort(m,"core",read(OUT/"design.json")["assigned"])
        y=test[elig,...,:64]
    else:y=p[ok&sp["test"]]
    val=p[ok&sp["validate"]]
    train=p[ok&sp["train"]]
    pop=load_arrays(OUT/"population"/(m+".npz"));ref=load_arrays(V6/"calibration"/(m+".npz"))
    z=train.sqrt().flatten(0,1).flatten(1);center=z.mean(0)
    _,_,vt=torch.linalg.svd(z-center,full_matrices=False)
    rows=[];alloc={};selections={};cases={}
    for k in (4,8,16):
        base=prepare(ref,pop,k)
        for covar in ("neutral","A","B","C","D","E","F"):
            def calc(data,penalty):
                if covar=="E":
                    basis=vt[:k*(k-1)];x=data.sqrt().flatten(2)
                    fr=((x-center)@basis.T@basis+center).unflatten(-1,(64,64))
                    return normalized_comparison(fr,data),None
                fac=fitted(data.flatten(0,1),base,covar,penalty)
                pred=predict(fac)
                assert (pred.sum(-1)-fac[0]).abs().max()<1e-10 and (pred>=0).all()
                return normalized_comparison(pred.unflatten(0,(-1,4)).sqrt(),data),fac
            grid=(.02,.1,.4,1.) if covar in ("B","C","F") else (0.,)
            best=min(grid,key=lambda pen:float(calc(val,pen)[0]["mse"].mean()))
            stat,fac=calc(y,best)
            if fac is not None:
                for j,side in ((1,"source"),(2,"destination")):
                    labs=fac[j].argmax(-1).unflatten(0,(-1,2,2))
                    change=labs!=base[j].argmax(-1)
                    stat[side+"_switch_fraction"]=change.double().mean((1,2,3))
                    stat[side+"_order_switch"]=(labs[:,:,0]!=labs[:,:,1]).double().mean((1,2))
                    ix=(change[:,0]&change[:,1]).sum((1,2));union=(change[:,0]|change[:,1]).sum((1,2))
                    stat[side+"_switch_jaccard_observed"]=torch.where(union>0,ix/union.clamp_min(1),0.).double()
                    stat[side+"_switch_nonempty"]=(union>0).double()
            a=stat["accuracy"];active=a!=.5
            cost={"neutral":0,"A":k*(k-1),"B":128,"C":128+k*(k-1),"D":128-k,"E":k*(k-1),"F":256-k+k*(k-1)}[covar]
            rows.append(dict(model=m,cohort=stage,k=k,mechanism=covar,penalty=best,
                dynamic_entries_including_labels=cost,tolerance=1e-9,scale=1.,ties=int((~active).sum()),conditional=float(a[active].mean()) if active.any() else None,
                **{key:summary(v,713) for key,v in stat.items()}))
            if k==8 and covar=="F":
                alloc=attribution(y,fac)
                first={1:"source",2:"destination"}
                for j,side in first.items():cases[side+"_first_family_labels"]=fac[j].argmax(-1)[:4].tolist()
            selections[f"{covar}_{k}"]=best
    return dict(rows=rows,allocation=alloc,chosen_penalties=selections,cases=cases)

def synthetic():
    k=4;n=16;u=onehot(torch.arange(n,device=GPU)%k,k);v=onehot(torch.arange(n,device=GPU)//4,k)
    b=prob(.05+torch.eye(k,device=GPU,dtype=torch.double));m=tensor([.4]*n);t=tensor([1.]*n)
    base=(m,u,v,b,t)
    alt=(m,u,v,b.roll(1,-1),t)
    interaction=predict(alt)[None];source=m.clone();source[1]*=.4
    propensity=predict((source,u,v,b,t))[None]
    fitted_a=predict(fitted(interaction,base,"A",0.))
    fitted_d=predict(fitted(propensity,base,"D",0.))
    u1=u.clone();u1[[6,9]]=u1[[9,6]]
    moved=predict((m,u1,v,b,t))[None]
    fitted_b=predict(fitted(moved,base,"B",.02))
    er=[float((fitted_a-interaction).abs().max()),float((fitted_d-propensity).abs().max()),float((fitted_b-moved).abs().max())]
    assert max(er)<1e-10,er
    return dict(interaction_recovery=er[0],propensity_recovery=er[1],membership_recovery=er[2])

def run(args,device):
    stage=args[0] if args else "archive"
    models={m:evaluate(m,stage) for m in MODELS}
    rows_csv("mechanisms_"+stage+".csv",[r for x in models.values() for r in x["rows"]])
    put(OUT/("mechanisms_"+stage+".json"),dict(device=device,models=models,recovery=synthetic(),
        attribution="Five-factor averaged telescoping decomposition on absolute probabilities. The explicit edge residual closes every family, wording and edge. Signed cross-wording contributions can cancel."))
