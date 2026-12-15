"""Paired cross-architecture alignment, generic-direction controls and held family retrieval."""
from .development import *


def inverse_root(c,pen):
    e,u=torch.linalg.eigh(c)
    return (u*(e.clamp_min(0)+pen).clamp_min(1e-16).rsqrt())@u.T


def archive_pair(phase):
    if phase=="fresh":
        from .inference import full_cohort
        panels=[full_cohort(m,"core") for m in MODELS]
        ids=sorted(set(panels[0][0])&set(panels[1][0]))
        laws=[p[[keys.index(i) for i in ids]] for keys,p in panels]
        by={f["id"]:f for f in read(DATA/"families.json")}
        return [by[i] for i in ids],[contrast(p).flatten(2) for p in laws]
    one=archive("qwen",phase);two=archive("phi",phase);both=one[2]&two[2]
    return [f for f,b in zip(one[0],both.tolist()) if b],[contrast(z[1][both]).flatten(2) for z in (one,two)]


def paired_maps(x,y,xh,yh,n,rank,full_controls,fs,fh,same,reverse,m,t):
    x=x[:n];y=y[:n];rows=[]
    # Compare linear transforms in separate empirical source and target subspaces.
    a,b=stack(x,y)
    d=min(32,len(a)-1,a.shape[1],b.shape[1]);r=min(rank,d)
    ux=torch.linalg.svd(a,full_matrices=False).Vh[:d]
    uy=torch.linalg.svd(b,full_matrices=False).Vh[:d]
    X=a@ux.T;Y=b@uy.T;H=xh@ux.T
    cx=X.T@X/len(X);cy=Y.T@Y/len(Y);c=X.T@Y/len(X)
    wx=inverse_root(cx,.05*cx.diagonal().mean());wy=inverse_root(cy,.05*cy.diagonal().mean())
    tiny=inverse_root(cx,1e-8*cx.diagonal().mean());tiny_y=inverse_root(cy,1e-8*cy.diagonal().mean())
    eps=.3*cx.diagonal().mean().clamp_min(1e-16)
    reg=torch.linalg.solve(cx+eps*eye(d),c)
    def score(label,pred):
        dims=pred if pred.shape[-1]==yh.shape[-1] else pred@uy
        vals=angle(dims,yh)
        z1=residual(dims[:,0],direction(y));z2=residual(yh[:,1],direction(y))
        sim=(unit(z1)@unit(z2).T).abs()
        groups=historical_blocks(fh,torch.ones(len(fh),device=GPU,dtype=torch.bool),4,"fresh" if fh[0]["id"].startswith("V") else "schedule")
        acc=torch.stack([retrieval(sim[g][:,g])["top1"].mean() for g in groups]) if groups else None
        rows.append(dict(source=m,target=t,scope="corresponding" if same else "disjoint_off",train_families=n,rank=r,
            method=label,agreement=float(vals.mean()),accuracy=float(orient(vals).mean()),top1=float(acc.mean()) if acc is not None else None,
            complete_quartets=len(groups)))
    # Use fitted values to derive the optimal rank restriction for the fitted least-squares prediction.
    v=torch.linalg.svd(X@reg,full_matrices=False).Vh[:r]
    score("reduced_ridge",H@reg@v.T@v)
    if not full_controls:return rows
    score("ridge",H@reg)
    u,sv,vh=torch.linalg.svd(c,full_matrices=False)
    score("procrustes",H@u@vh)
    # Cross covariance singular directions form a paired, shared factor description. Fit source coefficients on those scores.
    h=X@u[:,:r];coef=torch.linalg.lstsq(h,Y,driver="gels").solution
    score("PLS",H@u[:,:r]@coef)
    score("shared_factor",H@u[:,:r]@torch.diag(sv[:r]/cx.diagonal().mean().clamp_min(1e-16))@vh[:r])
    for lab,lp,rp in (("CCA",tiny,tiny_y),("regularized_CCA",wx,wy)):
        u1,sval,v1=torch.linalg.svd(lp@c@rp,full_matrices=False)
        score(lab,H@lp@u1[:,:r]@torch.diag(sval[:r])@v1[:r]@torch.linalg.inv(rp))
    if same:
        score("zero_shot",xh)
        neutral=refs(m)["a"].flatten();other=refs(t)["a"].flatten()
        score("neutral_rescaling",xh*((other+1e-9)/(neutral+1e-9)).sqrt())
        den=a.square().sum(0);coef=(a*b).sum(0)/(den+.03*den.mean())
        score("paired_diagonal",xh*coef)
        # Matched association cells only. Estimate an actual one-to-one permutation on the top 64 per subject.
        ix=a.square().mean(0).argsort(descending=True)[:64];iy=b.square().mean(0).argsort(descending=True)[:64]
        sim=unit(a[:,ix].T)@unit(b[:,iy].T).T;assignment=matching(sim)
        z=torch.zeros_like(yh);z[:,:,iy[assignment]]=xh[:,:,ix]
        score("paired_permutation64",z)
        # Architecture-specific signed modules summarize their corresponding full edge sets.
        scorex=load_arrays(OUT/"representations"/(m+".npz"))["signed_edge_modules"]
        scorey=load_arrays(OUT/"representations"/(t+".npz"))["signed_edge_modules"]
        bx=onehot(scorex,64);by=onehot(scorey,64)
        bx=bx/bx.norm(dim=0).clamp_min(1);by=by/by.norm(dim=0).clamp_min(1)
        xl=a@bx;yr=b@by;ll,rr=ridge_factors(xl,yr,.3)
        score("context_module_alignment",(xh@bx)@ll@rr@by.T)
    for label in ("wrong_families","random_order_sign","matched_schedule_mismatch","generic_removed"):
        xx,yy=x,y
        if label=="wrong_families":yy=y[torch.randperm(n,device=GPU,generator=rng(344))]
        if label=="matched_schedule_mismatch":
            strata=tensor([f["index"]%16 for f in fs[:n]],torch.long)
            perm=arange(n)
            for st in strata.unique():
                j=arange(n)[strata==st];perm[j]=j.roll(1)
            yy=y[perm]
        if label=="random_order_sign":
            yy=y*(torch.randint(2,(n,1,1),device=GPU,generator=rng(346))*2-1)
        if label=="generic_removed":
            xx=residual(x,direction(x));yy=residual(y,direction(y))
        ll,rr=ridge_factors(*stack(xx,yy),.3)
        z=(residual(xh,direction(x)) if label=="generic_removed" else xh)@ll@rr
        score(label,z)
    return rows


def run(args,device):
    phase=args[0] if args else "historical"
    f,train=archive_pair(6);h,test=archive_pair(7 if phase=="historical" else "fresh")
    result=[];sp,tg=[coordinates(v,"off") for v in partitions()[0]]
    for j,(m,t) in enumerate((("qwen","phi"),("phi","qwen"))):
        x=train[j];y=train[1-j];xh=test[j];yh=test[1-j]
        for same in (True,False):
            a,b,aa,bb=(x,y,xh,yh) if same else (x[:,:,sp],y[:,:,tg],xh[:,:,sp],yh[:,:,tg])
            for n in (4,8,16,32,64,128,len(f)):
                for rank in (1,4,8,16):
                    result+=paired_maps(a,b,aa,bb,n,rank,n==len(f) and rank==8,f,h,same,j,m,t)
        print(m,phase,len(result),flush=True)
    table("alignment_"+phase,result)
