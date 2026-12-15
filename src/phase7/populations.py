"""Probability-weighted source and response populations learned from independent reference rows."""
from .common import *

EPS=1e-18


def fit_given(q,u,v,degree=True):
    block=prob((u.T@q@v).clamp_min(EPS))
    col=q.sum(0) if degree else torch.ones_like(q[0])
    emission=prob(v.T*col)
    return block,emission


def metrics(q,h):
    kl=torch.special.xlogy(q,q.clamp_min(EPS)/h.clamp_min(EPS)).sum(-1).mean()
    h2=.5*(q.sqrt()-h.sqrt()).square().sum(-1).mean()
    return float(kl),float(h2)


def spectral(q,k,seed):
    tau=q.sum()/len(q)
    m=(q.sum(1)+tau).rsqrt()[:,None]*q*(q.sum(0)+tau).rsqrt()
    l,_,r=torch.linalg.svd(m,full_matrices=False)
    u=cluster(unit(l[:,:k]),k,seed)
    v=cluster(unit(r[:k].T),k,seed+1)
    return u,v


def assign(scores,old,k):
    # Anchor one least-cost member of each old group. This keeps all k conditional laws identifiable.
    best=scores.max(1).values
    loss=best[:,None]-scores
    loss=loss.masked_fill(~onehot(old,k).bool(),torch.inf)
    winners=loss.argmin(0)
    labels=scores.argmax(1)
    labels[winners]=torch.arange(k,device=GPU)
    return labels


def hard(q,k,seed,tied=False,degree=True,init=None):
    i,j=spectral(q,k,seed) if init is None else init
    if tied:j=i.clone()
    u,v=onehot(i,k),onehot(j,k)
    b,e=fit_given(q,u,v,degree)
    current=metrics(q,u@b@e)[0]
    for _ in range(35):
        row=q@v@b.clamp_min(EPS).log().T
        def column(z,bb,vv):
            sizes=(q.sum(0)@vv) if degree else vv.sum(0)
            return (q.T@z)@bb.clamp_min(EPS).log()-q.sum(0)[:,None]*sizes.clamp_min(EPS).log()
        ni=assign(row+column(u,b,v) if tied else row,i,k)
        nu=onehot(ni,k)
        if tied:
            nj=ni
        else:
            nb,_=fit_given(q,nu,v,degree)
            nj=assign(column(nu,nb,v),j,k)
        nv=onehot(nj,k)
        nb,ne=fit_given(q,nu,nv,degree)
        loss=metrics(q,nu@nb@ne)[0]
        if loss>=current-1e-12:break
        i,j,u,v,b,e,current=ni,nj,nu,nv,nb,ne,loss
    return u,v,b,e,current


def soft(q,u,v,iterations=100):
    k=u.shape[1]
    u=prob(.96*u+.04/k)
    v=prob(.96*v+.04/k)
    b,e=fit_given(q,u,v)
    for _ in range(iterations):
        ratio=q/(u@b@e).clamp_min(EPS)
        u=prob((u*((ratio@e.T)@b.T)).clamp_min(EPS))
        ratio=q/(u@b@e).clamp_min(EPS)
        b=prob((b*((u.T@ratio)@e.T)).clamp_min(EPS))
        ratio=q/(u@b@e).clamp_min(EPS)
        e=prob((e*((u@b).T@ratio)).clamp_min(EPS))
    v=prob(((u.mean(0)@b)[:,None]*e).T)
    return u,v,b,e,metrics(q,u@b@e)[0]


def canonical(q,words):
    ix=tensor(sorted(range(len(words)),key=words.__getitem__),torch.long)
    return q[ix][:,ix],ix,ix.argsort()


def hierarchy(q,ou,iv):
    out={}
    i,j=ou.argmax(1),iv.argmax(1)
    for k in range(ou.shape[1],1,-1):
        u,v=onehot(i,k),onehot(j,k)
        b,e=fit_given(q,u,v)
        out[k]=(u,v,b,e,metrics(q,u@b@e)[0])
        if k==2:break
        for side in range(2):
            z=onehot(i,int(i.max())+1).T@q@onehot(j,int(j.max())+1)
            x=z if side==0 else z.T
            fit=lambda s:phi(s).sum(-1)-phi(s.sum(-1))
            delta=fit(x)[:,None]+fit(x)[None,:]-fit(x[:,None,:]+x[None,:,:])
            delta.masked_fill_(~torch.triu(torch.ones_like(delta,dtype=torch.bool),1),torch.inf)
            a,b0=divmod(int(delta.argmin()),len(delta))
            labels=i if side==0 else j
            labels=torch.where(labels==b0,a,labels)
            labels-= (labels>b0).long()
            if side==0:i=labels
            else:j=labels
    return out


def build(m):
    ref=load_arrays(V6/"calibration"/(m+".npz"))
    neu=ref["neutrals"]
    # Three neutral histories train; fourth neutral and archived families quantify external fit.
    q0=prob(neu[:3].mean(0))
    q,ix,undo=canonical(q0,WORDS)
    _,p,ok,split=old(m)
    held=prob(p[split["validate"]&ok,:,:,:64])
    rows=[];params={};history={}
    for k in SIZES:
        spec=spectral(q,k,181)
        candidates={}
        for method,tied,deg in (("co_dc",False,True),("co_uniform",False,False),("tied_dc",True,True)):
            attempts=[hard(q,k,501+17*s,tied,deg) for s in range(4)]
            best=min(attempts,key=lambda e:e[-1])
            candidates[method]=best
            history[f"{method}_{k}"]=dict(losses=[a[-1] for a in attempts],
                source_ari=[float(adjusted_rand(best[0].argmax(1),a[0].argmax(1))) for a in attempts],
                target_ari=[float(adjusted_rand(best[1].argmax(1),a[1].argmax(1))) for a in attempts])
        if k==16:
            hierarchy_fits=hierarchy(q,*candidates["co_dc"][:2])
        u,v=map(lambda lab:onehot(lab,k),spec)
        b,e=fit_given(q,u,v)
        candidates["spectral"]=(u,v,b,e,metrics(q,u@b@e)[0])
        candidates["mixed"]=soft(q,*candidates["co_dc"][:2])
        if k==8:
            v=onehot(ref["comm"][ix],k)
            b,e=fit_given(q,v,v)
            candidates["phase6"]=(v,v,b,e,metrics(q,v@b@e)[0])
        for method,val in candidates.items():
            u,v,b,e,train=val
            u,v,e=u[undo],v[undo],e[:,undo]
            h=u@b@e
            neutral_kl,neutral_h=metrics(prob(neu[3]),h)
            val_kl,val_h=metrics(held,h)
            assert torch.max((h.sum(-1)-1).abs())<1e-10 and (h>=0).all()
            key=f"{method}_{k}"
            params.update({key+"_"+a:t for a,t in (("u",u),("v",v),("b",b),("e",e))})
            complexity=(64*(k-1)+k*(k-1)+k*(64-1) if method=="mixed" else (0 if method=="co_uniform" else 64-k)+k*(k-1))
            rows.append(dict(model=m,method=method,k=k,train_kl=train,
                neutral_kl=neutral_kl,neutral_h2=neutral_h,validation_kl=val_kl,validation_h2=val_h,
                membership_integers=0 if method=="mixed" else (64 if method in ("phase6","tied_dc") else 128),
                real_parameters=complexity,source_target_ari=float(adjusted_rand(u.argmax(1),v.argmax(1)))))
    for k in SIZES:
        u,v,b,e,train=hierarchy_fits[k]
        u,v,e=u[undo],v[undo],e[:,undo]
        h=u@b@e
        nk,nh=metrics(prob(neu[3]),h);vk,vh=metrics(held,h)
        key=f"nested_{k}"
        params.update({key+"_"+a:t for a,t in (("u",u),("v",v),("b",b),("e",e))})
        rows.append(dict(model=m,method="nested",k=k,train_kl=train,neutral_kl=nk,neutral_h2=nh,
            validation_kl=vk,validation_h2=vh,membership_integers=128,real_parameters=k*(k-1)+64-k,
            source_target_ari=float(adjusted_rand(u.argmax(1),v.argmax(1)))))
    choice=min(rows,key=lambda r:(r["validation_h2"],r["real_parameters"],r["k"]))
    audited={}
    for k in (4,8,16):
        ck=f"co_dc_{k}"
        groups=[]
        for a in neu:
            qq=prob(a)[ix][:,ix]
            u,v,*_=hard(qq,k,501)
            groups.append((u[undo].argmax(1),v[undo].argmax(1)))
        audited[str(k)]={axis:[float(adjusted_rand(groups[i][z],groups[j][z])) for i in range(4) for j in range(i)]
                          for z,axis in enumerate(("source","destination"))}
    checkpoint(OUT/"population"/(m+".npz"),**params)
    return rows,dict(selected=choice,initialization=history,neutral_stability=audited)


def fixtures():
    k=3;n=24
    i=torch.arange(n,device=GPU)%k
    j=torch.arange(n,device=GPU)//8
    u,v=onehot(i,k),onehot(j,k)
    b=tensor([[.85,.03,.12],[.06,.86,.08],[.12,.10,.78]])
    col=torch.linspace(.6,1.4,n,device=GPU,dtype=torch.double)
    e=prob(v.T*col)
    q=u@b@e
    f=hard(q,k,109)
    source=float(adjusted_rand(f[0].argmax(1),i));dest=float(adjusted_rand(f[1].argmax(1),j))
    loss=f[-1]
    independent=prob(col).expand(n,-1)
    null=hard(independent,k,145,init=(i,j))[-1]
    words=[f"v{r:02}" for r in range(n)]
    p=torch.randperm(n,device=GPU,generator=rng(878))
    qa,ia,inv=canonical(q,words)
    qb,ib,back=canonical(q[p][:,p],[words[t] for t in p.tolist()])
    assert torch.equal(qa,qb) and source>.99 and dest>.99 and max(abs(loss),abs(null))<1e-10
    # A different input ordering with the same lexical labels must agree after mapping back.
    bb=hard(qb,k,109)
    ha=f[0]@f[2]@f[3]; hb=(bb[0]@bb[2]@bb[3])[back][:,back]
    assert torch.allclose(ha[p][:,p],hb,atol=1e-12)
    return dict(known_source_ari=source,known_destination_ari=dest,known_kl=loss,
                rank_one_kl=null,permutation_max_error=float((ha[p][:,p]-hb).abs().max()))


def run(args,device):
    checks=fixtures()
    if args==["fixtures"]:
        print(checks,flush=True);return
    rows=[];results={}
    for model in MODELS:
        r,results[model]=build(model)
        rows+=r
        print(model,results[model]["selected"],flush=True)
    rows_csv("population_models.csv",rows)
    put(OUT/"population.json",dict(device=device,models=results,fixtures=checks,grid=rows))
