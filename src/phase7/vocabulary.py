"""Held new-to-new submatrices under nested, selected vocabularies and eight fresh concepts."""
from .common import *
from .populations import hard,canonical
from .observer import direction
from .compression import cos
from .inference import cohort

def expand(oo,no,on,u,v):
    # Only core-to-core, new-to-core and core-to-new inputs are accepted.
    b=(u/u.sum(0).clamp_min(1)).T@oo@v
    col=oo.sum(0);e=prob(v.T*col)
    source=(prob(no)@(prob(b)@e).clamp_min(1e-25).log().T).argmax(1)
    dest=(prob(on.T)@prob((u@b).T).clamp_min(1e-25).log().T).argmax(1)
    uu=onehot(source,u.shape[1]);vv=onehot(dest,v.shape[1])
    m=no.sum(1)/(uu@b).sum(1).clamp_min(1e-18)
    theta=on.sum(0)/((u@b@vv.T).sum(0)).clamp_min(1e-18)
    return m[:,None]*(uu@b@vv.T)*theta,uu,vv

def score(pred,truth):
    pre=pred.clamp_min(0);rows=pre.sum(1,keepdim=True)
    pre=pre/rows.clamp_min(1)
    add=lambda x:torch.cat((x,(1-x.sum(1,keepdim=True)).clamp_min(0)),1)
    h=.5*(add(pre).sqrt()-add(truth).sqrt()).square().sum(1)
    tv=.5*(add(pre)-add(truth)).abs().sum(1)
    return dict(rmse=float((pre-truth).square().mean().sqrt()),h2=float(h.mean()),tv=float(tv.mean()),
        truth_new_capture=float(truth.sum(1).mean()),prediction_new_capture=float(pre.sum(1).mean()),
        rescaled_rows=int((rows>1).sum()),target_rows=len(truth))

def interpolation(a,oo,rank,side):
    u,s,v=torch.linalg.svd(oo,full_matrices=False)
    r=min(rank,len(s))
    pinv=v[:r].T@(torch.diag(s[:r]/(s[:r].square()+.01*s.square().mean()))@u[:,:r].T)
    return a@pinv if side=="source" else pinv@a

def archive(m):
    data={n:load_arrays(V6/"pilots"/m/f"n{n}.npz")["p"] for n in (64,128,256)}
    words={n:read(V6/"pilots"/m/f"n{n}.json")["cues"] for n in data}
    out=[];exp={}
    prepared=load_arrays(OUT/"population"/(m+".npz"))
    for h,n in ((64,128),(64,256),(128,256)):
        assert words[h]==words[n][:h]
        a=data[n];oo=data[h];no=a[h:,:h];on=a[:h,h:];truth=a[h:,h:]
        for k in (4,8,16):
            if h==64:u,v=[prepared[f"co_dc_{k}_"+x] for x in ("u","v")]
            else:
                can,_,inv=canonical(prob(oo),words[h]);u,v,*_=hard(can,k,501);u,v=u[inv],v[inv]
            pred,un,vn=expand(oo,no,on,u,v)
            adaptive=interpolation(no,oo,k,"source")@on
            uniform=no.sum(1)[:,None]*on.sum(0)/oo.sum()
            for name,arr in (("population",pred),("ridge_cur",adaptive),("independent_strength",uniform)):
                out.append(dict(model=m,known=h,n=n,k=k,method=name,**score(arr,truth)))
            if (h,n,k)==(64,128,8):
                idx=tensor(read(OUT/"instrument.json")["extension_indices"],torch.long)
                exp=dict(u=u,v=v,un=un[idx-64],vn=vn[idx-64],oo=oo,no=a[idx,:h],on=a[:h,idx],nn=a[idx[:,None],idx[None,:]])
    return out,exp

def fresh(m,ref):
    ids=read(OUT/"design.json")["extension"]
    p,ok=cohort(m,"core",ids);a,other=cohort(m,"extension",ids)
    d=contrast(p);z=a.sqrt().unflatten(1,(2,2));y=(z[:,:,0]-z[:,:,1]).flip(1)
    mask=ok&other
    u,v=ref["u"],ref["v"];un,vn=ref["un"],ref["vn"]
    l=un@(u/u.sum(0).clamp_min(1)).T;r=vn@(v/v.sum(0).clamp_min(1)).T
    pl=interpolation(ref["no"],ref["oo"],8,"source");pr=interpolation(ref["on"],ref["oo"],8,"destination")
    results=[]
    for mode in ("raw","neutral_scaled"):
        x=d/(ref["oo"]+1e-4).pow(.25) if mode=="neutral_scaled" else d
        gain=(ref["nn"]+1e-4).pow(.25) if mode=="neutral_scaled" else torch.ones_like(ref["nn"])
        for key,pred in (("block",l@x@r.T),("lowrank",pl@x@pr),("global",x.mean((-1,-2),keepdim=True).expand_as(y)),("zero",torch.zeros_like(y))):
            pred=pred*gain
            c=cos(pred.flatten(2),y.flatten(2)).mean(1)[mask];ac=direction(c,1e-9);active=ac!=.5
            results.append(dict(model=m,method=key,mode=mode,scale=1.,tolerance=1e-9,n=len(ac),ties=int((~active).sum()),
                accuracy=summary(ac,679),conditional=float(ac[active].mean()) if active.any() else None,cosine=summary(c,680),
                mse=float((pred-y)[mask].square().mean()),energy=float(pred[mask].square().mean())))
    return results

def run(args,device):
    stage=args[0] if args else "archive"
    rows=[]
    for m in MODELS:
        table,ref=archive(m)
        rows+=fresh(m,ref) if stage=="fresh" else table
    rows_csv("vocabulary_"+stage+".csv",rows)
    put(OUT/("vocabulary_"+stage+".json"),dict(device=device,rows=rows,interpretation="Selected nested vocabularies, one shared neutral history per architecture. Only edges incident to established nodes are supplied for assigning new roles. The withheld new-to-new square supplies scores alone."))
