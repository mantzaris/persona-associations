"""Independent masked matrix contraction, binomial tails, null signs and Holm replay."""
from .common import *
from .statistics import CONFIG
from persona_associations.io import read_rows


def tail(n,k):
    if n==0:return 1.
    v=torch.arange(k,n+1,device=GPU,dtype=torch.double)
    logs=torch.lgamma(tensor(n+1))-torch.lgamma(v+1)-torch.lgamma(n-v+1)-n*tensor(2.).log()
    return float(logs.exp().sum().clamp_max(1))


def randomization(d,seed):
    gen=rng(seed);count=0;b=CONFIG["mc_draws"]
    threshold=d.sum()-32*torch.finfo(torch.double).eps*d.abs().sum().clamp_min(1e-30)
    for i in range(0,b,2048):
        bits=torch.randint(2,(min(2048,b-i),len(d)),generator=gen,device=GPU).bool()
        sums=torch.where(bits,d[None,:],-d[None,:]).sum(1)
        count+=int((sums>=threshold).sum())
    return (1+count)/(1+b)


def direct(m):
    roster=read(OUT/"design.json")["assigned"]
    design=read(OUT/"observers.json")["models"][m]
    ref=load_arrays(OUT/"observers"/(m+".npz"))
    maps={f["family"]+"_"+f["method"]:f for f in read_rows(OUT/"tables/confirmatory_families.csv") if f["model"]==m}
    mats=[];ok=[]
    for f in roster:
        loc=OUT/"core"/m/f
        p=load_arrays(loc.with_suffix(".npz"))["p"]
        flat=p.clamp_min(0).sqrt()
        mats.append(torch.stack((flat[0]-flat[1],flat[2]-flat[3]),1))
        ok.append(all(x["natural"]["exact"] for x in read(loc.with_suffix(".json"))["rows"]))
    d=torch.stack(mats).transpose(1,2)
    mask=tensor(ok,torch.bool)
    outcomes={};err=0.;allorient=True
    for label,key in design["choices"].items():
        method,mode=key.split(".")
        l,r=ref[method+"_l"],ref[method+"_r"]
        scale=design["fits"][key]["scale"];eps=read(OUT/"pilot_checks.json")["models"][m]["scores"][label]["tolerance"]
        views=[]
        for h,(s,t) in enumerate(ref["parts"][:8]):
            assert not torch.isin(s,t).any()
            for w in (0,1):
                obs=d[:,w][:,s][:,:,s]/ref["source_gain_"+mode][h]
                target=d[:,1-w][:,t][:,:,t]
                kind=design["methods"][method]["kind"]
                if kind=="ridge":
                    pred=(obs.flatten(1)@l[h]@r[h]).reshape_as(obs)
                elif kind=="ensemble_ridge":
                    pred=sum((obs.flatten(1)@ll[h]@rr[h]).reshape_as(obs) for ll,rr in zip(l,r))/len(l)
                elif kind=="ensemble":
                    pred=sum(torch.einsum("is,fsj,tj->fit",ll[h],obs,rr[h]) for ll,rr in zip(l,r))/len(l)
                else:
                    pred=torch.einsum("is,fsj,tj->fit",l[h],obs,r[h])
                pred=pred*ref["target_gain_"+mode][h]*scale
                a,b=pred.flatten(1),target.flatten(1)
                views.append((a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-90))
        cos=torch.stack(views).mean(0)
        ac=torch.where(cos>eps,1.,torch.where(cos< -eps,0.,.5)).double()
        y=tensor([float(maps[f+"_"+label]["angle"]) for f in roster])
        truth=tensor([float(maps[f+"_"+label]["accuracy"]) for f in roster])
        err=max(err,float((y-cos).abs().max()))
        allorient=allorient and torch.equal(ac,truth)
        outcomes[label]=(y[mask],ac[mask])
    assert err<2e-11 and allorient
    # Use separately reconstructed directions for H1 and archived machine-precision paired
    # endpoints for exact reproducibility of the randomized-tail comparison.
    y,a=outcomes["population"]
    ps={"h1":tail(int((a!=.5).sum()),int((a==1).sum()))}
    tails=[randomization(y-outcomes[k][0],721+7*MODELS.index(m)+j) for j,k in enumerate(("conventional","matched"))]
    ps["h2"]=max(tails)
    return dict(max_angle_error=err,all_directions=allorient,eligible=int(mask.sum()),p=ps,components=tails)


def run(args,device):
    primary=read(OUT/"primary.json")
    data={m:direct(m) for m in MODELS}
    raw=tensor([data[m]["p"][h] for m in MODELS for h in ("h1","h2")])
    order=raw.argsort(stable=True)
    adjusted=torch.zeros_like(raw)
    for j in range(len(raw)):
        v=raw[order[:j+1]]*torch.arange(4,4-j-1,-1,device=GPU)
        adjusted[order[j]]=v.max().clamp_max(1)
    decisions=[]
    for i,row in enumerate(primary["decisions"]):
        assert abs(row["p"]-float(raw[i]))<1e-12 and abs(row["holm"]-float(adjusted[i]))<1e-12
        outcome=(float(adjusted[i])<=.05 and row["practical"] and row["n"]>=CONFIG["minimum_eligible"])
        assert outcome==row["supported"]
        decisions.append(outcome)
    put(OUT/"independent.json",dict(device=device,models=data,holm=adjusted.tolist(),decisions=decisions))
