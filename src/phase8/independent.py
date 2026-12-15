"""Independent index-level confirmation from raw native probabilities and frozen coefficient tables."""
from .common import *
from phase7.independent import tail


def run(args,device):
    result=read(OUT/"primary.json");design=read(OUT/"design.json");rows=[]
    for m in MODELS:
        eps=read(OUT/"precision"/m/"tolerance.json")["tolerance"]
        spec=load_arrays(OUT/"operators"/(m+".npz"));allrows=[]
        off=~eye(32).bool()
        import itertools
        mat=spec["graph_sx"].new_zeros(len(spec["s"]),len(spec["t"]))
        def matrix(ix):
            h=mat.clone()
            for k,w in enumerate(spec["graph_weights"]):
                ii=ix[k]
                h[spec["graph_i"][ii],spec["graph_j"]]+=w*spec["graph_sy"]/spec["graph_sx"][ii]
            return h
        mat0=matrix(spec["graph_indices"])
        from .operators import partitions
        for key in design["assigned"]:
            loc=OUT/"core"/m/key
            meta=read(loc.with_suffix(".json"));p=load_arrays(loc.with_suffix(".npz"))["p"];z=[]
            for w,ids in enumerate(partitions()[0]):
                u=p[2*w:2*w+2]
                if meta["full"]:u=u[:,ids][:,:,ids]
                z.append((u[0].sqrt()-u[1].sqrt())[off])
            allrows.append((key,z,all(r["natural"]["exact"] for r in meta["rows"])))
        x,y=[torch.stack([r[1][w] for r in allrows]) for w in (0,1)]
        good=tensor([v for _,_,v in allrows],torch.bool).reshape(-1,4).all(1)
        idx=arange(len(x)).reshape(-1,4)[good]
        gscore=cos(x@mat0,y)
        glob=x@spec["global_basis"].T@spec["global_coef"]
        expected=result["models"][m]["natural"];differences=[]
        # Independently regenerate the within-stratum derangements from the documented seeds.
        null=[]
        for j in range(24):
            strata=spec["graph_groups"]
            key=torch.rand(strata.shape,device=GPU,generator=rng(7000+j)).argsort(1)
            seq=strata.gather(1,key)
            shift=torch.randint(1,4,(len(strata),1),device=GPU,generator=rng(8200+j))
            perm=arange(len(spec["graph_i"]));perm[seq]=seq.gather(1,(arange(4)+shift)%4)
            null.append(cos(x@matrix(perm[spec["graph_indices"]]),y))
        for z in (torch.stack(null).mean(0),cos(glob,y)):
            quarters=arange(len(x)).reshape(-1,4);elig=tensor([v for _,_,v in allrows],torch.bool)
            vals=[]
            for quartet in quarters:
                use=quartet[elig[quartet]]
                if len(use)>=2:vals.append((gscore[use]-z[use]).mean())
            v=torch.stack(vals)
            pos=int((v>eps).sum());neg=int((v< -eps).sum());differences.append(tail(pos+neg,pos))
        x=x-(x@spec["graph_mean_x"].T)@spec["graph_mean_x"]
        pred=x@mat0;uy=spec["graph_mean_y"]
        pred=unit(pred-(pred@uy.T)@uy);target=unit(y-(y@uy.T)@uy)
        matrices=torch.bmm(pred[idx],target[idx].transpose(1,2)).abs()
        law=tensor([1.]);observed=0;maxerr=0
        saved=load_arrays(OUT/"primary"/(m+".npz"))
        for j,sub in enumerate(matrices):
            mx=sub.amax(1,keepdim=True);win=(mx-sub<=eps).double()
            units=(12*win/win.sum(1,keepdim=True)).round().long()
            sims=torch.stack([units[arange(4),list(p)].sum() for p in itertools.permutations(range(4))])
            nextlaw=law.new_zeros(len(law)+48)
            for value in sims.unique().tolist():
                nextlaw[value:value+len(law)]+=law*(sims==value).double().mean()
            law=nextlaw;observed+=int(units.diagonal().sum())
            maxerr=max(maxerr,float((saved["similarities"][j]-sub).abs().max()))
        h1=float(law[observed:].sum().clamp_max(1));h2=max(differences)
        assert maxerr<1e-9 and abs(h1-expected["h1_p"])<1e-10 and abs(h2-expected["h2_p"])<1e-10
        rows.append(dict(model=m,h1=h1,h2=h2,complete_quartets=len(idx),max_similarity_error=maxerr))
    p=[v[k] for v in rows for k in ("h1","h2")]
    assert all(abs(a-d["holm"])<1e-10 for a,d in zip(holm(p),result["decisions"]))
    put(OUT/"independent.json",dict(device=device,models=rows,holm=holm(p),source="Raw arrays, explicit dense coefficients derived from frozen sparse links, enumerated target permutations and independent dynamic programming."))
