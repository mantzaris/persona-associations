"""Cross-architecture scores on aligned word identities, using archival training pairs only."""
from .common import *
from .compression import cos,orth,kron
from .observer import direction,split_views,forecast,measures
from .inference import cohort

def code(x,u,v):
    return (u.T@x@v).flatten(-2)

def learned(x,y,mask,rank=8):
    a=x[mask].flatten(0,1);b=y[mask].flatten(0,1)
    u,s,v=torch.linalg.svd(a,full_matrices=False)
    r=min(rank,len(s))
    ridge=.1*s.square().mean().clamp_min(1e-30)
    return v[:r].T,(s[:r]/(s[:r].square()+ridge))[:,None]*(u[:,:r].T@b)

def bases(m):
    pop=load_arrays(OUT/"population"/(m+".npz"))
    ref=load_arrays(V6/"calibration"/(m+".npz"))
    sem=orth(onehot(cluster(unit(ref["emb"]),8,383),8))
    out={"shared_semantic":(sem,sem)}
    for method in ("co_dc","mixed","tied_dc"):
        u=pop[method+"_8_u"];v=pop[method+"_8_v"]
        out[method]=tuple(orth(z) for z in (u,v))
        if method=="co_dc":out["degree_corrected"]=(orth(u),orth(v*pop["co_dc_8_e"].sum(0).sqrt()[:,None]))
    u,_,vt=torch.linalg.svd(ref["a"].sqrt())
    out["spectral"]=(u[:,:8],vt[:8].T)
    return out,pop,ref

def angles(pred,target):
    x=pred.flatten(2);y=target.flatten(2)
    return cos(x,y).mean(1),(x-y).square().mean((1,2)),x.square().mean((1,2))

def run(args,device):
    stage=args[0] if args else "archive"
    ds={};bs={};pops={};refs={};train={};ok={};tests={}
    for m in MODELS:
        _,p,elig,s=old(m);d=contrast(p)
        train[m]=s["train"]&elig;tests[m]=s["test"]&elig;ok[m]=elig
        if stage=="fresh":
            f,e=cohort(m,"core",read(OUT/"design.json")["assigned"])
            d=torch.cat((d,contrast(f)))
            tests[m]=torch.cat((torch.zeros_like(elig),e));train[m]=torch.cat((train[m],torch.zeros_like(e)))
        ds[m]=d;bs[m],pops[m],refs[m]=bases(m)
    both=train["qwen"]&train["phi"];test=tests["qwen"]&tests["phi"]
    rows=[];alignments={}
    for source,target in (("qwen","phi"),("phi","qwen")):
        x=ds[source];y=ds[target].flip(1);direction_name=source+"_to_"+target
        basesc,_,_=angles(x,y);ba=direction(basesc[test],1e-9)
        def record(op,name,sc,loss,en):
            a=direction(sc[test],1e-9);k=a!=.5
            rows.append(dict(source=source,target=target,cohort=stage,regime=op,method=name,
                n=int(test.sum()),train_paired=int(both.sum()) if "development" in op else 0,
                accuracy=summary(a,710),cosine=summary(sc[test],711),mse=float(loss[test].mean()),
                energy=float(en[test].mean()),scale=1.,tolerance=1e-9,ties=int((~k).sum()),
                conditional=float(a[k].mean()) if k.any() else None,difference_vs_raw=summary(a-ba,713)))
        record("zero_shot","raw_sqrt",*angles(x,y))
        record("target_model","raw_sqrt",*angles(ds[target],y))
        # Treat source-dictionary decoding and neutral subspace alignment as different protocols.
        for name,(u,v) in bs[source].items():
            t,w=bs[target][name]
            xx=code(x,u,v)
            yy=code(y,t,w)
            reconstructed=u@xx.unflatten(-1,(u.shape[1],v.shape[1]))@v.T
            record("zero_shot",name,*angles(reconstructed,y))
            mapped=(t@t.T)@reconstructed@(w@w.T)
            record("neutral_alignment",name,*angles(mapped,y))
            l,r=learned(xx,yy,both)
            forecasted=t@((xx@l@r).unflatten(-1,(t.shape[1],w.shape[1])))@w.T
            record("paired_development",name,*angles(forecasted,y))
            target_x=code(ds[target],t,w)
            l,r=learned(target_x,yy,train[target])
            fitted=t@((target_x@l@r).unflatten(-1,(t.shape[1],w.shape[1])))@w.T
            record("target_model_fit",name,*angles(fitted,y))
        l,r=learned(x.flatten(2),y.flatten(2),both)
        fitted=(x.flatten(2)@l@r).reshape_as(x)
        record("paired_development","word_ridge_rank8",*angles(fitted,y))
        book=load_arrays(OUT/"observers"/(target+".npz"))
        spec=read(OUT/"observers.json")["models"][target]
        obs,_=split_views(x,book["parts"]);_,tar=split_views(ds[target],book["parts"])
        own,_=split_views(ds[target],book["parts"])
        for group,key in spec["choices"].items():
            for regime,inp in (("target_trained_cross_model",obs),("target_trained_within_model",own)):
                pred=forecast(inp,book,spec["methods"],key)*spec["fits"][key]["scale"]
                z=measures(pred,tar)
                record(regime,group+"_endpoint_disjoint",z["cos"],z["energy"]+z["target"]-2*z["dot"],z["energy"])
        ua,va=[pops[source]["co_dc_8_"+q] for q in ("u","v")]
        ub,vb=[pops[target]["co_dc_8_"+q] for q in ("u","v")]
        alignments[direction_name]={"out_overlap":(ua.T@ub).tolist(),"in_overlap":(va.T@vb).tolist(),
            "out_ari":float(adjusted_rand(ua.argmax(1),ub.argmax(1))),"in_ari":float(adjusted_rand(va.argmax(1),vb.argmax(1)))}
    rows_csv("transfer_"+stage+".csv",rows)
    put(OUT/("transfer_"+stage+".json"),dict(device=device,rows=rows,alignments=alignments,
        training="The shared concept dictionary is fixed. Paired supervised rank eight maps use only jointly eligible historical training families. Test masks are joint across architectures."))
