"""Recompute the Phase 7 counterintuitive comparisons from measured probabilities."""
from .common import *
from phase7 import compression, independent, transfer
from phase7.common import rng as prior_rng
from phase7.observer import split_views, forecast, measures, preprocess
from phase7.structure import thresholds

def run(args, device):
    results={}
    old_data={}
    transfer_reference=read(V7/"transfer_fresh.json")["rows"]
    for model in MODELS:
        fs,p,ok=archive(model,7)
        history,pa,eligible,panels=old(model)
        raw=contrast(p)
        book=load_arrays(V7/"observers"/(model+".npz"))
        pmodel=read(V7/"observers.json")["models"][model]
        x,y=split_views(raw,book["parts"])
        metrics={}
        def save(label,score,sel,expected=None):
            s=orient(score[sel])
            record=interval(s,211)
            record["cosine"]=float(score[sel].mean())
            if expected is not None:
                assert abs(record["mean"]-expected)<1e-12,(model,label,record,expected)
            metrics[label]=record
        primary=read(V7/"primary.json")["models"][model]["natural"]["methods"]
        for method,key in pmodel["choices"].items():
            for view in ("all","nonself"):
                z=forecast(x,book,pmodel["methods"],key,view)
                score=measures(z,preprocess(y,view))["cos"]
                save(method+"_"+view,score,ok,primary[method]["accuracy"]["mean"] if view=="all" else None)
        sy=raw.flatten(2)
        bases=load_arrays(V7/"population"/(model+".npz"))
        u,v=[bases["co_dc_8_"+k] for k in ("u","v")]
        z=pa[panels["train"]&eligible,...,:64].sqrt().flatten(0,1).flatten(1)
        _,_,pca=torch.linalg.svd(z-z.mean(0),full_matrices=False)
        proj=torch.linalg.qr(torch.randn(4096,256,device=GPU,dtype=z.dtype,generator=prior_rng(711)),mode="reduced")[0][:,:64]
        expected={r["method"]:r["accuracy"] for r in read(V7/"compression_fresh.json")["rows"]
                  if r["model"]==model and r["lane"]=="same_cues" and (r["k"]==8 or r["method"]=="full_sqrt")}
        for name,b in (("full_sqrt",None),("pca",pca[:64].T),("random_projection",proj),
                       ("co_dc",compression.orth(compression.kron(u,v)))):
            pred=sy if b is None else (sy@b)@b.T
            save(name,margin(pred,sy.flip(1)),ok,expected[name])
        # The reported concentration describes the historical Phase 6 evaluation, not the new U families.
        mask=tensor([f["split"]=="evaluation" for f in history],torch.bool)&eligible
        dc=contrast(pa[mask])
        energy=thresholds(dc.square().flatten(-2))[...,2].double().mean()
        old_data[model]=(contrast(pa).flatten(2),sy,panels["train"]&eligible,ok)
        results[model]=dict(metrics=metrics,independent=independent.direct(model),ninety_percent_edges=float(energy),
            phase6_families=len(history),phase6_eligible=int(eligible.sum()),phase7_families=len(fs),phase7_eligible=int(ok.sum()))
    for m,t in (("qwen","phi"),("phi","qwen")):
        dx,x,ct,ok=old_data[m]; dy,y,dt,ot=old_data[t]; both=ct&dt
        l,r=transfer.learned(dx,dy.flip(1),both)
        rows={}
        for name,z in (("raw_sqrt",x),("word_ridge_rank8",x@l@r)):
            record=interval(orient(margin(z,y.flip(1)))[ok&ot],258)
            ref=next(v for v in transfer_reference if v["source"]==m and v["method"]==name and v["regime"] in ("zero_shot","paired_development"))
            assert abs(record["mean"]-ref["accuracy"]["mean"])<1e-12
            rows[name]=record
        results[m]["transfer"]=rows
    put(OUT/"historical_replay.json",dict(device=device,base=BASE,models=results,
        scope="Replays the published phase-specific panels, trained maps, method budgets and independent family scoring from compact probabilities."))
    print({m:{k:round(v["mean"],4) for k,v in results[m]["metrics"].items()} for m in MODELS},flush=True)
