"""Fresh endpoints, family intervals and frozen decisions. Source and anonymous target handled separately."""
from .common import *
from .observer import split_views,forecast,measures,diagnostics,direction,preprocess,MAIN_PARTS
from .statistics import CONFIG,mean_signflip


def cohort(m,lane,ids):
    arrays=[];elig=[]
    for name in ids:
        base=OUT/lane/m/name
        arrays.append(load_arrays(base.with_suffix(".npz"))["p"])
        meta=read(base.with_suffix(".json"))
        rows=meta["rows"]
        assert len(rows)==4 and all(r["max_conservation_error"]<=2e-12 for r in rows)
        elig.append(all(r["natural"]["exact"] for r in rows))
    return torch.stack(arrays),tensor(elig,torch.bool)


def calculate(m,ids,lane="core",parts_override=None):
    spec=read(OUT/"observers.json")["models"][m]
    book=load_arrays(OUT/"observers"/(m+".npz"))
    laws,ok=cohort(m,lane,ids)
    x,y=split_views(contrast(laws),book["parts"])
    # A single anonymous presentation bit applies to every dependent view of a family.
    position=tensor([int(i[1:]) for i in ids],torch.long)
    flips=(2*torch.randint(2,(264,),device=GPU,generator=rng(18701+MODELS.index(m)))-1)[position]
    anonymous=y*flips[:,None,None,None,None]
    per={};diagnosis=[];raw=[]
    for label,key in spec["choices"].items():
        fit=spec["fits"][key]
        scale=fit["scale"];eps=read(OUT/"pilot_checks.json")["models"][m]["scores"][label]["tolerance"]
        pred=forecast(x,book,spec["methods"],key)
        # The observer makes a choice on anonymously oriented networks before decoding the held sign.
        scored=measures(pred*scale,anonymous,parts_override or slice(0,MAIN_PARTS))
        ac=direction(scored["cos"],eps)
        signed=scored["cos"]*flips
        correct=torch.where(flips>0,ac,1-ac)
        unscaled=measures(pred,y,parts_override or slice(0,MAIN_PARTS))
        assert torch.equal(correct,direction(signed,eps))
        assert torch.allclose(signed,unscaled["cos"] if scale>0 else torch.zeros_like(signed),atol=1e-12)
        per[label]=dict(accuracy=correct,cos=signed,energy=scored["energy"],
                        mse=scored["target"]+scored["energy"]-2*scored["dot"]*flips)
        for name,mask in (("natural",ok),("supplied",torch.ones_like(ok))):
            diagnosis.append(dict(model=m,population=name,label=label,method=key,
                **diagnostics(unscaled,scale,eps,mask)))
        for j,f in enumerate(ids):
            raw.append(dict(model=m,lane=lane,family=f,eligible=bool(ok[j]),method=label,
                key=key,anonymous_sign=int(flips[j]),scale=scale,tolerance=eps,
                accuracy=float(correct[j]),angle=float(signed[j]),energy=float(per[label]["energy"][j]),mse=float(per[label]["mse"][j])))
    return per,ok,diagnosis,raw


def decisions(m,per,mask):
    p=per["population"]
    a=p["accuracy"][mask];n=len(a)
    h1=sign_tail(a-.5)
    components={}
    for j,k in enumerate(("conventional","matched")):
        diff=(p["cos"]-per[k]["cos"])[mask]
        t=mean_signflip(diff,721+7*MODELS.index(m)+j)
        components[k]=dict(test=t,angular_gain=summary(diff,100+j),accuracy_gain=summary((p["accuracy"]-per[k]["accuracy"])[mask],251+j))
    return dict(n=n,h1=dict(p=h1["p"],test=h1,practical=float(a.mean())>=CONFIG["h1_practical"]),
        h2=dict(p=max(v["test"]["p"] for v in components.values()),components=components,
                practical=min(v["angular_gain"]["mean"] for v in components.values())>=CONFIG["h2_practical"]),
        methods={k:{z:summary(v[mask],377) for z,v in val.items()} for k,val in per.items()})


def run(args,device):
    ids=read(OUT/"design.json")["assigned"]
    models={};allrows=[];methods=[]
    for m in MODELS:
        per,ok,diag,raw=calculate(m,ids)
        models[m]={name:decisions(m,per,mask) for name,mask in (("natural",ok),("supplied",torch.ones_like(ok)))}
        allrows+=raw;methods+=diag
    pairs=[(m,h) for m in MODELS for h in ("h1","h2")]
    adjusted=holm([models[m]["natural"][h]["p"] for m,h in pairs])
    table=[]
    for (m,h),adj in zip(pairs,adjusted):
        pop=models[m]["natural"];v=pop[h]
        v.update(holm=adj,supported=adj<=.05 and v["practical"] and pop["n"]>=CONFIG["minimum_eligible"])
        table.append(dict(model=m,hypothesis=h,n=pop["n"],p=v["p"],holm=adj,practical=v["practical"],supported=v["supported"]))
    rows_csv("confirmatory_decisions.csv",table);rows_csv("confirmatory_methods.csv",methods);rows_csv("confirmatory_families.csv",allrows)
    put(OUT/"primary.json",dict(device=device,models=models,decisions=table,methods=methods))
    print(table,flush=True)
