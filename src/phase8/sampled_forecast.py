"""Descriptive same-menu comparison between unrestricted decoded responses and exact laws."""
from .secondary import packed
from .inference import read_measure
from .operators import graph_predict, partitions
from .common import *


def run(args,device):
    design=read(OUT/"design.json");res={};ss,tt=partitions()[0]
    off=~eye(32).bool()
    for m in MODELS:
        pa,g,_,_=packed(m);eps=read(OUT/"precision"/m/"tolerance.json")["tolerance"]
        observations=[]
        for key in design["full"][:4]:
            p,valid,_=read_measure(m,key,"core")
            rows=read(OUT/"generated"/m/(key+".json"))["rows"]
            exact=p.new_zeros(4,32,32)
            idx=[];events=[]
            for w,words in enumerate((ss,tt)):
                exact[2*w:2*w+2,:4]=p[2*w:2*w+2,words[:4]][:,:,words]
                idx.append({WORDS[v]:j for j,v in enumerate(words.tolist())})
            for r in rows:
                cell=r["cell"];w=cell//2
                dst=idx[w].get(r["named"])
                if dst is not None:
                    cue=int(((ss,tt)[w]==r["cue"]).nonzero()[0,0])
                    events.append((r["replicate"],cell,cue,dst))
            def forecast(q):
                d=(q[::2].sqrt()-q[1::2].sqrt())[:,off]
                pred=graph_predict(d[0,None],g,len(pa["t"])).reshape(-1)
                target_mask=torch.zeros(32,32,dtype=torch.bool,device=GPU);target_mask[:4]=True
                keep=target_mask[off]
                return cos(pred[keep],d[1,keep])
            scores=[forecast(exact)]
            for b in (1,4,8):
                counts=torch.zeros_like(exact)
                chosen=[v[1:] for v in events if v[0]<b]
                if chosen:
                    ci,ce,dest=tensor(chosen,torch.long).T
                    counts.index_put_((ci,ce,dest),torch.ones(len(ci),device=GPU,dtype=torch.double),accumulate=True)
                scores.append(forecast(counts/b))
            observations.append(dict(family=key,native_eligible=bool(valid),values=torch.stack(scores)))
        kept=[r["values"] for r in observations if r["native_eligible"]]
        sums=[]
        if kept:
            z=torch.stack(kept)
            for j,name in enumerate(("exact","one_draw","four_draws","eight_draws")):
                sums.append(dict(budget=name,n=len(z),cosine=interval(z[:,j],21711),orientation=interval(orient(z[:,j],eps),21712),
                    ties=int((z[:,j].abs()<=eps).sum())))
        res[m]=dict(assigned=len(observations),eligible=len(kept),summary=sums,families=[{**r,"values":r["values"].tolist()} for r in observations])
    put(OUT/"sampled_forecast.json",dict(device=device,models=res,
        method="The first four registered full families supply eight unrestricted responses at each of four preassigned cues per wording and arm. Exact and empirical contrasts both use zero for unobserved source coordinates. Only measured target cues enter the comparison. The observer is frozen. Repeated draws contribute to one family observation."))
