import time
import torch
from .common import *
from .reader import Model
from .materials import ANCHORS,BEHAVIOR
def complete(h,q,a):
    return h+[dict(role="user",content=q),dict(role="assistant",content=a)]
def pilot(model):
    families=json_at(OUT/"materials.json")[:8];words=json_at(OUT/"panel.json")
    reader=Model(model);samples=[];cal=[]
    for f in families:
        histories=list(f["versions"].values())
        for i,(q,a) in enumerate(ANCHORS[:3]):
            for key,record in zip(f["versions"],reader.anchors(histories,q,a)):
                cal.append(dict(family=f["id"],variant=key,anchor=i,**record))
    h=complete(families[0]["versions"]["base1"],*ANCHORS[0])
    replay=reader.replay(h,["chef","hospital","fairness","puddle"])
    for n in ([32,64,128] if model=="qwen" else [32]):
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.monotonic();initial=reader.forward_tokens
        logs,g,c=reader.network(h,words[:n]);torch.cuda.synchronize()
        samples.append(dict(n=n,seconds=time.monotonic()-t,tokens=reader.forward_tokens-initial,peak_mib=torch.cuda.max_memory_allocated()/2**20,logp_bytes=logs.numel()*4))
        print(model,samples[-1],flush=True)
    atomic_json(OUT/f"pilot_{model}.json",dict(calibration=cal,replay=replay,benchmarks=samples,behavior=reader.behavioral(h)))
def run(stage,opts,device):
    if len(opts)>1 and opts[1]=="analogy":
        from .analogy import run as analogy
        return analogy("develop" if stage=="pilot" else "evaluate",opts[0])
    if stage=="pilot" and len(opts)>1:
        reader=Model(opts[0]);families=json_at(OUT/"materials.json")[:8];records=[]
        for ai,(q,a) in enumerate(ANCHORS):
            if ai<3:continue
            labels=[(f,k,h) for f in families for k,h in f["versions"].items()]
            # Screen on two entire development families, then verify surviving questions on the remainder.
            for start in range(0,len(labels),12):
                batch=labels[start:start+12]
                obs=reader.anchors([h for f,k,h in batch],q,a)
                records.extend(dict(family=f["id"],variant=k,anchor=ai,**r) for (f,k,h),r in zip(batch,obs))
                if start==0 and sum(r["matched"] for r in obs)<9:break
        atomic_json(OUT/("anchor_search_"+opts[0]+".json"),records)
        return
    if stage=="pilot":return pilot(opts[0])
    from .blocks import run as execute
    return execute(stage,opts,device)
