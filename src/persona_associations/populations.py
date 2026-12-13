"""Secondary natural-answer suffixes registered from development, with independent replay."""
import json
import time
from pathlib import Path
import torch
from .experiment import load_unit,save_unit
from .io import ROOT,digest,file_hash,atomic_json
from .model import Reader
from .stimuli import BANK,panel

LABELS=("A1","A2","B1","B2")
# An optional final period is allowed on these verbal answers. Numeric-only instructions
# require a literal digit. Every token including the period and stop must agree across runs.
PERIOD_ALTERNATES={"Yes","No","North"}


def alternate(d):
    a=d["anchor"]
    if a["reason"]!="same_noncanonical" or d["unit"]["answer"] not in PERIOD_ALTERNATES:
        return None
    outputs=a["outputs"]
    answer=outputs[0]["text"]
    if answer!=d["unit"]["answer"]+"." or not all(o["terminated"] and o["ids"]==outputs[0]["ids"] for o in outputs):
        return None
    return answer


def ensure_alternates(out,size,training=False):
    then=time.perf_counter()
    reader=None
    completed=0
    indices=sorted(out.glob(f"index_*_{size}.json"))
    for f in indices:
        idx=json.loads(f.read_text())
        if training and idx["stage"] not in ("pilot","develop"):continue
        folder=ROOT/idx["folder"]
        for uid in idx["units"]:
            path=folder/(uid+".pt")
            data=load_unit(path)
            if data is None:
                raise RuntimeError(f"Incomplete indexed stage at {path}")
            ans=alternate(data)
            if ans is None:
                continue
            key=digest([data["key"],ans,"literal-period-v1"])
            dest=folder/(uid+".natural.pt")
            if load_unit(dest,key,device="cpu") is not None:
                continue
            if reader is None:
                reader=Reader(size)
            u=data["unit"]; a=data["anchor"]
            msgs=[]
            prompts=[]
            for k,o in zip(LABELS,a["outputs"]):
                before=u["versions"][k]+[dict(role="user",content=u["question"])]
                prefix=reader.format(before,True)
                m=before+[dict(role="assistant",content=ans)]
                actual=reader.format(m)
                assert actual[:len(prefix)+len(o["ids"])]==prefix+o["ids"] and o["ids"][-1]==reader.end
                msgs.append(m); prompts.append(prefix+o["ids"][:-1])
            _,post,_,_=reader.forward(prompts,(21,),logits=False)
            t=time.perf_counter(); tokens=reader.forward_tokens; torch.cuda.reset_peak_memory_stats()
            profiles=[reader.measure(m,panel(u["panel"]),BANK["choices"][u["split"]],u["split"]) for m in msgs]
            torch.cuda.synchronize()
            save_unit(dest,dict(profiles=profiles,post=post[21],answer=ans,key=key,
                resources=dict(seconds=time.perf_counter()-t,forward_tokens=reader.forward_tokens-tokens,
                               allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20)),key)
            completed+=1
    receipt=out/f"alternates_{size}.json"
    previous=json.loads(receipt.read_text()) if receipt.exists() else {"seconds":0,"computed":0}
    atomic_json(receipt,dict(size=size,computed=previous["computed"]+completed,seconds=previous["seconds"]+time.perf_counter()-then,
                rule="Optional literal final period on Yes, No, North; exact four-way token and stop match. Alternate prefixes replayed in full."))


def natural_view(d,path):
    if d["anchor"]["reason"]=="matched":
        return d["profiles"],d["anchor"]["post"],d["unit"]["answer"]
    if ans:=alternate(d):
        key=digest([d["key"],ans,"literal-period-v1"])
        other=load_unit(path.with_name(path.stem+".natural.pt"),key)
        if other is None:
            raise RuntimeError(f"Missing registered alternate suffix for {path.name}; run alternates")
        return other["profiles"],other["post"],ans
    return None
