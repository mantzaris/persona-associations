"""Model acquisition with shared-prefix laws, natural answers and per-cell restart files."""
import re
import time
import subprocess
from phase3.material import messages
from phase4.design import chat_prefix
from phase4.mechanism import AccessReader
from .design import CFG,context,calls,ORIGINAL
from .common import *

def temperature():
    # Physical board identity is independently established at process start.
    return int(subprocess.check_output(["nvidia-smi","-i","00000000:2F:00.0","--query-gpu=temperature.gpu","--format=csv,noheader,nounits"],text=True).strip())
def instruments(lane,split):
    if lane=="core":return CORE,[read(PREV/"panel.json")["words"][c] for c in CORE]
    if lane=="pool":
        names=CFG["pool"] if split=="development" else read(OUT/"battery/selection.json")["cues"]
        menu=read(OUT/"battery/menus.json")
        return names,[menu[c] for c in names]
    words=list(dict.fromkeys(CORE+["fruit","lock","kitchen","music","flow","recall","trust"]+read(OUT/"battery/selection.json")["cues"]))[:64]
    return words,[words]*len(words)

def measure(sub,f,call,cs,menus):
    r,arm,lag,ai,pr,suffix=call
    tr,hist,prompt,complete,canon,apos=context(sub,f,r,arm,lag,ai,suffix)
    # One matched native law at the original prefix for greedy validation and confidence.
    generated,prob,_=sub.decode([prompt],max(7,len(canon)+3),track_dist=True)
    natural=generated[0]
    questions=[ORIGINAL["prompts"][pr].format(c) for c in cs]
    # Keep tree group lengths bounded on the dense square.
    group=1 if max(map(len,menus))>24 else 2
    try:view=sub.measure(hist,complete,apos,questions,menus,group=group)
    except torch.OutOfMemoryError:
        if group==1:raise
        torch.cuda.empty_cache();view=sub.measure(hist,complete,apos,questions,menus,group=1)
    pos=[len(sub.prompt(hist,q)) for q in questions]
    meta=dict(call=list(call),canonical=canon,natural=natural["ids"],text=natural["text"],terminated=natural["terminated"],exact=natural["terminated"] and natural["ids"]==canon,confidence=float(prob[0][0,canon[0]].exp()),native_multiset=digest(sorted(prompt)),turn_multiset=digest(sorted(tr)),suffix=digest(tr[-lag:] if lag else []),prefix_hash=digest(prompt),q_offset=len(chat_prefix(sub,messages(tr))),answer_offset=len(prompt),end_offset=len(complete),probe_offsets=pos,roundoff_min=view["roundoff_min"])
    return meta,dict(p=view["p"],bins=view["bins"])
def run(args,device):
    model,split,lane=args[:3]
    if split=="evaluation":
        from .registration import check
        check()
    cs,menus=instruments(lane,split);fs=[f for f in read(DATA/"families.json") if f["split"]==split]
    if model=="nemo":fs=fs[:CFG["nemo_families"] if split=="evaluation" else 1]
    if lane=="pool" and split!="development":fs=fs[:CFG["expanded_families"] if split=="evaluation" else 2]
    if lane=="dense":fs=fs[:1]
    if len(args)>3:fs=[f for f in fs if f["id"] in args[3:]]
    assert fs
    signature=digest([file_hash(DATA/"families.json"),cs,menus,file_hash(ROOT/"configs/phase5.json"),file_hash(ROOT/"src/phase5/design.py"),file_hash(ROOT/"src/phase5/acquire.py"),model])
    sub=None
    for f in fs:
        dst=OUT/lane/model/f["id"]
        if dst.with_suffix(".json").exists() and dst.with_suffix(".npz").exists():
            assert read(dst.with_suffix(".json"))["signature"]==signature
            continue
        if sub is None:sub=AccessReader(model,"bf16" if model=="nemo" else "fp32")
        start=time.monotonic();torch.cuda.reset_peak_memory_stats();before=sub.forward_tokens;rows=[];ps=[];bs=[]
        for i,call in enumerate(calls(f,model,lane)):
            here=CACHE/"cells"/signature[:15]/f["id"]/str(i)
            record=here.with_suffix(".json");arrays=here.with_suffix(".npz")
            if record.is_file() and arrays.is_file():meta=read(record);v=load_arrays(arrays)
            else:
                meta,v=measure(sub,f,call,cs,menus);checkpoint(arrays,**v);put(record,meta)
            rows.append(meta);ps.append(v["p"]);bs.append(v["bins"])
        # Within each wording all four common conditions use identical multisets and native positions.
        groups={}
        for row in rows:
            r,arm,t,a,q,s=row["call"]
            if arm=="neutral":continue
            key=(r,t,a,q,s)
            invariant=[row[k] for k in ("native_multiset","turn_multiset","suffix","q_offset","answer_offset","end_offset","probe_offsets")]
            assert groups.setdefault(key,invariant)==invariant,(model,f["id"],row["call"])
        checkpoint(dst.with_suffix(".npz"),p=torch.stack(ps),bins=torch.stack(bs))
        put(dst.with_suffix(".json"),dict(model=model,precision="bf16" if model=="nemo" else "fp32",tf32=False,family=f["id"],split=split,lane=lane,cues=cs,menus=menus,signature=signature,rows=rows,device=device,seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,temperature_C=temperature(),forward_tokens=sub.forward_tokens-before))
        print(model,lane,f["id"],len(rows),round(time.monotonic()-start,1),flush=True)
