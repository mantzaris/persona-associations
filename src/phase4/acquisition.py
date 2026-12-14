"""Acquire one model and split at a time, with per-history atomic restart records."""
import time
from .common import *
from .design import schedules, turns, bound_ids, assignment, PRIMARY, chat_prefix
from phase3.material import messages
from .engine import Reader

def signature():
    paths=[Path(__file__),Path(__file__).with_name("engine.py"),Path(__file__).with_name("design.py"),DATA/"families.json",ROOT/"configs/phase4.json",OUT/"panel.json"]
    return digest([file_hash(p) for p in paths])
def gate(split):
    if split=="evaluation":
        from .registration import check_open
        check_open()
def read_cell(subject,f,call,panel,words=None,cues=None,do_anchor=True,policy=None):
    arm,r,lag,ai,pr,suffix=call
    h,prompt,complete,canon,qoff=bound_ids(subject,f,r,arm,lag,ai,pr,suffix)
    exact=subject.natural(prompt,canon) if do_anchor else None
    apos=len(prompt)+len(canon)-2
    hist=h+messages([CFG["anchors"][ai]])
    cues=cues or CFG["core"];menus=words or [panel["words"][c] for c in cues]
    questions=[CFG["prompts"][pr].format(c) for c in cues]
    t0=time.monotonic()
    view=subject.measure(hist,complete,apos,questions,menus,policy=policy)
    tr=turns(f,r,arm,lag,suffix)
    # Hash the native input multiset including every role boundary, and the shared final turns.
    seq,_,_,_,_=bound_ids(subject,f,r,arm,0,ai,pr,suffix)
    after=len(chat_prefix(subject,seq))
    meta=dict(arm=arm,r=r,lag=lag,anchor=ai,prompt=pr,suffix=suffix,history_hash=digest(tr),
              native_prompt_hash=digest(prompt),native_multiset=digest(sorted(prompt)),turn_multiset=digest(sorted(tr)),
              neutral_hash=digest(tr[-lag:] if lag else []),question_offset=qoff,answer_offset=len(prompt),
              native_length=len(complete),neutral_tokens=qoff-after,probe_offsets=[len(subject.prompt(hist,q)) for q in questions],
              factual=exact,roundoff_min=view.pop("roundoff_min"),scoring_seconds=time.monotonic()-t0)
    return meta,view

def match_checks(rows):
    group={}
    for x in rows:
        key=(x["r"],x["lag"],x["anchor"],x["prompt"],x["suffix"])
        group.setdefault(key,{})[x["arm"]]=x
    results=[]
    for key,arms in group.items():
        for a,b in (("AB","BA"),("within0","within1"),("aloneA","sameA"),("repeatAB","repeatBA"),("cycleAB","cycleBA"),("shortAB","shortBA"),("pureAB","pureBA")):
            if a not in arms or b not in arms:continue
            x,y=arms[a],arms[b]
            fields={k:x[k]==y[k] for k in ("native_multiset","turn_multiset","neutral_hash","question_offset","answer_offset","native_length","probe_offsets")}
            results.append(dict(key=key,pair=[a,b],checks=fields,eligible=all(fields.values()) and x["factual"]["exact"] and y["factual"]["exact"]))
    return results

def acquire(args,device):
    model,split=args[:2];gate(split)
    selected=families(split,model)
    if len(args)>2:selected=[f for f in selected if f["id"] in args[2:]]
    assert selected
    panel=read(OUT/"panel.json");dtype="bf16" if model=="nemo" else "fp32"
    sig=signature();sub=None
    for f in selected:
        dest=OUT/"cohorts"/model/f["id"]
        if dest.with_suffix(".json").exists() and dest.with_suffix(".npz").exists():
            assert read(dest.with_suffix(".json"))["signature"]==sig;continue
        if sub is None:sub=Reader(model,dtype)
        start=time.monotonic();torch.cuda.reset_peak_memory_stats();forward=sub.forward_tokens
        rows=[];arrays={};calls=schedules(f,model)
        local=CACHE/"restart"/sig[:14]/model/f["id"]
        for j,call in enumerate(calls):
            store=local/f"r{j:03}"
            if store.with_suffix(".json").exists() and store.with_suffix(".npz").exists():
                meta=read(store.with_suffix(".json"));view=load_arrays(store.with_suffix(".npz"))
            else:
                meta,view=read_cell(sub,f,call,panel)
                checkpoint(store.with_suffix(".npz"),**view);put(store.with_suffix(".json"),meta)
            rows.append(meta)
            for k,t in view.items():arrays.setdefault(k,[]).append(t)
            if j==0 or (j+1)%16==0:print(model,split,f["id"],j+1,"/",len(calls),flush=True)
        checks=match_checks(rows)
        checkpoint(dest.with_suffix(".npz"),**{k:torch.stack(v) for k,v in arrays.items()})
        put(dest.with_suffix(".json"),dict(family=f["id"],split=split,model=model,precision=dtype,tf32=False,signature=sig,
            rows=rows,comparisons=checks,device=device,seconds=time.monotonic()-start,forward_tokens=sub.forward_tokens-forward,
            peak_mib=torch.cuda.max_memory_allocated()/2**20))
        print("completed",model,split,f["id"],len(calls),round(time.monotonic()-start,1),flush=True)
