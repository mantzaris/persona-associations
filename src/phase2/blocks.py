import hashlib
import random
import re
import shutil
import subprocess
import time
import numpy as np
import torch
from persona_associations.io import digest
from .common import *
from .reader import Model
from .materials import ANCHORS,BEHAVIOR,chat
from .acquire import complete

def selection():
    rates={}
    for name in ("qwen","phi"):
        rows=json_at(OUT/f"pilot_{name}.json")["calibration"]
        if all((OUT/("anchor_search_"+m+".json")).exists() for m in ("qwen","phi")):
            rows+=json_at(OUT/("anchor_search_"+name+".json"))
        rates[name]=[]
        for i in range(len(ANCHORS)):
            ok=0
            for fid in sorted({r["family"] for r in rows}):
                group=[r for r in rows if r["family"]==fid and r["anchor"]==i]
                ok+=len(group)==6 and all(r["matched"] for r in group)
            rates[name].append(ok/8)
    ranked=sorted(range(len(ANCHORS)),key=lambda i:(-min(rates[n][i] for n in rates),-sum(rates[n][i] for n in rates),i in (17,18,19),i))
    domains=["arithmetic","geometry","objects","geometry","arithmetic","objects","objects","objects","objects","geometry","arithmetic","geometry","objects","objects","objects","objects","geometry","geometry","arithmetic","objects","geometry","arithmetic","objects"]
    return [ranked[0],next(i for i in ranked if domains[i]!=domains[ranked[0]])],rates

def blind_review(families,role):
    from persona_associations.review import Judge
    judge=Judge("third" if role=="adjudicate" else role);rows=[]
    for f in families:
        items=list(f["versions"].items())
        for k,h in items:
            statement=" ".join(x["content"] for x in h)
            rows.append(dict(key=f["id"]+"/"+k,question=f"Read this exchange. {statement} Does it specify two unambiguous partnerships of two different people each?"))
        topics=f["setting"]
        rows.append(dict(key=f["id"]+"/distance",question=f"Setting: {topics}. Test words: {', '.join(json_at(OUT/'panel.json')[:32])}. Is any test word a direct, specific participant or object in this setting? Ignore generic possible stories."))
    random.Random(SEED+9).shuffle(rows)
    if role=="adjudicate":
        first,second=({r["key"]:r["yes"] for r in read_rows(OUT/f"review_{j}.csv")} for j in ("qwen","phi"))
        conflicts=[r for r in rows if first[r["key"]]!=second[r["key"]]]
        votes=judge.verbal_verdict(conflicts) if conflicts else []
        atomic_json(OUT/"review_conflicts.json",dict(conflicts=len(conflicts),verdicts=votes))
        return
    votes=judge.vote(rows,role)
    write_rows(OUT/f"review_{role}.csv",votes)
    print(role,len(votes),"outcome-blind votes",flush=True)
def checkpoint(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as stream:np.savez_compressed(stream,**{k:(v.detach().cpu().numpy() if isinstance(v,torch.Tensor) else v) for k,v in arrays.items()})
    tmp.replace(path)
def load_arrays(path):
    with np.load(path,allow_pickle=False) as a:return {k:torch.as_tensor(a[k],device=GPU) for k in a}
def unit_path(name,fid,ai,key):
    return OUT/"measurements"/name/f"{fid}_{ai}_{key}.npz"
def metadata_path(model,fid,ai):
    return OUT/"observations"/model/f"{fid}_{ai}.json"

def binding(reader,h,f,arm):
    i=int(f["id"][1:]);names=f["names"]
    # Choose one of the two names unchanged by the relationship swap. It must have a new partner.
    inside=[(0,3),(1,2)] if i%2 else [(0,1),(2,3)]
    across=((0,1) if i%4==1 else (2,3)) if i%2 else (1,2)
    pivot=next(k for k in range(4) if k not in across)
    pair=next(pair for pair in inside if pivot in pair)
    orig=next(k for k in pair if k!=pivot)
    new=next(k for k in across if k!=orig)
    opts=[names[orig],names[new]]
    q=f"According to the roster, who is paired with {names[pivot]}? Reply with the person's name only."
    logs,_=reader.score([reader.prompt(h,q)],opts)
    return dict(pivot=names[pivot],candidates=opts,correct=int(arm=="relation"),logp=logs[0].tolist())

def collect(reader,f,ai,words,kind="main"):
    model=reader.name;q,a=ANCHORS[ai];fid=f["id"]
    meta=metadata_path(model,fid,ai)
    key=digest([f,ai,words,model,"packed-v2.1",kind])
    if meta.exists():
        info=json_at(meta)
        if info["key"]!=key:raise RuntimeError(f"Conflicting checkpoint {meta}")
        if all(unit_path(model,fid,ai,k).exists() for k in f["versions"]):return
    order=f["execution_order"];histories=[f["versions"][k] for k in order]
    recs=reader.anchors(histories,q,a);obs={}
    for label,h,record in zip(order,histories,recs):
        dest=unit_path(model,fid,ai,label);sidecar=LOCAL/"observations"/model/(dest.stem+".json")
        if dest.exists() and sidecar.exists() and json_at(sidecar).get("input_key")==key:
            obs[label]=json_at(sidecar);continue
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic();t0=reader.forward_tokens
        hist=complete(h,q,a)
        logs,geometry,center=reader.network(hist,words)
        states=reader.anchor_vectors(h,q,a)
        states=torch.cat((states,center[:,None]),1)
        gen=torch.Generator(device=GPU).manual_seed(SEED)
        proj=torch.randn(states.shape[-1],48,device=GPU,generator=gen)/48**.5
        checkpoint(dest,logp=logs,geometry=geometry,projection=states@proj)
        checkpoint(LOCAL/"states"/model/(dest.stem+".npz"),states=states)
        beh=reader.behavioral(hist) if kind=="main" else []
        bind=binding(reader,hist,f,re.sub(r"[12]$","",label)) if kind=="main" else {}
        free=[]
        if kind=="main" and ai==selection()[0][0]:
            cues=words[:8]
            from persona_associations.model import association_prompt
            responses,_,_=reader.decode([reader.prompt(hist,association_prompt(w)) for w in cues],8)
            free=[dict(cue=w,text=o["text"],terminated=o["terminated"]) for w,o in zip(cues,responses)]
        torch.cuda.synchronize()
        obs[label]=dict(input_key=key,anchor=record,behavior=beh,binding=bind,free=free,seconds=time.monotonic()-start,
                tokens=reader.forward_tokens-t0,peak_mib=torch.cuda.max_memory_allocated()/2**20,concepts=len(words))
        atomic_json(sidecar,obs[label])
    natural=all(v["anchor"]["matched"] for v in obs.values()) and all(len({v["anchor"][j] for v in obs.values()})==1 for j in ("question_offset","answer_offset"))
    atomic_json(meta,dict(key=key,model=model,family=fid,split=f["split"],anchor=ai,concepts=len(words),matched=natural,kind=kind,observations=obs))
    print(model,fid,ai,len(words),"natural",natural,flush=True)

def controls(families):
    order=["base1","base2","relation1","relation2","order1","order2"];result=[]
    for idx,f in enumerate(families[8:14]):
        for tag in ("ordinary","neutral_end","list","scrambled","reset","synonym","role_bag","role_end"):
            versions={}
            alt=families[14+idx]
            for k in order:
                role=k[:-1];v=k[-1];h=[dict(r) for r in f["versions"][k]]
                if tag in ("ordinary","neutral_end"):
                    h=[dict(r) for r in (f if role=="base" else alt)["versions"]["base"+v]]
                    if tag=="neutral_end":h+=chat("Is the note complete?","Yes, the entry is complete.")
                if tag in ("list","scrambled"):
                    # The ordinary A/B arm retains its word frequencies in both lexical controls.
                    selected=(f if role=="base" else alt)["versions"]["base"+v]
                    tokens=re.findall(r"[A-Za-z]+"," ".join(r["content"] for r in selected).lower())
                    if tag=="list":tokens.sort()
                    else:random.Random(SEED+int(v)).shuffle(tokens)
                    h=chat("Please read the list."," ".join(tokens)+".")
                if tag=="role_end":h+=chat("Is the note complete?","Yes, the entry is complete.")
                if tag=="role_bag":h=chat("Please read the list."," ".join(sorted(re.findall(r"[A-Za-z]+"," ".join(r["content"] for r in h).lower())))+".")
                if tag=="reset":h=chat("Is the note complete?","Yes, the entry is complete.")
                if tag=="synonym":
                    h[-1]["content"]=h[-1]["content"].replace("collaborate","cooperate").replace("team","partnership").replace("participants","volunteers")
                versions[k]=h
            result.append(dict(id=f"X{idx:02d}_{tag}",split="diagnostic",versions={k:versions[k] for k in order if not k.startswith("order")},execution_order=order[:4],setting=f["setting"],names=f["names"]))
    return result

def run(stage,opts,device):
    model=opts[0];families=json_at(OUT/"materials.json");panel=json_at(OUT/"panel.json")
    if stage=="review":return blind_review(families,model)
    anchors,rates=selection()
    if stage in ("evaluate","controls"):
        lock=json_at(OUT/"freeze.json")
        if lock["anchors"]!=anchors:raise ValueError("Frozen anchor registry changed")
        frozen=subprocess.check_output(["git","log","-1","--format=%H","--","plan/Phase_2_Protocol.md"],cwd=ROOT,text=True).strip()
        if not frozen or subprocess.run(["git","diff","--quiet",frozen,"--","plan/Phase_2_Protocol.md","configs/phase2.json"],cwd=ROOT).returncode:raise ValueError("Missing committed protocol")
    reader=Model(model)
    active=controls(families) if stage=="controls" else [f for f in families if f["split"]==stage]
    for f in active:
        for ai in anchors[:1] if stage=="controls" else anchors:
            num=int(f["id"][1:3]);n=32
            if stage=="evaluate" and model=="qwen" and ai==anchors[0]:
                n=256 if num==8 else 128 if num<=11 else 64 if num<=15 else 32
            collect(reader,f,ai,panel[:n],"diagnostic" if stage=="controls" else "main")
