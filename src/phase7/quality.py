"""Outcome-blind materials, control sensitivity and independent topical-similarity checks."""
import re
from pathlib import Path
from transformers import AutoModel,AutoTokenizer
from persona_associations.device import gpu_tree
from persona_associations.review import Judge
from phase4.design import original
from phase6.text_features import REV
from phase6.screen import RELATED,FACTS,fidelity,relation
from .material import historic_topics,norm
from .common import *


def exchange_set(x):
    if isinstance(x,list):
        for a,b in zip(x,x[1:]):
            if isinstance(a,dict) and isinstance(b,dict) and a.get("role")=="user" and b.get("role")=="assistant":
                yield norm(a["content"])+" | "+norm(b["content"])
        for v in x:yield from exchange_set(v)
    if isinstance(x,dict):
        qa=x.get("qa")
        if isinstance(qa,list) and len(qa)==2:
            yield norm(qa[0])+" | "+norm(qa[1])
        for v in x.values():yield from exchange_set(v)


def provenance(fs):
    old=historic_topics()
    old_dialogue=set()
    for name in ("results/ada_associations_v1/materials.json","results/ada_associations_v1/screened_materials.json",
                 "results/ada_associations_v2/materials.json","results/ada_associations_v3/family_registry.json",
                 "data/phase4/families.json","data/phase5/families.json","data/phase6/families.json"):
        old_dialogue.update(exchange_set(read(ROOT/name)))
    seen={};overlaps=[];same=[];alltopics=[]
    for f in fs:
        alltopics.extend(norm(t) for t in f["topics"])
        turns=list(exchange_set(f["versions"]))
        if len(set(turns))!=len(turns):same.append(f["id"])
        for turn in turns:
            if turn in seen and seen[turn]!=f["id"] or turn in old_dialogue:
                overlaps.append(dict(family=f["id"],earlier=seen.get(turn,"previous phase"),turn=turn))
            seen[turn]=f["id"]
    assert len(set(alltopics))==len(alltopics) and not (set(alltopics)&old)
    prior=sorted(old)
    labels=[t for f in fs for t in f["topics"]]
    texts=prior+labels
    path=Path.home()/".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"/REV
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    enc=AutoModel.from_pretrained(path,local_files_only=True,device_map={"":GPU}).eval()
    gpu_tree([*enc.parameters(),*enc.buffers()])
    vec=[]
    for j in range(0,len(texts),64):
        z=tok(texts[j:j+64],padding=True,truncation=True,max_length=128,return_tensors="pt").to(GPU)
        h=enc(**z).last_hidden_state
        vec.append(unit((h*z.attention_mask[:,:,None]).sum(1)/z.attention_mask.sum(1,keepdim=True)).double())
    em=torch.cat(vec)
    closest=(em[len(prior):]@em[:len(prior)].T).max(1)
    pairs=[]
    for j,f in enumerate(fs):
        sl=slice(2*j,2*j+2)
        pairs.append(dict(family=f["id"],neighbors=[prior[i] for i in closest.indices[sl].tolist()],
                          cosines=closest.values[sl].tolist()))
    put(OUT/"provenance.json",dict(historical_labels=len(old),historical_exchanges=len(old_dialogue),
        new_labels=len(alltopics),new_exchange_strings=len(seen),within_repeats=same,exact_exchange_overlap=overlaps,
        model_revision=REV,nearest_prior=pairs,mechanical_transcriptions=sum(t["format_fallback"] for f in fs for w in f["versions"] for arm in w for t in arm)))


def screen(fs,m,device):
    labels={};prompts=[]
    def add(key,question,truth=None):
        prompts.append(dict(key=key,question=question))
        if truth is not None:labels[key]=truth
    for j,(a,b) in enumerate(RELATED):
        for t,v in [(1,b),(0,RELATED[(j+7)%len(RELATED)][1])]:
            add(f"control/relation/{j}/{t}",relation(a,v),t)
    for j,(a,b,c) in enumerate(FACTS):
        for t,v in [(1,b),(0,c)]:add(f"control/fidelity/{j}/{t}",fidelity(a,v),t)
    cards={(item["family"],item["side"],item["card"]):item["observation"]
           for author in ("nemo","small") for item in read(DATA/f"cards_{author}.json")["rows"]}
    for f in fs:
        for r in (0,1):
            for j,qa in enumerate(original(f,r)):
                add(f'{f["id"]}/fidelity/{r}/{j}',fidelity(cards[f["id"],j//3,j%3]," ".join(qa)))
        add(f'{f["id"]}/topic_pair',relation(*f["topics"]))
    votes=Judge(m).vote(prompts,m)
    rows_csv("review_"+m+".csv",votes)
    rates={}
    for kind in ("relation","fidelity"):
        valid=[v for v in votes if v["key"].startswith("control/"+kind)]
        true=tensor([labels[v["key"]] for v in valid],torch.bool)
        response=tensor([int(v["yes"]) for v in valid],torch.bool)
        se=float(response[true].double().mean());sp=float((~response[~true]).double().mean())
        rates[kind]=dict(sensitivity=se,specificity=sp,qualified=min(se,sp)>=.75)
    put(OUT/"quality"/(m+".json"),dict(rates=rates,items=len(votes),device=device,
        role="Outcome-blind descriptive screen; factual eligibility alone defines the primary sample."))


def run(args,device):
    fs=read(DATA/"families.json")
    if args==["provenance"]:provenance(fs)
    else:screen(fs,args[0],device)
