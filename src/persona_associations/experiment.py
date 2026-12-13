"""Restartable units. Each file has one verified payload and a commit record."""
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import torch
from .graphs import association, quartet, ranks
from .io import ROOT, atomic_json, digest, file_hash, settings
from .model import Reader, association_prompt
from .stimuli import BANK, COMMON_END, NEUTRAL, controlled_versions, ordinary, panel, roles


def units(tok,stage,size,out_root=None):
    pairs=ordinary(tok)
    if stage in ("evaluate","replicate","second","controls"):
        selected=(out_root or ROOT/"results"/settings()["study"])/"screened_materials.json"
        pairs=json.loads(selected.read_text())
    out=[]
    def add(arm,pair,split,versions,idx=0,panel_name="primary",details=None,topics=None):
        q,ans=BANK["anchors"][split][idx]
        key=f"{arm}_{pair}_{idx}_{panel_name}"
        out.append(dict(id=key,arm=arm,pair=pair,split=split,versions=versions,anchor=idx,question=q,
                        answer=ans,panel=panel_name,topics=topics or [],details=details or {}))
    split={"pilot":"pilot","develop":"develop","evaluate":"evaluate","replicate":"evaluate","controls":"evaluate","second":"evaluate"}.get(stage)
    if split:
        group=[p for p in pairs if p["split"]==split]
        for i,p in enumerate(group):
            def register(arm,versions,idx=0,panel_name="primary"):
                add(arm,p["pair"],split,versions,idx,panel_name,p["details"],p["topics"])
            if stage in ("pilot","develop","evaluate","replicate","second"):
                if stage=="second" and i>=8:
                    continue
                for idx in range(2):
                    register("ordinary",p["versions"],idx,"second" if stage=="second" else "primary")
            if stage in ("pilot","controls") and i < (4 if stage=="pilot" else 12):
                register("common_end",{k:v+roles(COMMON_END) for k,v in p["versions"].items()})
                register("word_list",{k:roles(list(itertools.chain.from_iterable(
                    [(("user","Next entry?"),("assistant",term+".")) for term in words]))) for k,words in p["details"].items()})
        if stage in ("pilot","controls"):
            empty={k:[] for k in ("A1","A2","B1","B2")}
            add("reset",f"neutral_{split}",split,empty)
            n=roles(NEUTRAL)
            # Cross two incidental wording contrasts within a single administrative topic.
            alternatives={"A1":("Monday","ten"),"B1":("Tuesday","nine"),"A2":("Friday","two"),"B2":("Sunday","six")}
            add("neutral",f"neutral_{split}",split,{k:[dict(role=m["role"],content=m["content"].replace("Monday",day).replace("ten",hour)) for m in n] for k,(day,hour) in alternatives.items()})
        if stage in ("pilot","develop","controls"):
            for sp,name,*ent in BANK["scenarios"]:
                if sp==split:
                    add("controlled",name,sp,controlled_versions(ent))
                    if stage!="develop":
                        add("order_only",name,sp,controlled_versions(ent,True))
    if stage=="second":
        add("reset","neutral_second","evaluate",{k:[] for k in ("A1","A2","B1","B2")},panel_name="second")
    if stage=="controls":
        from .controls import repair
        out=[repair(tok,u) for u in out]
    return out


def _cpu(obj):
    if isinstance(obj,torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj,dict):
        return {k:_cpu(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [_cpu(v) for v in obj]
    return obj


def load_unit(path,expected=None,device="cuda:0"):
    record=path.with_suffix(".json")
    if not path.exists() or not record.exists():
        return None
    meta=json.loads(record.read_text())
    if (expected and meta["key"]!=expected) or meta["sha256"]!=file_hash(path):
        return None
    return torch.load(path,map_location=device,weights_only=True)


def save_unit(path,value,key):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    torch.save(_cpu(value),tmp)
    os.replace(tmp,path)
    atomic_json(path.with_suffix(".json"),dict(key=key,sha256=file_hash(path)))


def measurement_digest():
    return digest({p.name:file_hash(p) for p in [ROOT/"configs/study.json",*(ROOT/"data/stimuli").glob("*.json"),
        ROOT/"data/stimuli/topics.txt",*(ROOT/"src/persona_associations"/n for n in
        ("io.py","stimuli.py","model.py","experiment.py","graphs.py","device.py","controls.py"))]})


def measure_unit(reader,unit):
    cfg=settings()
    labels=["A1","A2","B1","B2"]
    histories=[unit["versions"][k] for k in labels]
    completed,anchor=reader.anchor(histories,unit["question"],unit["answer"])
    words=panel(unit["panel"])
    items=BANK["choices"][unit["split"]]
    results=[]
    unique={}
    for i,m in enumerate(completed):
        key=digest(reader.format(m))
        if key not in unique:
            unique[key]=reader.measure(m,words,items,unit["split"],extra=unit["split"]=="pilot")
        results.append(unique[key])
    audit=[]
    if unit["split"] in ("pilot","develop") and unit["arm"]=="ordinary" and unit["anchor"]==0:
        # Eight of 32 cues at one of two anchor blocks makes 12.5% of ordinary cue-history cells.
        for j,m in enumerate(completed):
            offset=(j+int(unit["pair"][1:]))%4
            for word in words[offset::4]:
                audit.append(dict(history=labels[j],**reader.audit(m,words,word)))
    control=[]
    if unit["details"]:
        terms=[unit["details"][k][0].split()[0] for k in ("A1","B1")]
        # Use complete common-case word token paths where the initial forms are available.
        from .stimuli import candidates
        try:
            alternatives=candidates(reader.tok,terms)
        except ValueError:
            alternatives=[]
        if alternatives:
            ids=[reader.probe(m,association_prompt("notes")) for m in completed]
            logits=reader.forward(ids)[0].double().log_softmax(-1)
            control=(logits[:,alternatives[0]].logsumexp(-1)-logits[:,alternatives[1]].logsumexp(-1)).tolist()
    facts=reader.decode([reader.probe(m,"What is one plus one? Give only the digit.") for m in completed],6)[0]
    return dict(unit=unit,anchor=anchor,profiles=results,audit=audit,near_control=control,
                factual=[dict(correct=o["ids"]==reader.tok.encode("2")+[reader.end],length=len(o["ids"])) for o in facts])


def run_stage(stage,size,out,device,limit=None):
    cfg=settings()
    protocol_file=out/"protocol.json"
    gated=stage in ("evaluate","replicate","controls","second")
    if gated and not protocol_file.exists():
        raise RuntimeError("Freeze the exploratory protocol first")
    started=time.perf_counter()
    reader=Reader(size)
    material=units(reader.tok,stage,size,out)
    if limit is not None:
        material=material[:limit]
    code=measurement_digest()
    if gated:
        lock=json.loads(protocol_file.read_text())
        import subprocess
        released=subprocess.check_output(["git","show","HEAD:"+str(protocol_file.relative_to(ROOT))],cwd=ROOT)
        if json.loads(released)!=lock or file_hash(out/"screened_materials.json")!=lock["files"]["screened_materials.json"]:
            raise RuntimeError("Lock and selected material must match the committed protocol")
        if lock["measurement_digest"]!=code:
            raise RuntimeError("Measurement code or stimuli changed after the lock")
    batch_id=digest([code,cfg["models"][size],cfg,lock["digest"] if gated else "exploratory"])
    folder=ROOT/".local/units"/size/batch_id
    folder.mkdir(parents=True,exist_ok=True)
    atomic_json(out/f"index_{stage}_{size}.json",dict(folder=str(folder.relative_to(ROOT)),units=[u["id"] for u in material],
            model=size,revision=cfg["models"][size],measurement_digest=code,stage=stage,device=device,
            protocol_digest=(lock["digest"] if gated else None)))
    for i,u in enumerate(material):
        key=digest([batch_id,u])
        dest=folder/(u["id"]+".pt")
        if load_unit(dest,key,device="cpu") is not None:
            print(f"reused {u['id']}",flush=True)
            continue
        torch.cuda.synchronize()
        then=time.perf_counter()
        previous=reader.forward_tokens
        outputs=reader.generated_tokens
        torch.cuda.reset_peak_memory_stats()
        data=measure_unit(reader,u)
        torch.cuda.synchronize()
        data["resources"]=dict(seconds=time.perf_counter()-then,allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20,forward_tokens=reader.forward_tokens-previous,
                 generated_tokens=reader.generated_tokens-outputs)
        data["key"]=key
        data["protocol_digest"]=lock["digest"] if gated else batch_id
        save_unit(dest,data,key)
        print(f"{stage} {size} {i+1}/{len(material)} {u['id']} {data['anchor']['reason']} {data['resources']['seconds']:.1f}s",flush=True)
    atomic_json(out/f"session_{stage}_{size}.json",dict(stage=stage,size=size,total_seconds=time.perf_counter()-started,
                device=device,planned=len(material),model_revision=cfg["models"][size]))
