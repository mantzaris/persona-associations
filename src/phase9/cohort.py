"""Expose separately the scored words and the complete independently assigned networks."""
from .common import *
from phase8.inference import full_cohort as old_full
from phase8.common import D6,D7

def fresh_measure(m,f,lane):
    base=OUT/lane/m/f["id"]; meta=read(base.with_suffix(".json"))
    p=load_arrays(base.with_suffix(".npz"))["p"]
    assert meta["model"]==m and meta["family"]==f["id"] and meta["precision"]=="fp32" and not meta["tf32"]
    return p, all(v["natural"]["exact"] for v in meta["rows"]),meta

def cohort(m,phase):
    if phase in (7,8):return old_data(m,phase)
    design=read(OUT/"design.json");by={f["id"]:f for f in read(DATA/"matched.json")}
    fs=[by[i] for i in design["assigned"]];rows=[];eligible=[]
    for f in fs:
        p,ok,meta=fresh_measure(m,f,"core");eligible.append(ok)
        if meta["full"]:
            z=torch.stack([p[2*w:2*w+2][:,v][:,:,v] for w,v in enumerate(partitions()[0])])
        else:z=p.reshape(2,2,32,32)
        rows.append(z)
    return fs,torch.stack(rows),tensor(eligible,torch.bool)

def full(m,phase,lane="core"):
    if phase in (6,7):
        fs,p,ok=archive(m,phase)
        return [f for f,b in zip(fs,ok.tolist()) if b],p[ok]
    if phase==8:
        ids,p=old_full(m,"core");by={f["id"]:f for f in read(D8/"families.json")}
        return [by[key] for key in ids],p
    d=read(OUT/"design.json");ids=d["full" if lane=="core" else lane if lane in ("alternate","originalends") else "intervention"]
    by={f["id"]:f for f in read(DATA/"matched.json")};rows=[];fs=[]
    for i in ids:
        p,ok,_=fresh_measure(m,by[i],lane)
        if ok:rows.append(p);fs.append(by[i])
    return fs,torch.stack(rows)

def strata(fs,phase):
    tags=[v["index"]%16 if phase<8 else v["block"] for v in fs]
    return tensor(tags,torch.long).unique(sorted=True,return_inverse=True)[1]

def training_rosters():
    return {6:read(D6/"families.json"),7:read(D7/"families.json"),
            8:read(D8/"families.json"),9:read(DATA/"roster.json")}
