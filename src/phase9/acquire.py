"""Measured native events with fixed matching, independent words and controlled schedules."""
import time
from unittest.mock import patch
from phase8.acquire import history
from phase6 import assay
from phase3.precision import direct
from phase4.design import slots
from .common import *

CFG=read(ROOT/"configs/phase9.json")
CONDITIONS={"base8":("AB","BA",8),"lag0":("AB","BA",0),"lag4":("AB","BA",4),"lag16":("AB","BA",16),
            "repeat0":("repeatAB","repeatBA",0),"repeat8":("repeatAB","repeatBA",8),
            "short8":("shortAB","shortBA",8)}
def menus(lane,full):
    if lane=="alternate":return [CFG["alternative_vocabulary"]]*2
    if lane in CONDITIONS:return [CFG["susceptibility_panel"]]*2
    return [WORDS]*2 if full else [[WORDS[i] for i in ids.tolist()] for ids in partitions()[0]]

def collect(sub,m,f,lane,full,device):
    words=menus(lane,full);dest=OUT/lane/m/f["id"]; arr,meta=[dest.with_suffix(t) for t in (".npz",".json")]
    signature=digest([f,m,words,lane,full,file_hash(ROOT/"src/phase9/acquire.py"),file_hash(ROOT/"src/phase8/acquire.py"),file_hash(ROOT/"src/phase6/assay.py")])
    if arr.exists() and meta.exists():
        assert read(meta)["signature"]==signature;return
    arms=CONDITIONS.get(lane,("AB","BA",8));lag=arms[2]
    order=torch.randperm(4,device=GPU,generator=rng(409+f["index"]*7+MODELS.index(m))).tolist()
    values={};started=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for j in order:
        w,a=divmod(j,2);loc=CACHE/"observations"/signature[:18]/str(j)
        rp,mp=[loc.with_suffix(ext) for ext in (".npz",".json")]
        if rp.exists() and mp.exists(): raw=load_arrays(rp);rec=read(mp)
        else:
            with patch.object(assay,"history",history):
                rec,z=assay.observe(sub,f,w,arms[a],lag,words[w],words[w],group=2)
            raw={k:z[k] for k in ("p","bins")};checkpoint(rp,**raw);put(mp,rec)
        values[j]=raw,rec
    records=[values[j][1] for j in range(4)]
    for a,b in ((records[0],records[1]),(records[2],records[3])):
        for key in ("turns","multiset","ending","anchor_offset","end_offset","probe_offsets"):assert a[key]==b[key],(f["id"],lane,key)
        assert a["input_digest"]!=b["input_digest"]
    checkpoint(arr,**{key:torch.stack([values[j][0][key] for j in range(4)]) for key in ("p","bins")})
    put(meta,dict(signature=signature,model=m,family=f["id"],lane=lane,full=full,rows=records,device=device,
        precision="fp32",tf32=False,shape=[len(words[0]),len(words[0])],seconds=time.monotonic()-started,
        peak_mib=torch.cuda.max_memory_allocated()/2**20,execution_order=order))
    print(m,f["id"],lane,len(words[0]),round(time.monotonic()-started,1),flush=True)

def verify_packing(sub,m,f,device):
    old=load_arrays(OUT/"core"/m/(f["id"]+".npz"))["p"]
    s,t=partitions()[0];errs=[];new=[];base=[];teacher=[]
    for j in range(4):
        w,a=divmod(j,2);ids=(s,t)[w];ws=[WORDS[i] for i in ids.tolist()]
        with patch.object(assay,"history",history):_,var=assay.observe(sub,f,w,("AB","BA")[a],8,ws,ws,group=1)
        raw=old[j,ids][:,ids];new.append(var["p"]);base.append(raw)
        _,_,dialog,*_=history(sub,f,w,("AB","BA")[a],8)
        independent=direct(sub,[sub.prompt(dialog,assay.PROMPT.format(c)) for c in ws[:2]],ws[:4],batch=3).exp()
        teacher.append(independent)
        errs.append([float((var["p"]-raw).abs().max()),float((raw[:2,:4]-independent).abs().max())])
    def score(z):
        x,y=pairs(torch.stack(z).reshape(1,2,2,32,32));p=pack(m)
        return cos(graph_predict(x,pick(p,"graph"),len(p["t"])),y)[0]
    sd=float((score(base)-score(new)).abs()); assert tensor(errs).max()<3e-4 and sd<.005
    checkpoint(OUT/"precision"/(m+".npz"),alternate=torch.stack(new),original=torch.stack(base),teacher_forced=torch.stack(teacher))
    put(OUT/"precision"/(m+".json"),dict(model=m,device=device,pilot=f["id"],packing_and_direct=errs,graph_cosine_error=sd,
        confirmatory_threshold=1e-9,secondary_tolerance=max(4*sd,read(V8/"precision"/m/"tolerance.json")["tolerance"])))

def run(args,device):
    mode,m=args[:2];d=read(OUT/"design.json");fs=read(DATA/"matched.json")
    assert read(OUT/"materials.json")["scope_sha256"]==file_hash(DATA/"scope_audit.json")
    if mode=="pilot":
        assert not (OUT/"opening.json").exists()
        sub=assay.NetworkReader(m,"fp32")
        group=[f for f in fs if f["split"]=="pilot"]
        for j,f in enumerate(group):collect(sub,m,f,"core",j<2,device)
        verify_packing(sub,m,group[0],device);return
    from .registration import check
    check();lane=args[2];start,stop=map(int,args[3:5])
    ids=d["assigned" if lane=="core" else "intervention" if lane in CONDITIONS else lane]
    if lane=="originalends":fs=read(DATA/"families.json")
    by={f["id"]:f for f in fs};selected=ids[start:stop];assert selected
    sub=assay.NetworkReader(m,"fp32")
    for key in selected:
        assert by[key]["split"]=="candidate"
        collect(sub,m,by[key],lane,key in d["full"] and lane in ("core","originalends"),device)
