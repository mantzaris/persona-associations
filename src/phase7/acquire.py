"""Fresh FP32 terminated-event measurements with native token and matched-order checks."""
import time
from phase6.assay import NetworkReader,observe,history,PROMPT
from phase3.precision import direct
from phase5.acquire import temperature
from .common import *


def extension():
    p=V6/"pilots"/"qwen"/"n128.json"
    words=read(p)["cues"]
    assert words==read(V6/"pilots/phi/n128.json")["cues"]
    excluded=set(read(V6/"instrument.json")["words"])
    acceptable=torch.stack([load_arrays(V6/"pilots"/m/"n128.npz")["p"].sum(-1)>.01 for m in MODELS]).all(0)
    candidates=[i for i in range(64,128) if words[i] not in excluded and bool(acceptable[i])]
    order=torch.randperm(len(candidates),device=GPU,generator=rng(8790))[:8].tolist()
    assert len(order)==8
    new=[words[candidates[j]] for j in order]
    put(OUT/"instrument.json",dict(cues=WORDS,new_cues=new,extension_indices=[candidates[j] for j in order],
        selection="Uniform seeded draw from Phase 6 nested 128-pilot words outside the 80 historical named responses, with at least 1% neutral captured mass on both checkpoints. No new family observations entered selection."))


def cell_order(f,m,lane):
    return torch.randperm(4,device=GPU,generator=rng(2401+26*f["index"]+MODELS.index(m)+701*(lane=="within"))).tolist()


def collect(sub,m,f,lane,device):
    words=read(OUT/"instrument.json")["new_cues"] if lane=="extension" else WORDS
    arms=("within0","within1") if lane=="within" else ("AB","BA")
    dest=OUT/lane/m/f["id"]
    files=[dest.with_suffix(".npz"),dest.with_suffix(".json")]
    signature=digest([f,m,lane,words,file_hash(ROOT/"src/phase7/acquire.py"),file_hash(ROOT/"src/phase6/assay.py")])
    if all(p.exists() for p in files):
        assert read(files[1])["signature"]==signature
        return
    order=cell_order(f,m,lane)
    observations={}
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for j in order:
        w,a=divmod(j,2)
        cache=CACHE/"cells"/signature[:16]/str(j)
        met=cache.with_suffix(".json");arr=cache.with_suffix(".npz")
        if met.exists() and arr.exists():
            row=read(met);vals=load_arrays(arr)
        else:
            row,values=observe(sub,f,w,arms[a],8,words,words,group=2)
            vals={k:values[k] for k in ("p","bins")}
            checkpoint(arr,**vals);put(met,row)
        observations[j]=(row,vals)
    rows=[observations[j][0] for j in range(4)]
    for a,b in ((rows[0],rows[1]),(rows[2],rows[3])):
        for k in ("multiset","turns","ending","anchor_offset","end_offset","probe_offsets"):
            assert a[k]==b[k],(f["id"],k)
        assert a["input_digest"]!=b["input_digest"]
    checkpoint(files[0],**{k:torch.stack([observations[j][1][k] for j in range(4)]) for k in ("p","bins")})
    put(files[1],dict(signature=signature,model=m,family=f["id"],device=device,precision="fp32",tf32=False,
        rows=rows,execution_order=order,seconds=time.monotonic()-start,temperature_C=temperature(),
        peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print(m,lane,f["id"],round(time.monotonic()-start,1),flush=True)


def precision(sub,m,f,device):
    key=f["id"]
    loc=OUT/"precision"/m/key
    if loc.with_suffix(".json").exists() and loc.with_suffix(".npz").exists():return
    original=load_arrays(OUT/"core"/m/(key+".npz"))["p"]
    other=[];verified=[]
    cues=[0,21,63];targets=[0,1,8,32,63]
    for j in range(4):
        w,a=divmod(j,2);arm=("AB","BA")[a]
        _,v=observe(sub,f,w,arm,8,WORDS,WORDS,group=1)
        other.append(v["p"])
        _,_,dialogue,*_=history(sub,f,w,arm,8)
        prompts=[sub.prompt(dialogue,PROMPT.format(WORDS[c])) for c in cues]
        verified.append(direct(sub,prompts,[WORDS[i] for i in targets],batch=3).exp())
    alt=torch.stack(other);separate=torch.stack(verified)
    err=float((alt-original).abs().max())
    de=float((separate-original[:,cues][:,:,targets]).abs().max())
    assert max(err,de)<3e-4,(m,key,err,de)
    checkpoint(loc.with_suffix(".npz"),alternate=alt,direct=separate)
    put(loc.with_suffix(".json"),dict(model=m,family=key,device=device,full_packing_max=err,direct_max=de,cues=cues,targets=targets))


def run(args,device):
    if args==["instrument"]:return extension()
    mode,m=args[:2]
    assert m in MODELS
    fs=read(DATA/"families.json")
    if mode=="pilot":
        roster=fs[:4]
        assert all(f["split"]=="pilot" for f in roster)
    elif mode=="evaluation":
        from .registration import check
        check()
        ids=read(OUT/"design.json")["assigned"]
        by={f["id"]:f for f in fs}
        roster=[by[k] for k in ids]
    else:raise ValueError(mode)
    option=args[2:] or ["all"]
    if option[0]=="core":
        assert mode=="evaluation" and len(option)==3
        start,stop=map(int,option[1:])
        assert 0<=start<stop<=len(roster)
        targets=roster[start:stop]
    else:
        assert option in (["all"],["supplement"])
        targets=roster if option==["all"] else []
    sub=NetworkReader(m,"fp32")
    for f in targets:
        collect(sub,m,f,"core",device)
    if option[0]!="core":
        precision(sub,m,roster[0],device)
        if mode=="evaluation":
            for f in roster[:8]:collect(sub,m,f,"within",device)
            for f in roster[:12]:collect(sub,m,f,"extension",device)
