"""Acquire complete native word events for independently matched histories on the Ada."""
import time
from unittest.mock import patch
from phase3.material import messages
from phase3.precision import direct
from phase4.design import slots, original, chat_prefix, NEUTRAL
from phase6 import assay
from phase6.common import INSTRUMENT
from phase5.acquire import temperature
from .operators import *

DIFFERENT="What is the first word you associate with {}? Reply with one English word different from the cue, in lowercase, without punctuation."
SUFFIXES=(0,4,8,12)


def history(sub,f,wording,arm,lag):
    entries=[original(f,wording)[i] for i in slots(f["bookend"],arm)]
    closing=[NEUTRAL[(SUFFIXES[f["suffix"]]+j)%len(NEUTRAL)] for j in range(lag)]
    turns=entries+closing
    dialog=messages(turns)
    q,a=INSTRUMENT["anchors"][f["anchor"]]
    prefix=sub.prompt(dialog,q)
    full=dialog+messages([(q,a)])
    complete=chat_prefix(sub,full)
    assert complete[:len(prefix)]==prefix
    rest=complete[len(prefix):];canon=rest[:rest.index(sub.end)+1]
    pos=len(prefix)+len(canon)-2
    sub.additional_positions=[len(chat_prefix(sub,messages(v)))-1 for v in (turns[:1],entries,turns)]
    return turns,closing,full,prefix,complete,canon,pos


def collect(sub,m,f,lane,full,device,group=2):
    s,t=partitions()[0]
    menus=[WORDS,WORDS] if full else [[WORDS[i] for i in ids.tolist()] for ids in (s,t)]
    prompt=DIFFERENT if lane=="different" else assay.PROMPT
    arms=("within0","within1") if lane=="within" else ("AB","BA")
    dest=OUT/lane/m/f["id"]
    arr,meta=[dest.with_suffix(ext) for ext in (".npz",".json")]
    signature=digest([f,m,lane,menus,prompt,group,file_hash(ROOT/"src/phase8/acquire.py"),file_hash(ROOT/"src/phase6/assay.py")])
    if arr.exists() and meta.exists():
        assert read(meta)["signature"]==signature
        return
    order=torch.randperm(4,device=GPU,generator=rng(2031+f["index"]*9+MODELS.index(m))).tolist()
    start=time.monotonic();cells={}
    torch.cuda.reset_peak_memory_stats()
    for j in order:
        w,a=divmod(j,2)
        part=CACHE/"observations"/signature[:20]/str(j)
        pp,mm=[part.with_suffix(ext) for ext in (".npz",".json")]
        if pp.exists() and mm.exists():
            arrays=load_arrays(pp);record=read(mm)
        else:
            with patch.multiple(assay,history=history,PROMPT=prompt):
                record,v=assay.observe(sub,f,w,arms[a],8,menus[w],menus[w],group=group)
            arrays={k:v[k] for k in ("p","bins")}
            checkpoint(pp,**arrays);put(mm,record)
        cells[j]=(record,arrays)
    records=[cells[j][0] for j in range(4)]
    for a,b in ((records[0],records[1]),(records[2],records[3])):
        assert a["input_digest"]!=b["input_digest"]
        for key in ("turns","multiset","ending","anchor_offset","end_offset","probe_offsets"):
            assert a[key]==b[key],(f["id"],key)
    checkpoint(arr,**{k:torch.stack([cells[j][1][k] for j in range(4)]) for k in ("p","bins")})
    put(meta,dict(signature=signature,model=m,family=f["id"],lane=lane,device=device,precision="fp32",tf32=False,
        full=full,menus=menus,rows=records,execution_order=order,seconds=time.monotonic()-start,
        peak_mib=torch.cuda.max_memory_allocated()/2**20,temperature_C=temperature()))
    print(m,f["id"],lane,len(menus[0]),round(time.monotonic()-start,1),flush=True)


def precision(sub,m,f,device):
    receipt=OUT/"precision"/m/(f["id"]+".json")
    if receipt.exists():return
    outputs={}
    for lane,prompt in (("core",assay.PROMPT),("different",DIFFERENT)):
        base=load_arrays(OUT/lane/m/(f["id"]+".npz"))["p"]
        err=[];originals=[];alternates=[];directs=[]
        for j in range(4):
            w,a=divmod(j,2);arm=("AB","BA")[a]
            # Different branch packing and shorter menus give an independent consistency check.
            cues=[0,8,16,31,45,63];tg=[0,1,8,12,17,20,33,50,63]
            with patch.multiple(assay,history=history,PROMPT=prompt):
                _,alt=assay.observe(sub,f,w,arm,8,[WORDS[i] for i in cues],[WORDS[i] for i in tg],group=1)
            _,_,dialog,*_=history(sub,f,w,arm,8)
            z=direct(sub,[sub.prompt(dialog,prompt.format(WORDS[c])) for c in cues[:2]],[WORDS[i] for i in tg[:4]],batch=3).exp()
            ref=base[j,cues][:,tg]
            err.append(torch.stack(((ref-alt["p"]).abs().max(),(ref[:2,:4]-z).abs().max())))
            originals.append(ref);alternates.append(alt["p"]);directs.append(z)
        errors=torch.stack(err).amax(0)
        assert errors.max()<3e-4,(m,lane,errors)
        outputs[lane]=dict(packing=float(errors[0]),teacher_forcing=float(errors[1]))
        checkpoint(receipt.with_name(f["id"]+"_"+lane+".npz"),original=torch.stack(originals),alternate=torch.stack(alternates),direct=torch.stack(directs))
    put(receipt,dict(device=device,errors=outputs,group=1))


def tolerance(sub,m,f,device):
    receipt=OUT/"precision"/m/"tolerance.json"
    if receipt.exists():return
    pack=load_arrays(OUT/"operators"/(m+".npz"));g=pick(pack,"graph");gl=pick(pack,"global")
    ss,tt=partitions()[0]
    masks=[coordinates(v,"off") for v in (ss,tt)]
    full=load_arrays(OUT/"core"/m/(f["id"]+".npz"))["p"]
    alt=[];ref=[]
    for j in range(4):
        w,a=divmod(j,2);ids=(ss,tt)[w]
        words=[WORDS[i] for i in ids.tolist()]
        with patch.multiple(assay,history=history):
            _,values=assay.observe(sub,f,w,("AB","BA")[a],8,words,words,group=1)
        alt.append(values["p"]);ref.append(full[j,ids][:,ids])
    alt=torch.stack(alt);ref=torch.stack(ref)
    def scores(p):
        off=~eye(p.shape[-1]).bool()
        x=(p[0].sqrt()-p[1].sqrt())[off][None];y=(p[2].sqrt()-p[3].sqrt())[off][None]
        yp=graph_predict(x,g,len(masks[1]))
        z=graph_predict(residual(x,g["mean_x"]),g,len(masks[1]))
        return torch.stack([cos(yp,y).squeeze(),cos(global_predict(x,gl),y).squeeze(),
                 cos(residual(z,g["mean_y"]),residual(y,g["mean_y"])).abs().squeeze(),
                 *[cos(graph_predict(x,g,len(masks[1]),random_routes(g,j)),y).squeeze() for j in range(24)]])
    err=(scores(alt)-scores(ref)).abs().max()
    floor=max(1e-7,4*float(err))
    assert (alt-ref).abs().max()<3e-4 and floor<.02
    checkpoint(receipt.with_name("primary_packing.npz"),alternate=alt,original=ref)
    put(receipt,dict(device=device,model=m,development_family=f["id"],probability_max=float((alt-ref).abs().max()),
        max_score_error=float(err),tolerance=floor,definition="Four times the largest independent packing difference over 27 unit-free development scores, with a 1e-7 floor."))


def run(args,device):
    action,m=args[:2];fs=read(DATA/"families.json")
    assert m in MODELS
    if action=="pilot":
        subset=[f for f in fs if f["split"]=="pilot"]
        assert len(subset)==8
        sub=assay.NetworkReader(m,"fp32")
        for f in subset:
            full=f["index"]<2
            collect(sub,m,f,"core",full,device)
            if full:collect(sub,m,f,"different",True,device)
        precision(sub,m,subset[0],device)
        tolerance(sub,m,subset[0],device)
        return
    assert action=="evaluation"
    from .registration import check
    check()
    design=read(OUT/"design.json")
    ids=design["assigned"];lane=args[2];assert lane in ("core","within","different")
    if lane!="core":ids=design[lane]
    a,b=map(int,args[3:5]);assert 0<=a<b<=len(ids)
    by={f["id"]:f for f in fs}
    sub=assay.NetworkReader(m,"fp32")
    for key in ids[a:b]:
        assert by[key]["split"]=="candidate"
        collect(sub,m,by[key],lane,key in design["full"] or lane=="different",device)
