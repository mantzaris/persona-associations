"""Six-exchange controlled histories, native boundaries and blinded battery schedules."""
from itertools import product
from phase3.material import messages
from phase4.design import NEUTRAL,slots,chat_prefix,original,PRIMARY
from .common import *
CFG=read(ROOT/"configs/phase5.json")
EXTRA={"alt0":[0,4,3,1],"alt1":[4,0,1,3],"alt2":[1,3,4,0],"alt3":[3,1,0,4]}
ALL=(*PRIMARY,*EXTRA)
HUMAN=("Have you guessed the riddle yet?","No, I give it up")

def order(f,arm):
    i=f["index"]
    if arm in EXTRA:
        ref=slots(i,"AB");return [ref[0],*EXTRA[arm],ref[-1]]
    return slots(i,arm)

def exchanges(f,r,arm,lag,suffix):
    items=original(f,r);i=f["index"]
    ending=[NEUTRAL[(i*3+j)%len(NEUTRAL)] for j in range(lag)]
    if suffix=="literary" and ending:ending[0]=HUMAN
    if suffix=="long":ending=[(q+" Please take your time.",a+" That is what was written down.") for q,a in ending]
    if suffix=="related":ending=[items[2 if j%2==0 else 5] for j in range(lag)]
    return [items[k] for k in order(f,arm)]+ending

def context(sub,f,r,arm,lag,ai,suffix):
    tr=exchanges(f,r,arm,lag,suffix);h=messages(tr);q,a=ORIGINAL["anchors"][ai]
    prompt=sub.prompt(h,q);hist=h+messages([(q,a)]);complete=chat_prefix(sub,hist)
    assert complete[:len(prompt)]==prompt
    ids=complete[len(prompt):];canon=ids[:ids.index(sub.end)+1]
    return tr,hist,prompt,complete,canon,len(prompt)+len(canon)-2

def calls(f,model,lane):
    i=f["index"];j=i-16;ai=i%2;pr=(i//2)%2;dev=i<16
    calls=[]
    def add(arms,rs=(0,1),lags=(8,),anchor=ai,probe=pr,suffix="standard"):
        for r,lag,arm in product(rs,lags,arms):
            row=(r,arm,lag,anchor,probe,suffix)
            if row not in calls:calls.append(row)
    if lane=="core":
        add(PRIMARY)
        if model=="nemo":
            if j<4:add(EXTRA)
            return calls
        if (dev and i%4==0) or (not dev and j<CFG["k8_families"]):add(EXTRA)
        if (dev and i%4==0) or (not dev and j<CFG["writer3_families"]):add(PRIMARY,rs=(2,))
        if (dev and i%4==0) or (not dev and j<CFG["temporal_families"]):add(PRIMARY,lags=CFG["lags"])
        if (dev and i%4==0) or (not dev and j<CFG["control_families"]):
            add(PRIMARY,anchor=1-ai);add(PRIMARY,probe=1-pr)
            for s in ("long","related","literary"):add(("AB","BA"),suffix=s)
            add(("neutral",),rs=(0,))
    elif lane=="pool":
        add(("AB","BA"))
    elif lane=="dense":
        add(("AB","BA"))
    return calls
