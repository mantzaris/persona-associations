"""Content-preserving schedules and auditable token alignment."""
import random
from .common import *
from phase3.material import messages

NEUTRAL=[
 ("Is the sheet dated?","Yes, the date is on top."),("Where is the small mark?","Beside the left margin."),
 ("Has the page been turned?","It lies face up."),("How is the slip arranged?","The short side faces me."),
 ("Is the heading visible?","It is on the first line."),("Where did the envelope go?","On the plain tray."),
 ("Was a copy kept?","One copy is on file."),("How does the note close?","With a plain full stop."),
 ("Is there room below?","The lower half is empty."),("What about the flap?","It has been folded over."),
 ("Where is the pale tab?","Near the upper corner."),("Has the sheet moved?","It is still in place."),
 ("Which face is showing?","The unmarked one."),("Did the label fit?","It fitted along the edge."),
 ("Where is the second slip?","It sits under the first."),("What is visible now?","The printed line above the fold.")]
PRIMARY=("AB","BA","within0","within1")
LAGS=(0,1,2,4,8,16,32,64)
def slots(i,arm):
    first,last=(2,5) if i%2==0 else (5,2)
    interiors={"AB":[0,1,3,4],"BA":[3,4,0,1],"within0":[0,3,1,4],"within1":[1,4,0,3]}
    if arm in interiors:return [first,*interiors[arm],last]
    if arm=="random":
        interior=[0,1,3,4];random.Random(seed(f"perm {i}")).shuffle(interior)
        return [first,*interior,last]
    return {"pureAB":[2,0,1,3,4,5],"pureBA":[5,3,4,0,1,2],"aloneA":[2,0,1],"aloneB":[5,3,4],
            "sameA":[2,1,0],"repeatAB":[first,0,1,0,1,3,4,3,4,last],"repeatBA":[first,3,4,3,4,0,1,0,1,last],
            "cycleAB":[first,0,1,3,4,3,4,0,1,last],"cycleBA":[first,3,4,0,1,0,1,3,4,last],
            "shortAB":[first,0,3,last],"shortBA":[first,3,0,last],"neutral":[],"empty":[]}[arm]
def original(f,r):
    return [tuple(x["qa"]) for side in f["versions"][r] for x in side]
def turns(f,r,arm,lag,suffix="standard"):
    i=int(f["id"][1:]); items=original(f,r)
    order=slots(i,arm)
    if arm=="empty":return []
    shift=(i*3)%len(NEUTRAL)
    neutral=[NEUTRAL[(shift+j)%len(NEUTRAL)] for j in range(lag)]
    if suffix=="long":
        neutral=[(q+" Please take a moment before you reply.",a+" That is the detail recorded on this occasion.") for q,a in neutral]
    if suffix=="related":
        neutral=[items[2 if j%2==0 else 5] for j in range(lag)]
    return [items[k] for k in order]+neutral
def assignment(f):
    i=int(f["id"][1:]);return i%2,(i//2)%2
def temporal(f,model):
    i=int(f["id"][1:])
    return f["split"]!="evaluation" or (i-10)%2==0
def schedules(f,model):
    i=int(f["id"][1:]); anchor,prompt=assignment(f)
    calls=[]
    def add(arm,r=0,lag=8,ai=anchor,pr=prompt,suffix="standard"):
        key=(arm,r,lag,ai,pr,suffix)
        if key not in calls:calls.append(key)
    for r in range(2):
        for arm in PRIMARY:add(arm,r)
    for arm in ("random","pureAB","pureBA","aloneA","aloneB","sameA","neutral","empty"):
        add(arm,lag=0 if arm=="empty" else 8)
    if f["split"]!="evaluation" or (i-10)%4==0:
        for arm in ("AB","BA"):
            add(arm,ai=1-anchor);add(arm,pr=1-prompt)
    if temporal(f,model):
        for lag in LAGS:
            for arm in ("AB","BA"):add(arm,lag=lag)
        for arm in ("within0","within1"):add(arm,lag=16)
        for arm in ("shortAB","shortBA","repeatAB","repeatBA","cycleAB","cycleBA"):add(arm)
        if f["split"]!="evaluation" or (i-10)%4==0:
            for suffix in ("long","related"):
                for arm in ("AB","BA"):add(arm,suffix=suffix)
    return calls

def chat_prefix(sub,h):
    if not h and sub.name=="nemo":
        return [sub.tok.bos_token_id]
    ids=sub.format(h,False)
    # Phi ends a standalone document with an extra EOS. A subsequent user turn follows
    # the assistant message terminator directly in its native multi-turn template.
    if sub.name=="phi" and ids and ids[-1]==sub.tok.convert_tokens_to_ids("<|endoftext|>"):
        ids=ids[:-1]
    return ids

def bound_ids(sub,f,r,arm,lag,ai,pr,suffix):
    seq=turns(f,r,arm,lag,suffix);h=messages(seq)
    q,a=CFG["anchors"][ai]
    prompt=sub.prompt(h,q)
    complete=chat_prefix(sub,h+messages([(q,a)]))
    assert complete[:len(prompt)]==prompt
    correct=complete[len(prompt):]
    end=correct.index(sub.end);canon=correct[:end+1]
    assert canon[-1]==sub.end
    qoff=len(chat_prefix(sub,h))
    return h,prompt,complete,canon,qoff
