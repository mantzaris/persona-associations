"""Unrestricted ordinary responses with a matched exact-probability reference."""
from phase3.generation import sample
from .acquire import history,assay
from .inference import *


def run(args,device):
    mode,m=args
    design=read(OUT/"design.json")
    # First four fixed full-panel families; the query set is independent of any Phase 8 outcome.
    ids=design["full"][:4];ss,tt=partitions()[0]
    by={f["id"]:f for f in read(DATA/"families.json")}
    if mode=="collect":
        from .registration import check
        check();sub=assay.NetworkReader(m,"fp32")
        legal={tuple([*v,sub.end]):word for word in WORDS for v in sub.events(word)}
        for key in ids:
            path=OUT/"generated"/m/(key+".json")
            if path.exists():continue
            f=by[key];rows=[]
            for j in range(4):
                w,a=divmod(j,2);words=(ss,tt)[w][:4].tolist()
                turns,suffix,dialog,prefix,complete,canon,pos=history(sub,f,w,("AB","BA")[a],8)
                prompts=[sub.prompt(dialog,assay.PROMPT.format(WORDS[c])) for c in words]
                for rep in range(8):
                    seed=SEED+f["index"]*200+j*16+rep
                    for c,response in zip(words,sample(sub,prompts,1.,seed,limit=12)):
                        rows.append(dict(cell=j,cue=c,replicate=rep,response=response,named=legal.get(tuple(response["ids"]))))
            put(path,dict(model=m,family=key,rows=rows,device=device,precision="fp32",temperature=1,draws_per_cue=8,
                definition="Unrestricted stochastic decoding from the full native vocabulary. Named events match the four measured spellings and terminator exactly."))
    elif mode!="analyze":raise ValueError(mode)
    rates=[];out=[]
    for key in ids:
        p,_,_=read_measure(m,key,"core")
        rr=read(OUT/"generated"/m/(key+".json"))["rows"]
        observed=tensor([bool(v["named"]) for v in rr]);expected=torch.stack([p[v["cell"],v["cue"]].sum() for v in rr])
        selfhit=tensor([v["named"]==WORDS[v["cue"]] for v in rr])
        selfexp=torch.stack([p[v["cell"],v["cue"],v["cue"]] for v in rr])
        rates.append(torch.stack((observed.mean(),expected.mean(),selfhit.mean(),selfexp.mean())))
        out.append(dict(family=key,draws=len(rr),named=int(observed.sum()),exact_mass=float(expected.mean()),
            generated_self=int(selfhit.sum()),exact_self=float(selfexp.mean())))
    r=torch.stack(rates)
    put(OUT/("generated_"+m+".json"),dict(device=device,model=m,families=out,
        named_difference=interval(r[:,0]-r[:,1],867),self_difference=interval(r[:,2]-r[:,3],868),
        limitation="Four assigned families per checkpoint and four cues per wording; intervals describe these four independent units."))
