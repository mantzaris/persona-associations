"""Probability of complete registered spellings followed by the assistant turn end."""
import json
import time
from pathlib import Path
import torch
from transformers import DynamicCache
from .experiment import load_unit,save_unit
from .graphs import rank_corr
from .io import ROOT,atomic_json,digest,file_hash
from .model import association_prompt
from .populations import alternate,LABELS
from .stimuli import panel

GPU="cuda:0"


def measure_words(reader,history,words,quartets_only=False):
    """Replay two cue prefixes together. Right padding of each spelling follows all real word tokens."""
    forms=[[reader.tok.encode(s,add_special_tokens=False) for s in (w,w.title()," "+w," "+w.title())] for w in words]
    if len({tuple(s) for group in forms for s in group})!=len(words)*4:
        raise ValueError("Word events overlap")
    logs=torch.full((len(words),len(words)),-torch.inf,device=GPU,dtype=torch.double)
    partner=( (1,3),(0,2),(3,1),(2,0) )
    cue_width=8 if quartets_only else 2
    for i in range(0,len(words),cue_width):
        cues=list(range(i,min(i+cue_width,len(words))))
        prompts=[reader.probe(history,association_prompt(words[c])) for c in cues]
        scores,_,cache,mask=reader.forward(prompts,use_cache=True)
        start=scores.double().log_softmax(-1)
        candidates=[([4*(c//4)+k for k in partner[c%4]] if quartets_only else list(range(len(words)))) for c in cues]
        paths=[(k,c,j,s) for k,(c,js) in enumerate(zip(cues,candidates)) for j in js for s in forms[j]]
        maxlen=max(len(s) for *_,s in paths)
        # Process bounded batches to keep 15% VRAM headroom including vocabulary projection.
        for b in range(0,len(paths),128):
            part=paths[b:b+128]
            which=torch.tensor([k for k,*_ in part],device=GPU)
            plen=torch.tensor([len(s) for *_,s in part],device=GPU)
            padded=torch.tensor([s+[reader.tok.pad_token_id]*(maxlen-len(s)) for *_,s in part],device=GPU)
            selected_mask=mask.index_select(0,which)
            ar=torch.arange(maxlen,device=GPU)
            tail_mask=ar[None,:]<plen[:,None]
            attn=torch.cat([selected_mask,tail_mask.long()],1)
            positions=selected_mask.sum(1,keepdim=True)+ar
            branch=DynamicCache((k.index_select(0,which),v.index_select(0,which)) for k,v in cache.to_legacy_cache())
            out=reader.core(input_ids=padded,past_key_values=branch,attention_mask=attn,position_ids=positions,use_cache=True)
            hidden=out.last_hidden_state[tail_mask]
            targets=torch.cat([padded[:,1:],torch.full_like(padded[:,:1],reader.end)],1)
            targets.scatter_(1,(plen-1)[:,None],reader.end)
            targets=targets[tail_mask]
            step=[]
            for hs,ids in zip(hidden.split(48),targets.split(48)):
                logits=reader.net.lm_head(hs).float()
                step.append(logits.gather(1,ids[:,None]).squeeze(1)-torch.logsumexp(logits,1))
            terms=torch.zeros_like(padded,dtype=torch.double)
            terms[tail_mask]=torch.cat(step).double()
            sums=start[which,padded[:,0]]+terms.sum(1)
            # Chunks contain complete groups of four mutually exclusive spellings.
            qidx=torch.tensor([c for _,c,_,_ in part[::4]],device=GPU)
            jidx=torch.tensor([j for _,_,j,_ in part[::4]],device=GPU)
            logs[qidx,jidx]=torch.logsumexp(sums.reshape(-1,4),-1)
            reader.forward_tokens+=int(plen.sum())
    if not quartets_only and (not logs.isfinite().all() or (logs.exp().sum(-1)>1.00001).any()):
        raise ValueError("Invalid complete-word event probabilities")
    return logs


def word_q(reader,history,words):
    logs=measure_words(reader,history,words,True)
    from .graphs import quartet
    return float(quartet(logs).mean())


def check_words(reader):
    from .stimuli import roles
    hist=roles([("user","What is two plus three? Give only the digit."),("assistant","5")])
    words=panel("primary")[:4]
    scores=measure_words(reader,hist,words)
    checks=[]
    for i in (0,2):
        base=reader.probe(hist,association_prompt(words[i]))
        for j in (1,3):
            terms=[]
            for s in (words[j],words[j].title()," "+words[j]," "+words[j].title()):
                ids=reader.tok.encode(s,add_special_tokens=False)
                events=ids+[reader.end]
                total=torch.zeros((),device=GPU,dtype=torch.double)
                for k,t in enumerate(events):
                    lp=reader.forward([base+ids[:k]])[0][0].double().log_softmax(-1)
                    total+=lp[t]
                terms.append(total)
            direct=torch.stack(terms).logsumexp(0);checks.append(dict(cue=words[i],word=words[j],replay=float(direct),batched=float(scores[i,j]),abs_log_difference=float((scores[i,j]-direct).abs())))
    if max(x["abs_log_difference"] for x in checks)>1:
        raise RuntimeError(f"Complete-word replay discrepancy: {checks}")
    return checks


def forced_anchor(reader,unit,answer):
    token_ids=reader.tok.encode(answer,add_special_tokens=False)+[reader.end]
    prefix=[reader.format(unit["versions"][k]+[dict(role="user",content=unit["question"])],True) for k in LABELS]
    steps=[[] for _ in LABELS];js=[]
    for i,t in enumerate(token_ids):
        scores=reader.forward([p+token_ids[:i] for p in prefix])[0].double().log_softmax(-1)
        for j,v in enumerate(scores):
            top=v.topk(2);alt=top.values[1] if int(top.indices[0])==t else top.values[0]
            steps[j].append(dict(id=t,p=float(v[t].exp()),margin=float(v[t].exp()-alt.exp()),entropy=float(-(v.exp()*v).sum())))
        js.append({f"{x}-{y}":float(reader.log_js(scores[x],scores[y])) for x in range(4) for y in range(x+1,4)})
    return dict(steps=steps,js=js)


def run(out,size,training=False):
    from .model import Reader
    reader=Reader(size);started=time.perf_counter()
    audit=check_words(reader)
    bases=sorted(out.glob(f"index_*_{size}.json"))
    seconds=0.;count=0
    for f in bases:
        idx=json.loads(f.read_text())
        if training and idx["stage"] not in ("pilot","develop"):continue
        for name in idx["units"]:
            path=ROOT/idx["folder"]/(name+".pt")
            raw=load_unit(path)
            if raw is None:raise RuntimeError(f"Incomplete {path}")
            u=raw["unit"];words=panel(u["panel"])
            # Initial calibration needs the 7B development cases and a four-pair pilot across models.
            if u["arm"]!="ordinary" and u["arm"] not in ("reset","controlled","order_only","word_list","common_end","neutral"):continue
            for suffix,answer in [("supplied",u["answer"]),("natural",alternate(raw))]:
                if not answer:continue
                dest=path.with_name(path.stem+".words."+suffix+".pt")
                key=digest([raw["key"],file_hash(Path(__file__)),answer])
                if load_unit(dest,key,device="cpu") is not None:continue
                torch.cuda.synchronize();t=time.perf_counter();initial=reader.forward_tokens;torch.cuda.reset_peak_memory_stats()
                anchor_stats=forced_anchor(reader,u,answer) if suffix=="supplied" and raw["anchor"]["reason"]!="matched" else None
                logs=[];cache={}
                for k in LABELS:
                    m=u["versions"][k]+[dict(role="user",content=u["question"]),dict(role="assistant",content=answer)]
                    ck=digest(reader.format(m))
                    if ck not in cache:cache[ck]=measure_words(reader,m,words).float()
                    logs.append(cache[ck])
                torch.cuda.synchronize();elapsed=time.perf_counter()-t
                save_unit(dest,dict(logp=torch.stack(logs),anchor_stats=anchor_stats,key=key,seconds=elapsed,forward_tokens=reader.forward_tokens-initial,
                    allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20),key)
                count+=1;seconds+=elapsed
                if count%8==1:print(f"complete words {size} {name} {suffix}: {elapsed:.1f}s",flush=True)
    outname=out/f"word_receipt_{size}.json"
    hist=json.loads(outname.read_text()).get("sessions",[]) if outname.exists() else []
    hist.append(dict(units=count,seconds=time.perf_counter()-started,measured_seconds=seconds,forward_tokens=reader.forward_tokens))
    atomic_json(outname,dict(size=size,replay_checks=audit,sessions=hist,definition="Sum over four registered word spellings, each immediately followed by the assistant turn terminator."))
