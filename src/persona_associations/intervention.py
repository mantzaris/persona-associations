"""Conditional answer-token KV swaps with independent discovery and evaluation scenarios."""
from collections import defaultdict
import json
from pathlib import Path
import time

import torch
from transformers import DynamicCache

from .controls import repair
from .graphs import quartet
from .io import ROOT, atomic_json, digest, file_hash, write_rows
from .model import Reader
from .populations import LABELS
from .stimuli import BANK, KIND_PROMPTS, controlled_versions, panel, score_choice
from .wordnet import measure_words


class PatchReader(Reader):
    """Resume an immutable recipient prefix; use a fresh KV copy for every branch."""
    def __init__(self):
        super().__init__("7B")
        self.prefix=None
        self.entries=None

    def forward(self,rows,layers=(),use_cache=False,logits=True):
        if self.prefix is None:
            return super().forward(rows,layers,use_cache,logits)
        n=len(self.prefix)
        if any(r[:n]!=self.prefix or len(r)<=n for r in rows):
            raise ValueError("Patched probe does not extend its recipient's visible answer")
        tails=[r[n:] for r in rows]
        ids,mask=self._batch(tails)
        pos=n+(mask.cumsum(1)-1).clamp_min(0)
        attn=torch.cat([torch.ones((len(rows),n),dtype=mask.dtype,device=ids.device),mask],1)
        cache=DynamicCache((k.expand(len(rows),-1,-1,-1).clone(),v.expand(len(rows),-1,-1,-1).clone()) for k,v in self.entries)
        with self.capture(layers) as captured:
            out=self.core(input_ids=ids,attention_mask=attn,position_ids=pos,past_key_values=cache,use_cache=True)
        self.forward_tokens+=sum(map(len,tails))
        scores=self.net.lm_head(out.last_hidden_state[:,-1]).float() if logits else None
        return scores,captured,out.past_key_values if use_cache else None,attn


def make_histories(reader,entities,question,answer):
    unit=repair(reader.tok,dict(arm="controlled",id="causal",versions=controlled_versions(entities)))
    histories=[unit["versions"][k] for k in LABELS]
    completed,anchor=reader.anchor(histories,question,answer)
    if anchor["reason"]!="matched":return None,anchor["reason"]
    hosts=[]
    for h,m in zip(histories,completed):
        prefix=reader.format(h+[dict(role="user",content=question)],True)+reader.tok.encode(answer,add_special_tokens=False)
        if reader.format(m)[:len(prefix)]!=prefix:raise ValueError("Answer token offsets changed")
        _,_,cache,_=reader.forward([prefix],use_cache=True,logits=False)
        entries=cache.to_legacy_cache()
        if any(k.shape!=v.shape or k.shape[1]!=reader.net.config.num_key_value_heads or k.shape[-2]!=len(prefix) for k,v in entries):
            raise ValueError("Unexpected native key/value layout")
        hosts.append(dict(history=m,prefix=prefix,entries=entries,history_begin=len(reader.format([])),question_begin=len(reader.format(h))))
    if len({len(v["prefix"]) for v in hosts})!=1 or len({v["prefix"][-1] for v in hosts})!=1:
        raise ValueError("Misaligned causal hosts")
    return hosts,"matched"


def swap(host,donor,blocks,mode,seed):
    n=len(host["prefix"]);after=n-1
    pos=after
    if mode=="adjacent_prior_position":pos=after-1
    if mode=="seeded_random_earlier_position":
        width=host["question_begin"]-host["history_begin"]
        pos=host["history_begin"]+seed%width
    out=[]
    generator=torch.Generator(device="cuda:0").manual_seed(seed)
    for layer,(hk,hv) in enumerate(host["entries"],1):
        if layer not in blocks or mode in ("no_edit","restricted"):
            out.append((hk,hv));continue
        pair=[]
        for j,(x,y) in enumerate(zip((hk,hv),donor["entries"][layer-1])):
            if mode=="keys" and j==1 or mode=="values" and j==0:
                pair.append(x);continue
            value=x.clone()
            source=y[:,:,pos,:]
            if mode=="norm_matched_noise":
                base=x[:,:,pos,:].float();delta=source.float()-base
                noise=torch.randn(delta.shape,device=base.device,generator=generator)
                source=(base+noise*(delta.norm()/noise.norm().clamp_min(1e-12))).to(x.dtype)
            value[:,:,pos,:]=source
            if not torch.equal(value[:,:,:pos],x[:,:,:pos]) or not torch.equal(value[:,:,pos+1:],x[:,:,pos+1:]):
                raise RuntimeError("Patch escaped its registered position")
            pair.append(value)
        out.append(tuple(pair))
    return tuple(out),pos


def outcomes(reader,m,items,split,quartets,facts):
    logs=measure_words(reader,m,panel("primary"),True)
    q=float(quartet(logs)[quartets].mean())
    queries=[];partners=[]
    for c,k,e in items:
        for a,b in ((k,e),(e,k)):
            queries.append(reader.probe(m,KIND_PROMPTS[split].format(cue=c,a=a,b=b)))
            partners.append((k,e))
    decisions=[]
    for i in range(0,len(queries),16):
        generated=reader.decode(queries[i:i+16],reader.cfg["choice_limit"])[0]
        for response,(k,e) in zip(generated,partners[i:i+16]):
            decisions.append(score_choice(response["text"],k,e,response["terminated"]))
    replies=reader.decode([reader.probe(m,q0) for q0,_ in facts],reader.cfg["choice_limit"])[0]
    accuracy=[int(v["terminated"] and v["text"] in ({ans,ans+"."} if ans in ("Yes","No") else {ans})) for v,(_,ans) in zip(replies,facts)]
    return dict(Q=q,Y=sum(decisions)/len(decisions),choices=decisions,factual=sum(accuracy)/len(accuracy))


def measure_family(reader,folder,config,lock,split,name,entities,windows,modes):
    reader.prefix=reader.entries=None
    question,answer=BANK["anchors"][split][0]
    hosts,reason=make_histories(reader,entities,question,answer)
    if hosts is None:return [],dict(scenario=name,split=split,status=reason)
    items=[BANK["choices"][split][i] for i in lock["items"][split]];measured=[]
    for block_set in windows:
        window="-".join(map(str,block_set))
        for i,h in enumerate(hosts):
            opposite=(i+2)%4
            for mode in modes:
                donor_index=i if mode in ("no_edit","self","direct","restricted") else (i^1 if mode=="same_condition_other_pass" else opposite)
                donor=hosts[donor_index];seed=int(digest([name,i,window])[:8],16)
                tag=digest([name,i,mode,("" if mode in ("direct","no_edit","restricted") else window),h["prefix"],donor["prefix"]])
                path=folder/(tag+".json")
                if path.exists():row=json.loads(path.read_text())
                else:
                    reader.prefix=reader.entries=None;hook=None
                    pos=len(h["prefix"])-1
                    if mode!="direct":
                        reader.entries,pos=swap(h,donor,block_set,mode,seed)
                        reader.prefix=h["prefix"]
                    if mode in ("restricted","joint_restricted"):
                        # Restrict new queries' reads of earlier text. Absolute position_ids and cache positions stay unchanged.
                        def restrict(module,args,kwargs):
                            copied=kwargs["attention_mask"].clone()
                            copied[:,h["history_begin"]:h["question_begin"]]=0
                            kwargs=dict(kwargs,attention_mask=copied)
                            return args,kwargs
                        hook=reader.core.register_forward_pre_hook(restrict,with_kwargs=True)
                    try:values=outcomes(reader,h["history"],items,split,lock["quartets"]["primary"],config["factual_probes"])
                    finally:
                        if hook is not None:hook.remove()
                        reader.prefix=reader.entries=None
                    row=dict(split=split,scenario=name,window=window,recipient=LABELS[i],donor=LABELS[donor_index],mode=mode,position=pos,
                        recipient_token=h["prefix"][pos],donor_token=donor["prefix"][pos],prefix_tokens=len(h["prefix"]),**values)
                    atomic_json(path,row)
                measured.append(dict(row,window=window))
    return measured,dict(split=split,scenario=name,status="matched")


def signed_shifts(data):
    base={(r["scenario"],r["window"],r["recipient"]):r for r in data if r["mode"]=="no_edit"}
    groups=defaultdict(list)
    for row in data:
        k=(row["scenario"],row["window"],row["recipient"])
        if k not in base:continue
        direction=1 if row["recipient"].startswith("B") else -1
        for field in ("Y","Q","factual"):
            v=(row[field]-base[k][field])*(direction if field!="factual" else 1)
            groups[row["scenario"],row["window"],row["mode"],field,row["recipient"][0]].append(v)
            groups[row["scenario"],row["window"],row["mode"],field,"both"].append(v)
    return {k:sum(vals)/len(vals) for k,vals in groups.items()}


def summaries(data,control_modes):
    from .analysis import ci
    shifts=signed_shifts(data); families=sorted({r["scenario"] for r in data});result=[]
    for window in sorted({r["window"] for r in data}):
        for mode in sorted({r["mode"] for r in data}):
            comparisons=["no_edit"]
            if mode=="joint":comparisons+=control_modes
            if mode=="joint_restricted":comparisons+=["restricted"]
            for reference in dict.fromkeys(comparisons):
                for kind in ("Y","Q","factual"):
                    for side in ("A","B","both"):
                        deltas=[]
                        for family in families:
                            a=(family,window,mode,kind,side);b=(family,window,reference,kind,side)
                            if a in shifts and b in shifts:deltas.append(shifts[a]-shifts[b])
                        mean,lo,hi=ci(deltas)
                        result.append(dict(window=window,mode=mode,reference=reference,outcome=kind,recipient=side,
                            scenarios=len(deltas),estimate=mean,low=lo,high=hi))
    return result


def run(out,device):
    start=time.perf_counter()
    lock=json.loads((out/"protocol.json").read_text());config_path=ROOT/"configs/causal.json"
    if file_hash(config_path)!=lock["files"]["causal.json"]:raise RuntimeError("Causal budget differs from registration")
    gate=json.loads((out/"intervention_gate.json").read_text())
    if not gate["eligible"]:raise RuntimeError("Controlled direction prerequisite failed")
    cfg=json.loads(config_path.read_text());reader=PatchReader()
    folder=ROOT/".local/causal"/digest([lock["digest"],file_hash(Path(__file__))])
    folder.mkdir(parents=True,exist_ok=True)
    windows=cfg["candidate_blocks_one_based"]
    def finish(stage,reason):
        gate.update(stage=stage,causal_reason=reason);atomic_json(out/"intervention_gate.json",gate)
        atomic_json(out/"intervention_receipt.json",dict(stage=stage,reason=reason,seconds=time.perf_counter()-start,
            peak_mib=torch.cuda.max_memory_allocated()/2**20,forward_tokens=reader.forward_tokens,
            implementation=file_hash(Path(__file__)),budget=file_hash(config_path)))
    calibration=[];status=[]
    for split,name,*entities in BANK["scenarios"]:
        if name in cfg["discovery"]:
            records,ok=measure_family(reader,folder,cfg,lock,"develop",name,entities,windows,["direct","no_edit","self","joint"])
            calibration+=records;status.append(ok)
    scores=defaultdict(dict)
    for r in calibration:scores[r["scenario"],r["window"],r["recipient"]][r["mode"]]=r
    self_exact=all(case["self"]["choices"]==case["no_edit"]["choices"] and case["self"]["Q"]==case["no_edit"]["Q"] and
        case["self"]["factual"]==case["no_edit"]["factual"] for case in scores.values())
    trials=[a==b for case in scores.values() for a,b in zip(case["direct"]["choices"],case["no_edit"]["choices"])]
    differences=[abs(case["direct"]["Q"]-case["no_edit"]["Q"]) for case in scores.values()]
    frac=sum(trials)/len(trials) if trials else 0.;gap=sum(differences)/len(differences) if differences else None
    calibration_ok=self_exact and frac>=.95 and gap is not None and gap<=.05 and sum(r["status"]=="matched" for r in status)>=2
    choices=[]
    for candidate in windows:
        w="-".join(map(str,candidate));shifts=signed_shifts([r for r in calibration if r["window"]==w])
        mean=lambda kind:[v for (_,_,mode,k,side),v in shifts.items() if mode=="joint" and k==kind and side=="both"]
        y,q=mean("Y"),mean("Q")
        if y:choices.append((sum(y)/len(y),sum(q)/len(q),-candidate[0],candidate))
    selected=max(choices)[-1] if calibration_ok and choices else None
    atomic_json(out/"causal_discovery.json",dict(status=status,cache_scores_agree=frac,self_exact=self_exact,mean_Q_discrepancy=gap,
            raw_discovery_choices=len(trials),selected_blocks=selected,candidates=choices,collateral_margin=cfg["collateral_accuracy_margin"]))
    if selected is None:
        finish("skipped after discovery","The registered discovery cache-equivalence or scenario-matching requirement failed.");return
    eval_data=[];attempted=[];controls=[c for c in cfg["controls"] if c!="no_edit"]
    for name,*entities in cfg["evaluation"]:
        rows,ok=measure_family(reader,folder,cfg,lock,"evaluate",name,entities,[selected],["joint"]+cfg["controls"])
        eval_data+=rows;attempted.append(ok)
    write_rows(out/"causal_retention.csv",attempted)
    if len({r["scenario"] for r in eval_data})<2:
        finish("inconclusive","Fewer than two unseen families had a matched causal host.");return
    contrasts=summaries(eval_data,controls)
    comparisons=[r for r in contrasts if r["mode"]=="joint" and r["outcome"] in ("Y","Q") and
        (r["reference"]=="no_edit" and r["recipient"] in ("A","B") or r["reference"] in controls and r["recipient"]=="both")]
    fact=next(r for r in contrasts if r["mode"]=="joint" and r["reference"]=="no_edit" and r["outcome"]=="factual" and r["recipient"]=="both")
    selective=all(r["low"] is not None and r["low"]>0 for r in comparisons) and fact["low"] is not None and fact["low"]>=-cfg["collateral_accuracy_margin"]
    if selective:
        for name,*entities in cfg["evaluation"]:
            rows,_=measure_family(reader,folder,cfg,lock,"evaluate",name,entities,[selected],["keys","values","restricted","joint_restricted"])
            eval_data+=rows
        contrasts=summaries(eval_data,controls)
        from .analysis import ci
        s=signed_shifts(eval_data);w="-".join(map(str,selected));interactions=[]
        for field in ("Y","Q","factual"):
            vals=[]
            for fam in sorted({r["scenario"] for r in eval_data}):
                vals.append(s[fam,w,"joint",field,"both"]-s[fam,w,"keys",field,"both"]-s[fam,w,"values",field,"both"])
            m,lo,hi=ci(vals)
            interactions.append(dict(outcome=field,scenarios=len(vals),joint_minus_key_minus_value=m,low=lo,high=hi))
        write_rows(out/"causal_interaction.csv",interactions)
    write_rows(out/"interventions.csv",[{k:v for k,v in r.items() if k!="choices"} for r in eval_data])
    write_rows(out/"causal_contrasts.csv",contrasts)
    finish("selective transfer" if selective else "no selective transfer",
        "Bidirectional shifts, paired sham contrasts and collateral accuracy meet their prespecified margins." if selective
        else "At least one directional, sham or collateral bound failed its prespecified margin.")
