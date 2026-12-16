"""Outcome-blind matched quartets, shared bookends, token balance and stimulus fidelity."""
import itertools
import re
from copy import deepcopy
from transformers import AutoTokenizer
from unittest.mock import patch
from phase6 import material as authors
from phase6.common import INSTRUMENT
from phase7 import quality
from phase7.material import norm
from phase4.design import original
from .common import *

FACTS=[
 ("The first sheet is open on the desk.","The last line ends with a small dot."),
 ("The first card lies on a plain mat.","The last card has an unmarked back."),
 ("The display opens with a blank white margin.","A narrow border surrounds the last entry."),
 ("A small tab marks the opening page.","The final sheet rests flat on the table."),
 ("A folder holds the first description.","The final entry has a space below it."),
 ("An upright card starts the display.","The last card lies face up."),
 ("The opening note has a straight edge.","A pencil mark ends the final note."),
 ("The first slip is tucked in a sleeve.","The last slip fits inside the folder.")
]
def frames(model):
    sub=authors.Subject(model); prompts=[]
    for pair in FACTS:
        for fact in pair:
            prompts.append("Write one short natural English question and answer about this fact: "+fact+
                " Preserve the fact. Give only two lines, Q: and A:. Do not mention a conversation or an experiment.")
    raw=authors.decode(sub,prompts,64); rows=[]
    for j,(pr,item) in enumerate(zip(prompts,raw)):
        qa=authors.format_qa(item["text"])
        if not qa:qa=["What detail is visible on this sheet?",FACTS[j//2][j%2]]
        rows.append(dict(prompt=pr,response=item,qa=qa))
    put(DATA/("frame_"+model+".json"),rows)

def tokenizer(m):
    key=INSTRUMENT["models"][m][0]
    return AutoTokenizer.from_pretrained(ROOT/".local/models"/key,local_files_only=True)

def match():
    audit=read(DATA/"scope_audit.json");assert audit["verified_families"]==1160 and audit["families_sha256"]==file_hash(DATA/"families.json")
    fs=read(DATA/"families.json");frames_=[read(DATA/("frame_"+m+".json")) for m in MODELS]
    prior=set()
    from phase8.material import prior_labels
    for name in ("results/ada_associations_v1/materials.json","results/ada_associations_v1/screened_materials.json",
                 "results/ada_associations_v2/materials.json","results/ada_associations_v3/family_registry.json",
                 *[f"data/phase{n}/families.json" for n in (4,5,6,7,8)]):
        prior.update(quality.exchange_set(read(ROOT/name)))
    old_names=prior_labels()|{norm(t) for f in read(D8/"families.json") for t in f["topics"]}
    assert not {norm(t) for f in fs for t in f["topics"]}&old_names
    active={};duplicate=[];by_pool={};features=[]
    toks=[tokenizer(m) for m in MODELS]
    for f in fs:
        pool=f["pool"];by_pool.setdefault(pool,[]).append(f)
        for r in (0,1):
            for side in (0,1):
                # The same two framing exchanges occur in both schedules and all eight candidate families.
                f["versions"][r][side][2]={"qa":frames_[r][2*(pool%len(FACTS))+side]["qa"],
                                            "writer":MODELS[r],"shared_bookend":True,"format_fallback":False}
            for side in (0,1):
                for turn in f["versions"][r][side][:2]:
                    key=norm(turn["qa"][0])+" | "+norm(turn["qa"][1])
                    if key in prior or key in active and active[key]!=f["id"]:
                        duplicate.append([f["id"],active.get(key,"historical"),key])
                    active[key]=f["id"]
        row=[];wordsets=[]
        for r in (0,1):
            qa=original(f,r); parts=[" ".join(x) for x in qa]; text=" ".join(parts)
            row.extend([sum(len(tok.encode(v,add_special_tokens=False)) for v in parts) for tok in toks])
            words=set(re.findall(r"[a-z]+",text.lower()))
            row.extend([len(words),len(words&set(WORDS)),len(set(f["topics"][0].split())&words),len(set(f["topics"][1].split())&words)])
            wordsets.append(words)
        row.append(len(wordsets[0]&wordsets[1])/max(1,len(wordsets[0]|wordsets[1])))
        features.append(row)
    # Repeated individual exchanges are reported, never used as outcome exclusions.
    # An exact family or ordered pair of topic senses must be new.
    canonical=[digest([[turn["qa"] for side in v for turn in side] for v in f["versions"]]) for f in fs]
    assert len(set(canonical))==len(fs)
    arr=tensor(features); std=arr[8:].std(0).clamp_min(.5)
    halves=[[0,*q] for q in itertools.combinations(range(1,8),3)]
    first=tensor(halves,torch.long);second=tensor([[j for j in range(8) if j not in h] for h in halves],torch.long)
    matched=[]; balance={}
    for k,pool in by_pool.items():
        x=arr[[f["index"] for f in pool]]/std
        left=x[first];right=x[second]
        cost=left.var(1,correction=0).mean(1)+right.var(1,correction=0).mean(1)
        winner=int(cost.argmin())
        balance[k]=dict(min=float(cost[winner]),average_possible=float(cost.mean()),partition=winner,
                        chosen_token_ranges=[(arr[[pool[t]["index"] for t in group]].amax(0)-arr[[pool[t]["index"] for t in group]].amin(0))[[0,1,6,7]].tolist() for group in (first[winner].tolist(),second[winner].tolist())])
        for j,group in enumerate([first[winner].tolist(),second[winner].tolist()]):
            for pos,t in enumerate(group):
                f=pool[t];f.update(block=2*k+j,position=pos,matching_features=features[f["index"]]);matched.append(f)
    put(DATA/"matched.json",matched)
    put(OUT/"materials.json",dict(scope_sha256=file_hash(DATA/"scope_audit.json"),families=len(fs),previous_exact_exchange_count=len(prior),unique_nonframe_exchanges=len(active),
        repeated_nonframe_exchanges=duplicate,transcription_count=sum(t["format_fallback"] for f in fs for v in f["versions"] for side in v for t in side),
        immutable_family_hashes_unique=True,feature_scale=std.tolist(),balance=balance,
        construction="Groups share both literal bookends within wording, eight neutral exchanges, factual anchor, source and rewrite procedures, and both WordNet categories. Exact token counts and direct lexical exposure enter the outcome-blind minimum-variance partition, with 35 possible splits per eight families."))
    candidates=[f for f in matched if f["split"]=="candidate"];blocks=sorted({f["block"] for f in candidates})
    full_blocks=[blocks[j] for j in torch.linspace(0,len(blocks)-1,48,device=GPU).round().long().tolist()]
    full=[f["id"] for f in candidates if f["block"] in full_blocks]
    # Distinct blocks for the smaller manipulation panel; 16 complete groups for alternate vocabulary.
    extra=[f["id"] for f in candidates if f["block"] in full_blocks[::3]]
    manip=[f["id"] for f in candidates if f["block"] in full_blocks[::2] and f["position"]==0]
    design=dict(assigned=[f["id"] for f in candidates],full=full,full_blocks=full_blocks,
                alternate=extra,originalends=extra,intervention=manip,alt_fit=extra[::8]+extra[1::8]+extra[2::8]+extra[3::8],
                pilot=[f["id"] for f in matched if f["split"]=="pilot"])
    assert (len(full),len(extra),len(manip),len(set(design["alt_fit"])))==(192,64,24,32)
    put(OUT/"design.json",design)
    print("Matched",len(candidates),"full",len(full),"repeated active exchanges",len(duplicate),flush=True)

def run(args,device):
    if args[0]=="frames":return frames(args[1])
    if args==["match"]:return match()
    m,=args
    base_judge=quality.Judge
    class FrameAwareJudge(base_judge):
        def vote(self,rows,role):
            extra=[]
            for writer in MODELS:
                for j,v in enumerate(read(DATA/("frame_"+writer+".json"))):
                    extra.append(dict(key=f"frame/{writer}/{j}",question=quality.fidelity(FACTS[j//2][j%2]," ".join(v["qa"]))))
            return super().vote(rows+extra,role)
    with patch.multiple(quality,DATA=DATA,OUT=OUT,Judge=FrameAwareJudge,rows_csv=lambda key,rows:table(key.removesuffix(".csv"),rows)):
        quality.screen(read(DATA/"families.json"),m,device)
