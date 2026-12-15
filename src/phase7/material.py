"""Outcome-blind roster, local source cards, independently authored rewrites and provenance."""
import re
import zipfile
from pathlib import Path
from phase6 import material as previous
from phase4.common import CFG as ASSAY
from .common import *

WORDNET_SHA="cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"


def norm(s):
    return " ".join(re.findall("[a-z0-9]+",s.lower()))


def historic_topics():
    seen=set()
    for ph in (4,5,6):
        for f in read(ROOT/f"data/phase{ph}/families.json"):
            seen.update(norm(s) for s in (f["topics"] if ph>=5 else [d["topic"] for d in f["domains"]]))
    for f in read(ROOT/"results/ada_associations_v3/family_registry.json"):
        seen.add(norm(f["topic"]))
    for f in read(ROOT/"results/ada_associations_v2/materials.json"):
        seen.add(norm(f["setting"]))
    for file in ("materials","screened_materials"):
        for f in read(ROOT/("results/ada_associations_v1/"+file+".json")):
            seen.update(map(norm,f["topics"]))
    for file in ("topics","additional_topics","reserved_topics"):
        for line in (ROOT/("data/stimuli/"+file+".txt")).read_text().splitlines():
            if line and not line.startswith("#"):
                parts=line.split("|")
                seen.update(map(norm,[parts[0],parts[2]] if len(parts)>=4 else parts))
    return seen


def roster():
    wn=ROOT/".local/phase5/wordnet.zip"
    assert file_hash(wn)==WORDNET_SHA
    old=historic_topics()
    prior_tokens=set(w for s in old for w in s.split())
    tokens=[]
    for name,sha in ASSAY["source_hashes"].items():
        path=ROOT/".local/phase4/public_domain"/(name+".txt")
        assert file_hash(path)==sha
        tokens.extend(re.findall("[a-z]+",path.read_text().lower()))
    vocab={s:i for i,s in enumerate(sorted(set(tokens)))}
    counts=torch.bincount(tensor([vocab[s] for s in tokens],torch.long),minlength=len(vocab)+1)
    domains={5:"animal",6:"everyday artifact",13:"food",20:"plant"}
    forbidden=set(WORDS)|set("thing stuff type tendency special parts complex style study agent place material object point part whole one kind end cause field deal lot set way case matter interest project section surface common sex blood corpse death war gun rifle bomb drug poison murder disease injury weapon missile battle wound cancer burial".split())
    with zipfile.ZipFile(wn) as z:
        raw=z.read("wordnet/data.noun").decode("ascii").splitlines()
        first_sense={r[0]:r[-int(r[2])] for line in z.read("wordnet/index.noun").decode("ascii").splitlines() if line and not line[0].isspace() for r in [line.split()]}
        tagged={}
        for line in z.read("wordnet/cntlist.rev").decode().splitlines():
            syn,_,n=line.split()
            if "%1:" in syn:
                word=syn.split("%")[0]
                tagged.setdefault(word,int(n))
        (DATA/"WordNet-LICENSE.txt").parent.mkdir(parents=True,exist_ok=True)
        (DATA/"WordNet-LICENSE.txt").write_bytes(z.read("wordnet/LICENSE"))
    pool={k:[] for k in domains}
    allrows=[]
    for line in raw:
        if not line or not line[0].isdigit(): continue
        meta,gloss=line.split(" | ",1)
        fields=meta.split()
        cat=int(fields[1])
        if cat not in domains:continue
        lemma=fields[4]
        if first_sense.get(lemma)!=fields[0]:continue
        if not re.fullmatch("[a-z]{3,16}(?:_[a-z]{2,14})?",lemma):continue
        label=lemma.replace("_"," ")
        ws=label.split()
        if label in old or any(t in forbidden for t in ws) or (len(ws)==1 and label in prior_tokens):continue
        if any(v in (label+" "+gloss).lower() for v in ("explos","ammunition","munitions","firearm","pistol","rifle","gun","warfare","projectile","narcotic","pathogen","virus","bacteria","toxic","poison","slang","soldier","artillery","execution","thrown at","offensive","derogatory","obscene","sexual","a genus","a family of","armed forces","munition","military","weapon","infectious")):continue
        allrows.append((cat,label,fields[0],tagged.get(lemma,0),ws,gloss.split(";")[0]))
    # Text parsing is host-side. All ranking statistics and random selection use the Ada.
    tok_ids=tensor([[vocab.get(ws[0],len(vocab)),vocab.get(ws[-1],len(vocab))] for _,_,_,_,ws,_ in allrows],torch.long)
    attested=counts[tok_ids].double().log1p().amin(1)
    weight=1.8*tensor([len(r[4])==2 for r in allrows])+attested+1.2*tensor([r[3] for r in allrows]).log1p()+torch.rand(len(allrows),device=GPU,generator=rng(12))
    ordered=weight.argsort(descending=True).tolist()
    used=set()
    for j in ordered:
        cat,label,synset,_,ws,gloss=allrows[j]
        if len(pool[cat])>=152 or ws[-1] in used:continue
        pool[cat].append((label,synset,gloss))
        used.add(ws[-1])
    assert min(map(len,pool.values()))>=132,{k:len(v) for k,v in pool.items()}
    groups=[]
    gen=rng(134)
    for k,items in pool.items():
        take=torch.randperm(len(items),device=GPU,generator=gen)[:132].tolist()
        groups.append([(domains[k],*items[j]) for j in take])
    pairs=[]
    for turn in range(66):
        order=torch.randperm(len(groups),device=GPU,generator=gen).tolist()
        for i,j in enumerate(order):
            nxt=j if turn%6==0 else order[(i+1)%len(order)]
            pairs.append([groups[j].pop(),groups[nxt].pop()])
    perm=torch.randperm(len(pairs),device=GPU,generator=gen).tolist()
    fs=[]
    for index,j in enumerate(perm):
        pair=pairs[j]
        fs.append(dict(id=f"U{index:03}",index=index,split="pilot" if index<4 else "candidate",
            source=("nemo","small")[(index//2+index%2)%2],domains=[x[0] for x in pair],
            topics=[x[1] for x in pair],synsets=[x[2] for x in pair],senses=[x[3] for x in pair]))
    assert len(fs)==264 and len({x for f in fs for x in f["topics"]})==528
    put(DATA/"roster.json",fs)
    put(DATA/"topic_provenance.json",dict(wordnet=WORDNET_SHA,books=ASSAY["source_hashes"],
        historical_labels=len(old),topics=528,duplicate_topics=0,source="Princeton WordNet 3.0",
        design="Four concrete noun lexicographer classes, unique final lemma words. Four pilot families and 260 outcome-blind candidates in a fixed GPU random order. Final prefix length to be fixed by archived-data power calculations before evaluation."))
    print("Examples:",[f["topics"] for f in fs[:15]],flush=True)


def produce(args,device):
    # Reuse the frozen Phase 6 two-source and two-writer procedures, redirecting only their I/O.
    # This module has one lifetime per process under the physical lock.
    from unittest.mock import patch
    def source_inputs(path):
        result=read(path)
        if path==DATA/"roster.json" and args[0]=="cards":
            return [{**f,"topics":[word+" (here this means "+sense+")" for word,sense in zip(f["topics"],f["senses"])]} for f in result]
        return result
    with patch.multiple(previous,DATA=DATA,CACHE=CACHE/"concrete",read=source_inputs):
        if args==["assemble"]:
            previous.assemble()
        else:
            previous.produce(args[1],args[0]=="cards",device)


def run(args,device):
    if args==["roster"]:
        return roster()
    return produce(args,device)
