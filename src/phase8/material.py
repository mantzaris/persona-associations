"""Construct outcome-blind, nuisance-balanced blocks of four independent topic families."""
import re
import zipfile
from unittest.mock import patch

from phase6 import material as authors
from phase7 import material as prior
from phase7.quality import exchange_set
from .common import *

GROUPS = {5:"animal",6:"artifact",13:"food",20:"plant"}
# Ordinary natural-history and domestic referents. The actual conservative selection also
# checks the first-sense gloss and only admits household artifact hypernym descendants.
HOUSEHOLD = {"clothing","furniture","kitchen_utensil","musical_instrument","container",
             "fabric","building","vessel","footwear","jewelry","sports_equipment","toy","hand_tool"}
EXCLUDE = re.compile(r"weapon|ammunition|explos|munition|rifle|pistol|gun\b|militar|missile|"
                     r"projectile|artillery|warfare|warship|poison|pathogen|virus|bacteri|toxic|"
                     r"narcotic|infectio|drug\b|obsolete term|derogatory|offensive|sexual|"
                     r"battle|bomb|firearm|mort(ar|uary)|slaughter|torture|radioactive|gas mask|"
                     r"shooting|combat|venom|parasit|cartridge|predatory raid|discharge a shell",re.I)

def prior_labels():
    return prior.historic_topics() | {prior.norm(t) for f in read(D7/"families.json") for t in f["topics"]}

def candidate_groups():
    path=ROOT/".local/phase5/wordnet.zip"
    assert file_hash(path)==prior.WORDNET_SHA
    with zipfile.ZipFile(path) as z:
        raw=z.read("wordnet/data.noun").decode("ascii").splitlines()
        first={r[0]:r[-int(r[2])] for line in z.read("wordnet/index.noun").decode("ascii").splitlines()
               if line and not line[0].isspace() for r in [line.split()]}
        cnt={}
        for line in z.read("wordnet/cntlist.rev").decode().splitlines():
            sense,_,n=line.split()
            if "%1:" in sense:
                cnt.setdefault(sense.split("%")[0],int(n))
        (DATA/"WordNet-LICENSE.txt").parent.mkdir(exist_ok=True,parents=True)
        (DATA/"WordNet-LICENSE.txt").write_bytes(z.read("wordnet/LICENSE"))
    used=prior_labels() | set(WORDS)
    forbidden_syn={s for f in read(D7/"roster.json") for s in f["synsets"]}
    rows=[];parents={}
    for line in raw:
        if not line or not line[0].isdigit(): continue
        meta,gloss=line.split(" | ",1); fields=meta.split()
        syn=fields[0];wc=int(fields[3],16); pos=4+wc*2; nref=int(fields[pos])
        parents[syn]=[fields[i+1] for i in range(pos+1,pos+1+4*nref,4) if fields[i] in ("@","@i")]
        key=fields[4];group=int(fields[1]);word=key.replace("_"," ")
        if group not in GROUPS or first.get(key)!=syn or syn in forbidden_syn or word in used: continue
        if not re.fullmatch(r"[a-z]{3,15}(?:_[a-z]{2,16})?",key) or EXCLUDE.search(word+" "+gloss): continue
        if any(w in WORDS for w in word.split()) or re.search(r"\b(genus|family of|order of)\b",gloss): continue
        rows.append((group,word,syn,gloss.split(";")[0],cnt.get(key,0)))
    roots={first[w] for w in HOUSEHOLD if w in first}
    @lru_cache(maxsize=None)
    def household(syn):
        return syn in roots or any(household(g) for g in parents.get(syn,[]))
    rows=[row for row in rows if row[0]!=6 or household(row[2])]
    groups={}
    for group in GROUPS:
        choices=[r for r in rows if r[0]==group]
        weights=tensor([min(8,r[4]) for r in choices]).log1p()+.6*tensor([" " in r[1] for r in choices])
        weights+=1.8*torch.rand(len(weights),device=GPU,generator=rng(801+group))
        groups[group]=[choices[j] for j in weights.argsort(descending=True,stable=True).tolist()]
    return groups

def roster():
    groups=candidate_groups()
    gen=rng(645)
    classes=list(GROUPS)
    domain_pairs=[(a,b) for a in classes for b in classes]*7
    # Each shuffled cycle of sixteen contains every ordered category pairing once.
    domain_pairs=sum([[domain_pairs[j] for j in torch.randperm(16,device=GPU,generator=gen).tolist()] for _ in range(7)],[])
    codes=sum([torch.randperm(32,device=GPU,generator=gen).tolist() for _ in range(3)],[])
    conditions=[3,28]+codes
    need={k:4*sum(pair.count(k) for pair in domain_pairs[:len(conditions)]) for k in groups}
    for k,values in groups.items():
        assert len(values)>=need[k],(k,len(values),need[k])
        pool=values[:need[k]]
        groups[k]=[pool[i] for i in torch.randperm(len(pool),device=GPU,generator=gen).tolist()]
    fs=[]
    for b,(code,(left,right)) in enumerate(zip(conditions,domain_pairs)):
        for j in range(4):
            i=len(fs); pair=[groups[left].pop(),groups[right].pop()]
            fs.append(dict(id=f"V{i:03}",index=i,block=b,position=j,split="pilot" if b<2 else "candidate",
                anchor=(code//2)%2,bookend=code%2,suffix=code//8,source=("nemo","small")[(code//4)%2],
                domains=[GROUPS[r[0]] for r in pair],topics=[r[1] for r in pair],synsets=[r[2] for r in pair],senses=[r[3] for r in pair]))
    words=[w for f in fs for w in f["topics"]]
    assert len(fs)==392 and len(set(words))==len(words) and not set(words)&prior_labels()
    put(DATA/"roster.json",fs)
    put(DATA/"roster_provenance.json",dict(families=len(fs),pilot=8,maximum_assigned=384,
        source="WordNet 3.0 first-sense concrete nouns, household artifact restriction",sha256=prior.WORDNET_SHA,
        previous_exact_labels=len(prior_labels()),novel_labels=len(words),possible_nuisance_cells=32,
        assignment="Matched quartets share source author, factual anchor, opening/closing order, eight-exchange suffix and both topic categories. Each 128-family candidate cycle spans the full 2 by 2 by 2 by 4 nuisance factorial."))
    print("Unique new labels",len(words),"examples",[f["topics"] for f in fs[:8]],flush=True)

def produce(args,device):
    def inputs(path):
        data=read(path)
        if path==DATA/"roster.json" and args[0]=="cards":
            return [{**f,"topics":[w+" (here this means "+g+")" for w,g in zip(f["topics"],f["senses"])]} for f in data]
        return data
    with patch.multiple(authors,DATA=DATA,CACHE=CACHE,read=inputs):
        if args==["assemble"]:
            authors.assemble()
            if (DATA/"rewritten_overlap.json").exists():
                entry=read(DATA/"rewritten_overlap.json")
                fs=read(DATA/"families.json")
                target=next(f for f in fs if f["id"]==entry["family"])
                target["versions"][entry["wording"]][entry["side"]][entry["card"]]["qa"]=entry["replacement"]
                put(DATA/"families.json",fs)
            return
        authors.produce(args[1],args[0]=="cards",device)

def audit():
    old=set()
    for name in ("results/ada_associations_v1/materials.json","results/ada_associations_v1/screened_materials.json",
                 "results/ada_associations_v2/materials.json","results/ada_associations_v3/family_registry.json",
                 "data/phase4/families.json","data/phase5/families.json","data/phase6/families.json","data/phase7/families.json"):
        old.update(exchange_set(read(ROOT/name)))
    fs=read(DATA/"families.json"); seen={}; repeats=[];transcriptions=[]
    for f in fs:
        for v in f["versions"]:
            for side in v:
                for q in side:
                    if q["format_fallback"]: transcriptions.append(f["id"])
        turns=list(exchange_set(f["versions"]))
        for turn in turns:
            if turn in old or (turn in seen and seen[turn]!=f["id"]):
                repeats.append([f["id"],seen.get(turn,"earlier phase"),turn])
            seen[turn]=f["id"]
    put(OUT/"materials.json",dict(families=len(fs),earlier_exchanges=len(old),unique_new_exchanges=len(seen),
        prior_or_cross_family_exact_repetitions=repeats,mechanical_transcriptions=transcriptions,
        status="Outcome-blind construction and exact-text audit. Frozen families keep their original assignment."))
    print("Exact prior/cross-family exchange overlaps",len(repeats),"transcriptions",len(transcriptions),flush=True)

def run(args, device):
    if args==["repair"]:
        audit()
        duplicates=read(OUT/"materials.json")["prior_or_cross_family_exact_repetitions"]
        if not duplicates:return
        assert len(duplicates)==1
        family,who,match=duplicates[0]
        fs=read(DATA/"families.json");f=next(v for v in fs if v["id"]==family)
        r,s,k=next((r,s,k) for r,v in enumerate(f["versions"]) for s,arm in enumerate(v) for k,turn in enumerate(arm)
            if prior.norm(turn["qa"][0])+" | "+prior.norm(turn["qa"][1])==match)
        model=("qwen","phi")[r]
        item=next(v for v in read(DATA/("writer_"+model+".json"))["rows"] if v["family"]==family and (v["side"],v["card"])==(s,k))
        prompt="Write one short standalone Q: and A: exchange about the observation below. Ask specifically about a visible detail of the container. Preserve the fact. Use a fresh phrasing. Observation: "+item["observation"]
        response=authors.decode(authors.Subject(model),[prompt],80)[0]
        qa=authors.format_qa(response["text"])
        assert qa and prior.norm(qa[0])+" | "+prior.norm(qa[1])!=match
        put(DATA/"rewritten_overlap.json",dict(family=family,wording=r,side=s,card=k,earlier=match,writer=model,
            prompt=prompt,raw=response,replacement=qa,reason="One earlier exact exchange found in the pre-assay audit. Same author and unchanged source observation."))
        produce(["assemble"],device);audit()
        assert not read(OUT/"materials.json")["prior_or_cross_family_exact_repetitions"]
        return
    if args==["roster"]: return roster()
    if args==["audit"]: return audit()
    return produce(args,device)
