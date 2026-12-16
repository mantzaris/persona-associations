"""Validate visible biological referents using WordNet ancestry before measurement."""
from functools import lru_cache
from zipfile import ZipFile
from unittest.mock import patch
import re
from phase6 import material as authors
from .common import *

MICRO=re.compile(r"microscop|micro[- ]?organism|unicellular|single[- ]celled|bacill|bacter|protozo|protoctis|mycobacter|spiroch|amoeb|flagellate|fungus|fungi|virus|pathogen|infectious",re.I)
def candidates():
    with ZipFile(ROOT/".local/phase5/wordnet.zip") as z:
        ancestry={};roots={}
        for line in z.read("wordnet/data.noun").decode("ascii").splitlines():
            if not line or not line[0].isdigit():continue
            fields=line.split(" | ",1)[0].split();n=int(fields[3],16);j=4+2*n;k=int(fields[j])
            ancestry[fields[0]]=[fields[a+1] for a in range(j+1,j+1+4*k,4) if fields[a] in ("@","@i")]
        for line in z.read("wordnet/index.noun").decode("ascii").splitlines():
            if line and not line[0].isspace():
                fields=line.split();roots[fields[0]]=fields[-int(fields[2])]
    positive={"animal":["vertebrate","arthropod","mollusk","echinoderm","annelid","cnidarian","sponge"],
              "plant":["vascular_plant","bryophyte"]}
    allowed={name:{roots[w] for w in words} for name,words in positive.items()}
    @lru_cache(maxsize=None)
    def member(syn,cat):return syn in allowed[cat] or any(member(v,cat) for v in ancestry.get(syn,()))
    def visible(cat,syn,word,gloss):
        return cat not in allowed or (not MICRO.search(word+" "+gloss) and member(syn,cat))
    return visible

def clean(roster,groups):
    visible=candidates();used={key for f in roster for key in f["topics"]};syns={s for f in roster for s in f["synsets"]}
    names={5:"animal",6:"artifact",13:"food",20:"plant"}
    choices={names[k]:iter([row for row in v if row[1] not in used and row[2] not in syns and visible(names[k],row[2],row[1],row[3])]) for k,v in groups.items()}
    replacements=[]
    for f in roster:
        for j,cat in enumerate(f["domains"]):
            old=f["synsets"][j]
            if visible(cat,old,f["topics"][j],f["senses"][j]):continue
            replacement=next(row for row in choices[cat] if row[1] not in used and row[2] not in syns)
            _,word,syn,gloss,_=replacement;used.add(word);syns.add(syn)
            f["topics"][j]=word;f["synsets"][j]=syn;f["senses"][j]=gloss
            replacements.append(dict(family=f["id"],side=j,category=cat,original_synset=old,new_synset=syn,new_topic=word))
    assert all(visible(c,s,w,g) for f in roster for c,s,w,g in zip(f["domains"],f["synsets"],f["topics"],f["senses"]))
    put(DATA/"roster_replacements.json",dict(replacements=replacements,
        reason="Final outcome-blind scope audit replaced first senses outside registered macroscopic scene categories. Each replacement uses an unused eligible sense from the same fixed pool. All assignments and sample sizes are preserved."))
    return roster

def redo(who,source,device):
    fs=read(DATA/"roster.json");change={r["family"] for r in read(DATA/"roster_replacements.json")["replacements"]}
    folder=CACHE/"scope_material";folder.mkdir(parents=True,exist_ok=True)
    selected=[f for f in fs if f["id"] in change]
    put(folder/"roster.json",selected)
    def inputs(p):
        value=read(p)
        if source and p==folder/"roster.json":return [{**f,"topics":[w+" (here this means "+h+")" for w,h in zip(f["topics"],f["senses"])]} for f in value]
        return value
    with patch.multiple(authors,DATA=folder,CACHE=CACHE/"scope_batches",read=inputs):
        authors.produce(who,source,device)
    name=("cards_" if source else "writer_")+who+".json";bank=read(DATA/name)
    def key(r):return r["family"],r["side"],r["card"]
    new={key(r):r for r in read(folder/name)["rows"]}
    assert new and all(k[0] in change for k in new)
    bank["rows"]=[new.get(key(r),r) for r in bank["rows"]]
    assert {key(r) for r in bank["rows"] if r["family"] in change}==set(new)
    put(DATA/name,bank)

def verify():
    f=read(DATA/"families.json");roster=read(DATA/"roster.json");vis=candidates()
    assert len(f)==len(roster)==1160
    for v,r in zip(f,roster):
        assert all(v[k]==r[k] for k in ("id","topics","senses","synsets"))
        for k in (0,1):assert vis(v["domains"][k],v["synsets"][k],v["topics"][k],v["senses"][k])
    by={v["id"]:v for v in roster}
    for name in ("cards_nemo","cards_small","writer_qwen","writer_phi"):
        for r in read(DATA/(name+".json"))["rows"]:
            f0=by[r["family"]];k=r["side"]
            assert r["topic"]==f0["topics"][k]+" (here this means "+f0["senses"][k]+")"
    changes=read(DATA/"roster_replacements.json")["replacements"]
    put(DATA/"scope_audit.json",dict(verified_families=len(f),replaced_senses=len(changes),reauthored_families=len({r["family"] for r in changes}),
        families_sha256=file_hash(DATA/"families.json"),roster_sha256=file_hash(DATA/"roster.json"),
        definition="Animal and plant first senses pass a positive macroscopic WordNet ancestry check. The final two fact-author banks and both rewrite banks agree with the corrected roster. Revision preceded every confirmatory observation."))
    print("Verified scene topics",len(f),"replacements",len(changes),flush=True)
def run(args,device):
    if args==["verify"]:return verify()
    if args==["preview"]:
        v=candidates();fs=read(DATA/"roster.json")
        return print("Out-of-scope topic slots",sum(not v(c,s,w,g) for f in fs for c,s,w,g in zip(f["domains"],f["synsets"],f["topics"],f["senses"])),flush=True)
    return redo(args[1],args[0]=="cards",device)
