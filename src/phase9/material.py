"""New sense-separated topic families and independent local rewrites."""
import re
from unittest.mock import patch
from phase8 import material as v8
from phase6 import material as authors
from phase7 import quality
from .common import *

# The study uses visible everyday scenes, with plant/animal topics confined to
# macroscopic referents. The checked gloss disambiguates a word for both writers.
EXCLUDE=re.compile(r"microb|bacter|pathog|virus|viral|infect|disease|venom|poison|toxin|parasite|blood|antigen|euthana|anaerob|fungus|fungi|munition|gunpowder|breathes fire|dead bod|funeral|militar|combat|weapon|narcotic|intoxicat|explosive|offensive term|genitals|decaying|rifle|gunshot|cartridge|shell case|ammunition|machine gun",re.I)
def pools():
    used=v8.prior_labels() | {v8.prior.norm(t) for f in read(D8/"families.json") for t in f["topics"]}
    synsets={s for f in read(D8/"roster.json") for s in f["synsets"]}
    with patch.multiple(v8,DATA=DATA,prior_labels=lambda:used,rng=rng):
        groups=v8.candidate_groups()
    return {k:[row for row in group if row[2] not in synsets and not EXCLUDE.search(row[1]+" "+row[3])] for k,group in groups.items()}

def roster():
    groups=pools()
    n=read(OUT/"planning.json")["primary_families"]
    num=n//4
    gen=rng(115)
    keys=list(groups)
    # Each design cell has eight families (two quartets) with identical categorical
    # nuisance labels. A blinded tokenizer-based match splits each cell into two quartets.
    used={k:0 for k in keys}
    def draw(pair,kcount):
        for k in pair:used[k]+=kcount
    plan=[]
    order=[(i,j) for i in keys for j in keys]
    for cycle in range((num//2+15)//16):
        for j in torch.randperm(16,device=GPU,generator=gen).tolist():
            if len(plan)>=num//2:break
            possible=[p for p in order if all(used[k]+8*p.count(k)+8<=len(groups[k]) for k in keys)]
            target=order[j]
            if target not in possible:
                target=max(possible,key=lambda pair:min((len(groups[k])-used[k])/pair.count(k) for k in set(pair)))
            plan.append(target); draw(target,8)
    # Reserve two pilot quartets in categories with remaining unique terms.
    pilot=max(keys,key=lambda k:len(groups[k])-used[k])
    assert len(groups[pilot])-used[pilot]>=16
    request=[(pilot,pilot)]+plan
    codes=[]
    for _ in range((len(plan)+31)//32):
        codes.extend(torch.randperm(32,device=GPU,generator=gen).tolist())
    rows=[]; selected={k:iter(groups[k][:used[k]+(16 if k==pilot else 0)]) for k in keys}
    # Permute the frequency-ranked subset before assignment. Taxonomic near-neighbors
    # may occur, but no primary topic label or WordNet sense is reused.
    for k in keys:
        values=list(selected[k]); selected[k]=iter([values[i] for i in torch.randperm(len(values),device=GPU,generator=gen).tolist()])
    for pool,((a,b),code) in enumerate(zip(request,[3]+codes)):
        for j in range(8):
            i=len(rows); pair=[next(selected[k]) for k in (a,b)]
            rows.append(dict(id=f"W{i:04}",index=i,pool=pool,split="pilot" if pool==0 else "candidate",
                bookend=code%2,anchor=(code//2)%2,source=("nemo","small")[(code//4)%2],suffix=code//8,
                domains=[v8.GROUPS[k] for k in (a,b)],topics=[v[1] for v in pair],
                synsets=[v[2] for v in pair],senses=[v[3] for v in pair]))
    assert len(rows)==n+8 and len({t for f in rows for t in f["topics"]})==2*len(rows)
    from .scope import clean
    rows=clean(rows,groups)
    put(DATA/"roster.json",rows)
    print("Families",len(rows),"pool counts", {k:len(v) for k,v in groups.items()},used,flush=True)

def produce(args,device):
    def inputs(path):
        v=read(path)
        if path==DATA/"roster.json" and args[0]=="cards":
            return [{**f,"topics":[word+" (here this means "+gloss+")" for word,gloss in zip(f["topics"],f["senses"])]} for f in v]
        return v
    with patch.multiple(authors,DATA=DATA,CACHE=CACHE,read=inputs):
        if args==["assemble"]:return authors.assemble()
        return authors.produce(args[1],args[0]=="cards",device)

def run(args,device):
    if args==["roster"]:return roster()
    if args==["pool"]:return print({k:len(v) for k,v in pools().items()})
    return produce(args,device)
