"""Exploratory generalization of the historical four-word template to independently assigned full panels."""
from .aggregate import globals_for
from .coupling import covars, nuisance, moments, scale_from, normalized, corr, remove_stratum
from .inference import full_cohort
from .common import *


def coordinates4(ids):
    i,j=torch.triu_indices(len(ids),len(ids),offset=1,device=GPU)
    a,b=ids[i],ids[j]
    mask=(a//64!=a%64)&(b//64!=b%64)&(a//64!=b//64)&(a//64!=b%64)&(a%64!=b//64)&(a%64!=b%64)
    return i[mask],j[mask]


def replicate(m,phase):
    tr,tp,tg=archive(m,6);train=[v for v,b in zip(tr,tg.tolist()) if b]
    tp=tp[tg];x=contrast(tp).flatten(2)
    if phase=="historical":
        hf,hp,use=archive(m,7);families=[v for v,b in zip(hf,use.tolist()) if b];hp=hp[use]
        group=tensor([v["index"]%16 for v in families],torch.long)
    else:
        ids,hp=full_cohort(m,"core");roster={f["id"]:f for f in read(DATA/"families.json")};families=[roster[q] for q in ids]
        codes={name:j for j,name in enumerate(sorted({f["block"] for f in families}))}
        group=tensor([codes[f["block"]] for f in families],torch.long)
    # A singleton cannot supply a within-block pairing contrast.
    valid=torch.bincount(group)[group]>=2
    hp=hp[valid];families=[v for v,b in zip(families,valid.tolist()) if b];group=group[valid]
    names,group=group.unique(sorted=True,return_inverse=True)
    blocks=[arange(len(group))[group==j] for j in range(len(names))]
    y=contrast(hp).flatten(2)
    g1=tensor([v["index"]%16 for v in train],torch.long)
    h,k=covars(tp,train),covars(hp,families)
    book=load_arrays(OUT/"coupling"/(m+".npz"));nodes=book["nodes"]
    i,j=coordinates4(nodes);n=len(nodes);a=refs(m)["a"][:64,:64]
    lookup=torch.full((4096,),-1,dtype=torch.long,device=GPU);lookup[nodes]=arange(n)
    li,lj=lookup[book["examples"][0]],lookup[book["examples"][1]]
    assert ((li>=0)&(lj>=0)).all()
    rows={};tests=[]
    for mode in ("raw","joint"):
        xx,yy=nuisance(x,y,h,k,a,mode)
        raw_a,raw_b=normalized(xx[:,:,nodes]),normalized(yy[:,:,nodes])
        mixed=float(corr(raw_a[i,j],raw_b[i,j]))
        z=remove_stratum(xx[:,:,nodes],g1);q=remove_stratum(yy[:,:,nodes],group)
        scale=scale_from(z);w=moments(z/scale)[0]
        q=q/scale;wt=torch.zeros_like(w);wt[i,j]=w[i,j];wt[j,i]=w[j,i];wt=wt/wt.norm().clamp_min(1e-80)
        q0,q1=q.unbind(1)
        mat=q0@wt@q1.T
        # Each independent design block receives unit weight regardless of its eligible count.
        weights=1/torch.bincount(group)[group].double()/len(blocks)
        primary=(mat.diagonal()*weights).sum()
        left=q[:,:,li];right=q[:,:,lj]
        link=.5*(left.flip(1)*right).sum(1)
        observed=(weights[:,None]*link).sum(0)
        gen=rng(21100+MODELS.index(m))
        ex=0;le=torch.zeros(len(li),dtype=torch.long,device=GPU)
        for j0 in range(0,8191,96):
            nr=min(96,8191-j0)
            ix=arange(len(group)).expand(nr,-1).clone()
            for b in blocks:ix[:,b]=b[torch.rand(nr,len(b),device=GPU,generator=gen).argsort(1)]
            permuted=(mat[arange(len(group)),ix]*weights).sum(-1)
            ex+=int((permuted>=primary-1e-13).sum())
            vv=(.5*(left.flip(1)[None]*right[ix]).sum(2)*weights[None,:,None]).sum(1)
            le+=(vv.abs()>=observed.abs()-1e-13).sum(0)
        block_scores=torch.stack([mat.diagonal()[b].mean() for b in blocks])
        rows[mode]=dict(full_families=len(q),blocks=len(blocks),block_sizes=[len(b) for b in blocks],strict_pairs=len(i),
            pooled_profile_correlation=mixed,exact_support_template_score=interval(block_scores,21170),p=(1+ex)/8192,
            nominated_direction_agreement=float((observed.sign()==w[li,lj].sign()).double().mean()))
        for l in range(len(li)):
            tests.append(dict(model=m,adjustment=mode,source=int(nodes[li[l]]),target=int(nodes[lj[l]]),
                training=float(w[li[l],lj[l]]),held=float(observed[l]),permutation_p=float((1+le[l].double())/8192)))
    return rows,tests


def run(args,device):
    phase,=args
    values={};records=[]
    for m in MODELS:
        values[m],rows=replicate(m,phase);records+=rows
    tests=[q for m in MODELS for q in values[m].values()]
    for q,h in zip(tests,holm([q["p"] for q in tests])):q["adjusted_four"]=h
    for q,h in zip(records,holm([q["permutation_p"] for q in records])):q["adjusted_96"]=h
    table("template_links_"+phase,records)
    put(OUT/("template_"+phase+".json"),dict(device=device,models=values,
        individual_replicated=sum(q["adjusted_96"]<=.05 and q["held"]*q["training"]>0 for q in records),
        rule="Exploratory amendment written while outcomes remained blinded. Each retained matched design block receives equal weight. Training and evaluation are centered within their own schedules. Strictly four distinct words in both tests. One-sided aggregate test reassigns wording 2 within blocks. The two-sided individual tests jointly reassign both target wordings. Separate Holm families cover four aggregate tests and 96 nominated link-by-adjustment tests per cohort."))
