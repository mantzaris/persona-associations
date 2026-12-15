"""Six requested familiar word pairs, held out from both endpoints of their source vocabulary."""
from .inference import *
from .networks import wordpair
from phase4.design import original

TERMS=(("banana","fruit"),("piano","music"),("river","water"),("memory","recall"),("key","lock"),("chef","kitchen"))
def run(args,device):
    phase=args[0];rows=[]
    for m in MODELS:
        _,train,ok=archive(m,6);d=contrast(train[ok]).flatten(2)
        if phase=="fresh":
            ids,p=full_cohort(m,"core");by={f["id"]:f for f in read(DATA/"families.json")}
            target=read(OUT/"design.json")["full"][0];eligible=set(ids)
            if target not in ids:
                q,_,_=read_measure(m,target,"core");p=torch.cat((p,q[None]));ids=ids+[target]
        else:
            fs,p,good=archive(m,7);p=p[good];by={f["id"]:f for f in fs};ids=[f["id"] for f,b in zip(fs,good.tolist()) if b];eligible=set(ids);target="U004"
        z=contrast(p).flatten(2)
        for k,(u,v) in enumerate(TERMS):
            i,j=WORDS.index(u),WORDS.index(v);e=64*i+j
            a,b=[WORDS.index(w) for w in TERMS[(k+1)%len(TERMS)]];g=64*a+b
            # Force the two specified source words into S and the target pair into T.
            perm=torch.randperm(64,device=GPU,generator=rng(744+k))
            rest=perm[~torch.isin(perm,tensor([i,j,a,b],torch.long))]
            source=torch.cat((tensor([a,b],torch.long),rest[:30]));s=coordinates(source,"off")
            assert not torch.isin(tensor([i,j],torch.long),source).any()
            x,y=stack(d[:,:,s],d[:,:,e:e+1]);l,r=ridge_factors(x,y,.3)
            coef=(l@r).flatten();yp=z[:,0,s]@coef
            measured=z[:,1,e];value=yp*measured
            valid=arange(len(ids))[tensor([key in eligible for key in ids],torch.bool)]
            order=valid[value[valid].argsort()];jj=ids.index(target)
            for tag,h in (("assigned",jj),("median",int(order[len(order)//2])),("opposed",int(order[0]))):
                f=by[ids[h]]
                def info(edge):
                    vals=p[h,:,edge//64,edge%64];delta=vals[::2]-vals[1::2]
                    return dict(words=wordpair(edge),probabilities=vals.tolist(),signed_change=delta.tolist(),
                        absolute_change=delta.abs().tolist(),root_change=(vals[::2].sqrt()-vals[1::2].sqrt()).tolist())
                attribution=z[h,0,g]*coef[(s==g).nonzero()[0,0]]
                rows.append(dict(model=m,phase=phase,selection=tag,family=ids[h],native_eligible=ids[h] in eligible,
                    source=info(g),target=info(e),prediction=float(yp[h]),observed=float(measured[h]),single_source_contribution=float(attribution),
                    margin_contribution=float(attribution*measured[h]),scalar_margin=float(value[h]),topics=f["topics"],
                    wording_1=original(f,0),wording_2=original(f,1),source_words=[WORDS[i] for i in source.tolist()]))
    put(OUT/("familiar_pairs_"+phase+".json"),dict(device=device,cases=rows,
        definition="Illustration-only scalar ridge fits each of six named target associations on Phase 6. Its complete source block excludes both target words. Each row records original and independently rewritten text, exact probabilities, signed and absolute differences, full prediction and one named source contribution."))
