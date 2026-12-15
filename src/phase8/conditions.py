"""Auxiliary tests of absolute perturbations, influential-cell ranks, and transfer across conditions."""
from .alignment import archive_pair
from .coupling import corr, normalized, scale_from, moments, remove_stratum
from .template_generalization import coordinates4
from .inference import full_cohort, read_measure
from .development import *


def mean_rank(v):
    """Midranks on the final coordinate axis, including exact ties."""
    order=v.argsort(dim=-1,stable=True);sorted_v=v.gather(-1,order)
    feature=arange(v.shape[-1]).expand_as(order)
    start=torch.cat((torch.ones_like(order[...,:1],dtype=torch.bool),sorted_v[...,1:]!=sorted_v[...,:-1]),-1)
    stop=torch.cat((start[...,1:],torch.ones_like(start[...,:1])),-1)
    lo=torch.where(start,feature,0).cummax(-1).values
    hi=torch.where(stop,feature,v.shape[-1]-1).flip(-1).cummin(-1).values.flip(-1)
    ranks=(lo+hi).double()*.5
    return torch.empty_like(ranks).scatter_(-1,order,ranks)


def rho(x,y):
    x=mean_rank(x);y=mean_rank(y)
    return cos(x-x.mean(-1,keepdim=True),y-y.mean(-1,keepdim=True))


def magnitudes(m,phase):
    fs,train,b=archive(m,6);train=train[b];fs=[f for f,ok in zip(fs,b.tolist()) if ok]
    if phase=="fresh":
        ids,laws=full_cohort(m,"core")
        roster={f["id"]:f for f in read(DATA/"families.json")};fh=[roster[k] for k in ids]
        group_tags=[v["block"] for v in fh]
    else:
        fh,laws,b=archive(m,7);laws=laws[b];fh=[f for f,ok in zip(fh,b.tolist()) if ok]
        group_tags=[v["index"]%16 for v in fh]
    hmap={v:j for j,v in enumerate(sorted(set(group_tags)))}
    h=tensor([hmap[v] for v in group_tags],torch.long);g=tensor([v["index"]%16 for v in fs],torch.long)
    panel=load_arrays(OUT/"coupling"/(m+".npz"))["nodes"];i,j=coordinates4(panel)
    scales=[]
    for key,native,ab in (("signed_root",True,False),("signed_probability",False,False),("absolute_probability",False,True)):
        x=contrast(train,native).flatten(2);y=contrast(laws,native).flatten(2)
        if ab:x=x.abs();y=y.abs()
        a=x[:,:,panel];q=y[:,:,panel];s=scale_from(a)
        reference=a.mean(0,keepdim=True)
        train_stat=moments((a-reference)/s,False)[0]
        test_stat=moments((q-reference)/s,False)[0]
        fixed_reference=float(corr(train_stat[i,j],test_stat[i,j]))
        for use in (False,True):
            c=a;d=q
            if use:c=remove_stratum(c,g);d=remove_stratum(d,h)
            l,r=moments(c/s)[0],moments(d/s)[0]
            scales.append(dict(measure=key,within_schedule=use,strict_pairs=len(i),profile_correlation=float(corr(l[i,j],r[i,j])),
                fixed_training_reference_profile=fixed_reference if not use else None,
                mean_discovery_magnitude=float(l[i,j].abs().mean()),mean_held_magnitude=float(r[i,j].abs().mean())))
    delta=contrast(laws).flatten(2);energy=delta.square().mean((0,1));base=refs(m)["a"][:64,:64]
    selector=load_arrays(OUT/"selectors"/(m+".npz"))
    outside=(1-base.sum(1,keepdim=True)).clamp_min(0)
    all_p=torch.cat((base,outside),1)
    entropy=-torch.special.xlogy(all_p,all_p.clamp_min(1e-80)).sum(-1)
    attrs={"neutral_probability":base.flatten(),"cue_neutral_entropy":entropy[:,None].expand(64,64).flatten(),
        "discovery_absolute_covariance_strength":selector["degree"],"independent_precision_discrepancy":selector["noise"],
        "discovery_variance":selector["variance"]}
    support=rho(delta[:,0].abs(),delta[:,1].abs())
    unrelated=rho(delta[:,0].abs(),delta[:,1].abs().roll(1,0))
    return dict(measures=scales,within_wording_rank=interval(support,774),unrelated_rank=interval(unrelated,775),
        energy_rank_associations={k:float(rho(energy,v)) for k,v in attrs.items()},
        note="Rank correlations use midranks across the common 4,096 named cells. Values summarize a fixed vocabulary. Interval units for cross-wording rank replication are families.")


def forecasts(source,target,mapping):
    a=angle((source@mapping["l"])@mapping["r"],target)
    d=angle(source,target)
    return dict(families=len(a),paired_cosine=interval(a,2200),paired_order=interval(orient(a),2201),
                direct_cosine=interval(d,2200),direct_order=interval(orient(d),2201))


def transfers(phase):
    fs,tr=archive_pair(6);fh,z=archive_pair(7 if phase=="historical" else "fresh")
    rows=[];by={f["id"]:f for f in fh}
    g=tensor([v["index"]%2 for v in fs],torch.long)
    h=tensor([v["anchor"] if phase=="fresh" else v["index"]%2 for v in fh],torch.long)
    for sj,m in enumerate(MODELS):
        t=MODELS[1-sj]
        for s in (0,1):
            reg=fit_ridge(tr[sj][g==s],tr[1-sj][g==s],.3,8)
            for e in (0,1):
                incl=h==e
                if incl.any():
                    rows.append(dict(source=m,target=t,training_anchor=s,evaluation_anchor=e,setting="standard",train=int((g==s).sum()),
                                     **forecasts(z[sj][incl],z[1-sj][incl],reg)))
        if phase=="fresh":
            reg=fit_ridge(tr[sj],tr[1-sj],.3,8);design=read(OUT/"design.json")
            for lane in ("within","different"):
                all_pairs=[]
                for key in design[lane]:
                    # Retain a common eligible paired cohort for the entire comparison.
                    bundles=[read_measure(a,key,condition) for a in (m,t) for condition in ("core",lane)]
                    if all(r[1] for r in bundles):all_pairs.append([r[0] for r in bundles])
                if not all_pairs:continue
                zs=[contrast(torch.stack(v)).flatten(2) for v in zip(*all_pairs)]
                for src,dst,setting in ((0,2,"core to core"),(0,3,"core to intervention"),(1,2,"intervention to core"),(1,3,"intervention to intervention")):
                    rows.append(dict(source=m,target=t,training_anchor="both",evaluation_anchor="both",setting=lane+" / "+setting,
                        train=len(fs),**forecasts(zs[src],zs[dst],reg)))
    return rows


def run(args,device):
    phase,=args
    put(OUT/("conditions_"+phase+".json"),dict(device=device,models={m:magnitudes(m,phase) for m in MODELS},transfer=transfers(phase),
        query_contributions={m:query_terms(m) for m in MODELS} if phase=="fresh" else {},
        scope="Supplementary descriptive checks with training-only ranks, probability-unit magnitudes, held-out factual anchors, alternative schedules and actual changed prompt formulations. Anchor comparisons are across independent families and historical anchor aliases are retained."))

def query_terms(m):
    from .inference import observations,metrics
    from .operators import pick,graph_predict
    record=read(OUT/"evidence_fresh.json")["models"][m]["identity"]
    order=[c["family"] for c in record["candidates"]]
    z,good,_=observations(m,order);assert good.all()
    pa=load_arrays(OUT/"operators"/(m+".npz"));g=pick(pa,"graph")
    _,_,_,x,y=metrics(m,z,order,pa)
    j=order.index(record["source"])
    pred=unit(residual(graph_predict(residual(x[j:j+1],g["mean_x"]),g,y.shape[-1]),g["mean_y"]))[0]
    directions=tensor([v["orientation"] for v in record["candidates"]])
    target=unit(residual(y*directions[:,None],g["mean_y"]))
    dot=target@pred
    contributions=target*pred*dot.sign()[:,None]
    assert (contributions.sum(1)-tensor(record["scores"])).abs().max()<1e-10
    keep=arange(4)!=j;wrong=int(arange(4)[keep][dot[keep].abs().argmax()])
    diff=contributions[j]-contributions[wrong];sel=diff.abs().argsort(descending=True)[:8]
    def name(cell):
        w=int(pa["t"][cell]);return WORDS[w//64]+" → "+WORDS[w%64]
    return dict(family=record["source"],true_code=record["candidates"][j]["code"],best_wrong=record["candidates"][wrong]["code"],
        true_score=float(dot[j].abs()),wrong_score=float(dot[wrong].abs()),total_difference=float(diff.sum()),
        remainder=float(diff.sum()-diff[sel].sum()),cells=[dict(target=name(i),true=float(contributions[j,i]),wrong=float(contributions[wrong,i]),difference=float(diff[i])) for i in sel],
        rule="Each target is normalized after the training-only orthogonal projection. After choosing the sign giving the absolute cosine, the coordinate products sum to the displayed similarity. The strongest incorrect target and eight largest absolute differences are retrospective explanations of this preassigned source.")
