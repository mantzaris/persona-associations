"""Numerical plate data: coordinate paths, retrieval example, precision, coverage and costs."""
from .inference import *
from .networks import wordpair
from .coupling import corr


def graph_info(m):
    b=load_arrays(OUT/"coupling"/(m+".npz"));n=b["nodes"]
    h=b["hierarchy"];hier=[]
    for lo,hi in zip(h,h[1:]):
        groups=onehot(hi,int(hi.max())+1).T@onehot(lo,int(lo.max())+1)
        hier.append(float(groups.max(1).values.sum()/groups.sum()))
    z=load_arrays(OUT/"selectors"/(m+".npz"));i=z["energy"][:32];a=refs(m)["a"][:64,:64]
    return dict(adjoining_resolution_purity=hier,
        top_energy_self_fraction=float((i//64==i%64).double().mean()),
        energy_log_neutral_correlation=float(corr(z["variance"].clamp_min(1e-25).log(),a.flatten().clamp_min(1e-25).log())),
        energy_log_precision_correlation=float(corr(z["variance"].clamp_min(1e-25).log(),z["noise"].clamp_min(1e-25).log())),
        top32_reproducible=[wordpair(int(q)) for q in z["reproducible"][:32]],
        top32_energy=[wordpair(int(q)) for q in i],central=[wordpair(int(q)) for q in z["centrality"][:12]])


def central(m,cases,phase):
    gpack=load_arrays(OUT/"operators"/(m+".npz"));g=pick(gpack,"graph");s,t=gpack["s"],gpack["t"]
    _,p,ok=archive(m,6);base=refs(m)["a"][:64,:64]
    chosen=next(q for q in cases if q["subject"]==m and q["selection"]=="assigned")
    i,j=chosen["source"]["index"],chosen["target"]["index"]
    dev=contrast(p[ok]).flatten(2);x,y=matrices(contrast(p[ok]),s,t)
    predicted=graph_predict(x[:,0],g,len(t))
    if phase=="fresh":ids,laws=full_cohort(m,"core")
    else:
        f,laws,good=archive(m,7);ids=[v["id"] for v,b in zip(f,good.tolist()) if b];laws=laws[good]
    held=contrast(laws).flatten(2);xx,yy=matrices(contrast(laws),s,t)
    yh=graph_predict(xx[:,0],g,len(t))
    ix=int((t==j).nonzero()[0,0])
    p0=laws[ids.index(chosen["family"])] if chosen["family"] in ids else read_measure(m,chosen["family"],"core")[0]
    kw={"neutral":base,"ab":p0[0],"ba":p0[1]}
    for key,mat in list(kw.items()):
        # Same display edges for all panels, drawn from the neutral reference, excluding self.
        graph=base.masked_fill(eye(64).bool(),-1)
        ii=arange(64)[:,None].expand(-1,2);jj=graph.topk(2,dim=1).indices
        kw[key+"_edges"]=torch.stack((ii.flatten(),jj.flatten(),mat[ii,jj].flatten()))
    checkpoint(OUT/"plates"/(m+"_"+phase+".npz"),**kw,train_source=dev[:,0,i],train_target=dev[:,1,j],
        test_source=held[:,0,i],test_target=held[:,1,j],test_prediction=yh[:,ix],train_prediction=predicted[:,ix])
    return dict(family=chosen["family"],source=wordpair(i),target=wordpair(j),train_correlation=float(corr(dev[:,0,i],dev[:,1,j])),
        held_correlation=float(corr(held[:,0,i],held[:,1,j])),held_prediction_correlation=float(corr(yh[:,ix],held[:,1,j])),
        association_diagram=chosen)


def example(m):
    d=read(OUT/"design.json");res=load_arrays(OUT/"primary"/(m+".npz"));idx=res["blocks"][0]
    ids=[d["assigned"][j] for j in idx.tolist()]
    by={f["id"]:f for f in read(DATA/"families.json")}
    # Show targets in a predetermined hidden column order; identities are decoded after similarity calculation.
    order=torch.randperm(4,device=GPU,generator=rng(10002)).tolist()
    src=0
    from phase4.design import original
    z,_,_=observations(m,ids);_,_,_,xx,yy=metrics(m,z,ids,load_arrays(OUT/"operators"/(m+".npz")))
    hidden,truth=anonymize(yy,ids,m)
    off=~eye(32).bool()
    source_map=eye(32)*0;source_map[off]=xx[src]
    target_maps=torch.zeros(4,32,32,device=GPU,dtype=torch.double);target_maps[:,off]=hidden
    checkpoint(OUT/"plates"/(m+"_identity.npz"),source=source_map,candidates=target_maps[order])
    return dict(rule="First complete eligible quartet; first source query; candidate order fixed independently of scores.",
        source=ids[src],source_text=original(by[ids[src]],0),scores=res["similarities"][0,src,order].tolist(),
        true_column=order.index(src),candidates=[dict(code=chr(65+j),family=ids[i],topics=by[ids[i]]["topics"],
            wording=original(by[ids[i]],1),orientation=int(truth[i])) for j,i in enumerate(order)])


def primary_integrity(m):
    design=read(OUT/"design.json");rows=[];counts={}
    for lane in ("core","within","different"):
        permits=design["assigned"] if lane=="core" else design[lane]
        errs=[];mins=[];stats=[];forwards=0;prompts=0;native_forwards=0
        for key in permits:
            loc=OUT/lane/m/key;p=load_arrays(loc.with_suffix(".npz"));meta=read(loc.with_suffix(".json"))
            z=p["p"];b=p["bins"]
            errs.append((z.sum(-1)+b.sum(-1)-1).abs().max());mins.append(torch.minimum(z.min(),b.min()))
            stats.append(torch.stack((z.sum(-1).mean(),z.diagonal(dim1=-2,dim2=-1).mean(),z.amax(-1).mean())))
            assert meta["device"]["device_id"]=="02fceae24e39" and meta["device"]["bus"].lower()=="00000000:2f:00.0" and meta["precision"]=="fp32" and meta["tf32"] is False
            for a,c in ((0,1),(2,3)):
                u,v=meta["rows"][a],meta["rows"][c]
                assert all(u[k]==v[k] for k in ("turns","multiset","ending","anchor_offset","end_offset","probe_offsets"))
                assert u["input_digest"]!=v["input_digest"]
            for j,r in enumerate(meta["rows"]):
                n=len(meta["menus"][j//2]);prompts+=n;forwards+=1+(n+r["group"]-1)//r["group"]
                native_forwards+=len(r["natural"]["ids"])
        agg=torch.stack(stats)
        counts[lane]=dict(families=len(permits),histories=4*len(permits),logical_cue_prompts=prompts,association_backbone_calls=forwards,
            native_greedy_calls=native_forwards,max_conservation=float(torch.stack(errs).max()),min_bin=float(torch.stack(mins).min()),
            mass=float(agg[:,0].mean()),self=float(agg[:,1].mean()),mean_largest_named=float(agg[:,2].mean()))
        assert counts[lane]["max_conservation"]<2e-12 and counts[lane]["min_bin"]>=-2e-12
    return counts


def run(args,device):
    phase=args[0];cas=read(OUT/("examples_"+phase+".json"))["cases"];r={}
    for m in MODELS:
        r[m]=dict(nodes=graph_info(m),central=central(m,cas,phase))
        if phase=="fresh":r[m].update(identity=example(m),integrity=primary_integrity(m),boundary=boundary_audit(m))
    put(OUT/("evidence_"+phase+".json"),dict(device=device,models=r))

def boundary_audit(model):
    ids=read(OUT/"design.json")["assigned"]
    z,good,_=observations(model,ids)
    ids=[key for key,ok in zip(ids,good.tolist()) if ok]
    z=z[good]
    pack=load_arrays(OUT/"operators"/(model+".npz"))
    graph=pick(pack,"graph")
    _,identity,_,source,_=metrics(model,z,ids,pack)
    changed=z.clone()
    changed[:,1]=z[:,1].roll(1,0)
    _,switched,_,same_source,_=metrics(model,changed,ids,pack)
    assert torch.equal(source,same_source)
    pred=graph_predict(source,graph,len(pack["t"]))
    after=graph_predict(same_source,graph,len(pack["t"]))
    assert torch.equal(pred,after)
    error=(switched-identity.roll(1,1)).abs().max()
    assert error<1e-10
    values=torch.linalg.svdvals(pred-pred.mean(0))
    assert torch.isfinite(values).all()
    return dict(eligible_sources=len(ids),nonzero_predictions=int((pred.norm(dim=1)>1e-12).sum()),
        nondegenerate=bool(values[0]>1e-12),centered_numerical_rank=int((values>1e-8*values[0]).sum()),nonconstant_target_coordinates=int((pred.std(0)>1e-12).sum()),
        prediction_bitwise_invariant=True,independent_target_column_permutation_error=float(error),
        method="Cycle every eligible target history while preserving every source event. Verify unchanged input and forecast and the same cyclic permutation of orientation-invariant similarities. Numerical rank uses a relative singular-value threshold of 1e-8.")
