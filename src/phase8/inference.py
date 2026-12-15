"""Prospectively frozen observation boundary, anonymous scoring and four family-level decisions."""
from .statistics import *
from phase7.independent import tail as separate_tail


def read_measure(m,f,lane):
    base=OUT/lane/m/f
    p=load_arrays(base.with_suffix(".npz"))["p"]
    meta=read(base.with_suffix(".json"))
    good=all(row["natural"]["exact"] for row in meta["rows"])
    assert meta["precision"]=="fp32" and not meta["tf32"]
    return p,good,meta


def single_block(m,f,lane):
    p,good,meta=read_measure(m,f,lane)
    sets=partitions()[0];arr=[]
    for w,ix in enumerate(sets):
        z=p[2*w:2*w+2]
        if meta["full"]:z=z[:,ix][:,:,ix]
        assert z.shape==(2,32,32)
        arr.append(z)
    return torch.stack(arr),good,meta


def full_cohort(m,lane):
    design=read(OUT/"design.json")
    ids=design["full"] if lane=="core" else design[lane]
    rows=[(i,*read_measure(m,i,lane)) for i in ids]
    good=[(i,p) for i,p,b,meta in rows if b and meta["full"]]
    return [i for i,p in good],torch.stack([p for i,p in good])


def observations(m,ids,lane="core"):
    rows=[single_block(m,f,lane) for f in ids]
    z=torch.stack([p for p,b,r in rows])
    good=tensor([b for p,b,r in rows],torch.bool)
    meta=[r for p,b,r in rows]
    return z,good,meta


def anonymize(y,ids,m):
    # Order keys are generated independently from the models and all measured values.
    bits=tensor([int(digest([SEED,"hidden orientation",m,key])[:10],16)%2 for key in ids])
    return y*(1-2*bits[:,None]),(1-2*bits)


def metrics(m,z,ids,pack):
    g=pick(pack,"graph");gl=pick(pack,"global");r=pick(pack,"ridge");rr=pick(pack,"rr")
    off=~eye(32).bool()
    x=(z[:,0,0].sqrt()-z[:,0,1].sqrt())[:,off]
    y=(z[:,1,0].sqrt()-z[:,1,1].sqrt())[:,off]
    ya,truth=anonymize(y,ids,m)
    # The scorer receives only x and ya, the positive direction is decoded after scoring.
    yp=graph_predict(x,g,y.shape[-1])
    angles=dict(graph=cos(yp,ya),global_model=cos(global_predict(x,gl),ya),
                ridge=cos(x@r["l"]@r["r"],ya),reduced=cos(x@rr["l"]@rr["r"],ya))
    angles["null"]=torch.stack([cos(graph_predict(x,g,y.shape[-1],random_routes(g,j)),ya) for j in range(NULL_COUNT)]).mean(0)
    identity=match_scores(graph_predict(residual(x,g["mean_x"]),g,len(pack["t"])),ya,g)
    assert torch.allclose(identity,match_scores(graph_predict(residual(x,g["mean_x"]),g,len(pack["t"])),y,g),rtol=0,atol=1e-13)
    return {k:v*truth for k,v in angles.items()},identity,unit(yp)@unit(ya).T*truth[None,:],x,y


def fano(acc,k):
    # For accuracy below chance the accuracy lower bound is uninformative.
    if acc<=1/k:return 0.
    p=tensor(acc);e=1-p
    h=-torch.special.xlogy(p,p)-torch.special.xlogy(e,e.clamp_min(1e-90))
    return float((tensor(k).log()-h-e*tensor(k-1).log())/tensor(2.).log())


def evaluate(m,ids,roster,all_eligible=False):
    pack=load_arrays(OUT/"operators"/(m+".npz"))
    data,eligible,meta=observations(m,ids)
    raw,sim,signed,x,y=metrics(m,data,ids,pack)
    eps=read(OUT/"precision"/m/"tolerance.json")["tolerance"]
    selected=torch.ones_like(eligible) if all_eligible else eligible
    blocks=historical_blocks(roster,selected,4,"fresh")
    if not blocks:return dict(complete=0,h1_p=1.,h2_p=1.),[],{}
    blocks=torch.stack(blocks)
    scores=sim[blocks[:,:,None],blocks[:,None,:]]
    h1p,count,law=permutation_law(scores,eps)
    stats={k:torch.stack([retrieval(b,eps)[k].mean() for b in scores]) for k in ("top1","top2","mrr","excess")}
    stats["top1"]=winners(scores,eps).diagonal(dim1=1,dim2=2).mean(1)
    obs=interval(stats["top1"],623)
    assert abs(obs["mean"]-count/(48*len(blocks)))<1e-12
    paired_mask=selected.reshape(-1,4)
    pair_blocks=paired_mask.sum(1)>=2
    paired_families=int(paired_mask[pair_blocks].sum())
    def paired_mean(v):
        return ((v.reshape(-1,4)*paired_mask).sum(1)/paired_mask.sum(1).clamp_min(1))[pair_blocks]
    h2={}
    for name in ("null","global_model","ridge","reduced"):
        gains=paired_mean(raw["graph"]-raw[name])
        h2[name]=sign_test(gains,eps)
    h2p=max(h2[v]["p"] for v in ("null","global_model"))
    wrong=signed[blocks[:,:,None],blocks[:,None,:]]
    misplaced=((wrong.sum((1,2))-wrong.diagonal(dim1=1,dim2=2).sum(1))/12)
    wrong_acc=orient(wrong,eps)
    missing=(wrong_acc.sum((1,2))-wrong_acc.diagonal(dim1=1,dim2=2).sum(1))/12
    summary=dict(assigned=len(ids),eligible=int(eligible.sum()),complete=len(blocks),h2_blocks=int(pair_blocks.sum()),h2_families=paired_families,h1_p=h1p,h2_p=h2p,
        matched={k:interval(v,623) for k,v in stats.items()},information_bits=fano(obs["mean"],4),h2=h2,
        cosine={k:interval(v[blocks].mean(1),625) for k,v in raw.items()},
        orientation={k:interval(orient(v[blocks],eps).mean(1),625) for k,v in raw.items()},
        substituted_cosine=interval(misplaced,628),substituted_accuracy=interval(missing,629),
        top_practical=obs["mean"]>=PRACTICAL_TOP and stats["excess"].mean().item()>0,
        graph_practical=all(h2[k]["effect"]["mean"]>=PRACTICAL_GAIN for k in ("null","global_model")),
        minimum=len(blocks)>=MIN_BLOCKS,h2_minimum=int(pair_blocks.sum())>=MIN_BLOCKS and paired_families>=96)
    info=[];union=blocks.flatten()
    for j,key in enumerate(ids):
        row=dict(model=m,family=key,block=roster[j]["block"],eligible=bool(eligible[j]),complete=bool((union==j).any()),
                 length_0=meta[j]["rows"][0]["anchor_offset"],length_1=meta[j]["rows"][2]["anchor_offset"],
                 mass_0=float(data[j,0].sum(-1).mean()),mass_1=float(data[j,1].sum(-1).mean()))
        row.update({k:float(v[j]) for k,v in raw.items()});info.append(row)
    # Quantify residual nuisance matching within quartets; degrees of freedom come from blocks.
    length=tensor([[r["length_0"],r["length_1"]] for r in info])
    coverage=tensor([[r["mass_0"],r["mass_1"]] for r in info])
    balance={}
    for lab,v in (("input_tokens",length),("block_named_mass",coverage)):
        dif=(v[blocks,0][:,:,None]-v[blocks,1][:,None,:]).abs()
        same=dif.diagonal(dim1=1,dim2=2).mean(1);wrong=(dif.sum((1,2))-4*same)/12
        balance[lab]=dict(true_difference=interval(same,633),wrong_difference=interval(wrong,633),
                          difference=interval(same-wrong,633))
    summary["balance"]=balance
    extras=dict(blocks=blocks,similarities=scores,signed=wrong,eligible=eligible,
                winner_twelfths=(12*winners(scores,eps)).round().long(),null_law=law)
    return summary,info,extras


def run(args,device):
    design=read(OUT/"design.json");ids=design["assigned"]
    by={f["id"]:f for f in read(DATA/"families.json")}
    roster=[by[key] for key in ids]
    models={};rows=[];ps=[]
    for m in MODELS:
        result,info,extra=evaluate(m,ids,roster)
        supplied,_,_=evaluate(m,ids,roster,True)
        models[m]=dict(natural=result,supplied=supplied)
        rows+=info
        checkpoint(OUT/"primary"/(m+".npz"),**extra)
        ps.extend([result["h1_p"],result["h2_p"]])
    adj=holm(ps);decisions=[]
    for i,(model,hyp) in enumerate(itertools.product(MODELS,("H1","H2"))):
        r=models[model]["natural"];pr=r["top_practical" if hyp=="H1" else "graph_practical"]
        decisions.append(dict(model=model,hypothesis=hyp,p=ps[i],holm=adj[i],practical=pr,
            complete_quartets=r["complete"],inference_blocks=r["complete"] if hyp=="H1" else r["h2_blocks"],
            supported=adj[i]<=.05 and pr and r["minimum" if hyp=="H1" else "h2_minimum"]))
    table("primary_families",rows)
    put(OUT/"primary.json",dict(device=device,decisions=decisions,models=models))
    print(decisions,flush=True)
