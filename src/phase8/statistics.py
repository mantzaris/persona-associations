"""Exact blocked matching and asymmetric paired inference. All probability arithmetic uses CUDA."""
import itertools
from .development import *
from phase7.statistics import exact_binomial

K=4
PRACTICAL_TOP=.30
PRACTICAL_GAIN=.015
MIN_BLOCKS=24
NULL_COUNT=24
PERMS=list(itertools.permutations(range(K)))


def winners(scores,eps):
    best=scores.amax(-1,keepdim=True)
    tied=(best-scores)<=eps
    return tied.double()/tied.sum(-1,keepdim=True)


def permutation_law(scores,eps):
    # Every tie weight is a multiple of 1/12 for K=4. Each block uses one common
    # reassignment of its four target labels, preserving dependence between queries.
    awards=(12*winners(scores,eps)).round().long()
    perms=tensor(PERMS,torch.long)
    values=awards[:,arange(4),perms].sum(-1)
    observed=int(awards.diagonal(dim1=-2,dim2=-1).sum())
    pmf=tensor([1.])
    for v in values:
        freq=torch.bincount(v,minlength=49).double()/24
        pmf=torch.nn.functional.conv1d(pmf[None,None],freq.flip(0)[None,None],padding=48).flatten()
    assert (pmf.sum()-1).abs()<1e-10
    return float(pmf[observed:].sum().clamp_max(1)),observed,values


def sign_test(d,eps):
    pos=int((d>eps).sum());neg=int((d< -eps).sum());tie=len(d)-pos-neg
    return dict(positive=pos,negative=neg,ties=tie,p=float(exact_binomial(pos+neg)[pos+neg,pos]),
                effect=interval(d,200),non_tie_win=pos/(pos+neg) if pos+neg else None)


def power(m):
    fs,law,ok=archive(m,7);raw=contrast(law)
    pack=load_arrays(OUT/"operators"/(m+".npz"));g=pick(pack,"graph")
    x,y=matrices(raw,pack["s"],pack["t"])
    pred=graph_predict(residual(x[:,0],g["mean_x"]),g,len(pack["t"]))
    mat=match_scores(pred,y[:,1],g)
    blocks=torch.stack(historical_blocks(fs,ok))
    sim=mat[blocks[:,:,None],blocks[:,None,:]]
    # Balance the alternatives using actual historical four-candidate choice patterns.
    winners0=sim.argmax(-1)
    archived=load_arrays(OUT/"historical"/(m+".npz"))
    gains=torch.stack([archived["single_graph"]-archived[key] for key in ("single_null","single_global")],1)
    differences=gains[blocks].mean(1)
    pilots=[read(OUT/"core"/m/f"V{i:03}.json") for i in range(8)]
    eps=read(OUT/"precision"/m/"tolerance.json")["tolerance"]
    rate=ok.double().mean();N=8192;rows=[]
    for size in (128,256,384):
        b=size//4;gen=rng(933+b+MODELS.index(m))
        family_keep=torch.rand(N,b,4,device=GPU,generator=gen)<rate
        keep=family_keep.all(-1);paired=family_keep.sum(-1)>=2
        paired_n=paired.sum(1).clamp_min(1)
        n=keep.sum(1).clamp_min(1);ix=torch.randint(len(blocks),(N,b),device=GPU,generator=gen)
        block_diff=(gains[blocks[ix]]*family_keep[:,:,:,None]).sum(2)/family_keep.sum(2).clamp_min(1)[:,:,None]
        permutation=tensor(PERMS,torch.long)[torch.randint(24,(N,b),device=GPU,generator=gen)]
        null=(winners0[ix]==permutation)
        basecount=null.sum(-1)
        # Monte Carlo conditional-null upper cutoff for planning. Final testing convolves each observed block's exact conditional null law.
        centered=((basecount-1)*keep).sum(1)/n.sqrt()
        critical=centered.quantile(.9875)
        bern=torch.rand(N,b,4,device=GPU,generator=gen)
        for h1,h2,label in ((.25,.5,"null"),(.32,.65,"modest"),(.35,.70,"planned"),(None,None,"historical")):
            if h1 is None:correct=winners0[ix]==arange(4)
            else:correct=null|(bern<((h1-.25)/.75))
            total=(correct.sum(-1)*keep).sum(1)
            match=((total-n)/n.sqrt()>critical)&(total/(4*n)>=PRACTICAL_TOP)&(n>=MIN_BLOCKS)
            d=block_diff
            if h2 is not None:d=d-block_diff[paired].quantile(1-h2,dim=0)
            wins=((d>eps)&paired[:,:,None]).sum(1)
            active=((d.abs()>eps)&paired[:,:,None]).sum(1)
            pvals=exact_binomial(b)[active,wins]
            means=(d*paired[:,:,None]).sum(1)/paired_n[:,None]
            graph=(pvals<=.0125).all(1)&(means>=PRACTICAL_GAIN).all(1)&(paired_n>=MIN_BLOCKS)&((family_keep.sum(2)*paired).sum(1)>=96)
            rows.append(dict(assigned=size,scenario=label,expected_complete=float(n.double().mean()),expected_paired_blocks=float(paired_n.double().mean()),h1=float(match.double().mean()),
                h2=float(graph.double().mean()),true_top=h1,conditional_win=h2))
    return dict(rows=rows,archive_eligibility=float(rate),pilot_eligible=sum(all(v["natural"]["exact"] for v in r["rows"]) for r in pilots),
        restricted_seconds=float(tensor([r["seconds"] for r in pilots if not r["full"]]).median()),
        full_seconds=float(tensor([r["seconds"] for r in pilots if r["full"]]).median()),historical_block_gains=differences.mean(0).tolist(),
        tolerance=eps)


def run(args,device):
    models={m:power(m) for m in MODELS}
    sizes=[n for n in (128,256,384) if all(min(r["h1"],r["h2"])>=.8 for v in models.values() for r in v["rows"] if r["assigned"]==n and r["scenario"]=="planned")]
    n=sizes[0] if sizes else 384
    fs=read(DATA/"families.json")
    eligible=[f for f in fs if f["split"]=="candidate"][:n]
    ids=[f["id"] for f in eligible]
    # Fixed coverage panel with one whole quartet per selected position, across each cycle.
    selected={i for i in torch.linspace(0,n//4-1,8,device=GPU).round().long().tolist()}
    full=[f["id"] for j,f in enumerate(eligible) if j//4 in selected]
    extra=full[::2]
    schema=dict(n=n,assigned=ids,full=full,within=extra,different=extra,models=models,minimum_complete_blocks=MIN_BLOCKS,h2_minimum_per_quartet=2,h2_minimum_families=96,
                top_threshold=PRACTICAL_TOP,gain_threshold=PRACTICAL_GAIN,null_realizations=NULL_COUNT,seed=SEED,
                historical_caveat="Previously observed outcomes are exploratory. Power resamples historical schedule-matched quartet choices and bivariate block gains, retaining within-block and competitor dependence. Planning uses historical eligibility to the fourth power. The first Holm cutoff applies to both hypotheses.")
    put(OUT/"design.json",dict(device=device,**schema))
    print(n,{m:[r for r in v["rows"] if r["assigned"]==n and r["scenario"]=="planned"] for m,v in models.items()},flush=True)
