"""Prospective sample-size assessment and four confirmatory family-level tests."""
from .common import *
from .observer import direction
CONFIG=read(ROOT/"configs/phase7.json")


def mean_signflip(diff,seed):
    """One-sided Monte Carlo randomization under independent symmetric paired differences."""
    g=rng(seed)
    n=len(diff);b=CONFIG["mc_draws"]
    observed=diff.sum()
    exceed=torch.zeros((),device=GPU,dtype=torch.long)
    tol=32*torch.finfo(torch.double).eps*diff.abs().sum().clamp_min(1e-30)
    for begin in range(0,b,2048):
        signs=2*torch.randint(2,(min(2048,b-begin),n),device=GPU,generator=g)-1
        exceed+=(signs.double()@diff>=observed-tol).sum()
    return dict(p=(int(exceed)+1)/(b+1),exceed=int(exceed),draws=b,seed=seed,n=n,
                mean=float(diff.mean()),median=float(diff.quantile(.5)))


def exact_binomial(n):
    p=torch.zeros(n+1,n+1,device=GPU,dtype=torch.double)
    p[0,0]=1
    for k in range(1,n+1):
        p[k,:k]+=.5*p[k-1,:k]
        p[k,1:k+1]+=.5*p[k-1,:k]
    return p.flip(1).cumsum(1).flip(1)


def power_for(model,fit):
    b=load_arrays(OUT/"observers"/(model+".npz"))
    c=fit["choices"]
    ok=b["eligibility"];test=b["split_test"]&ok
    get=lambda g,k:b["archive_"+c[g]+"_"+k][test]
    obs=get("population","cos")
    paired=torch.stack([obs-get(g,"cos") for g in ("conventional","matched")],1)
    mean=paired.mean(0)
    eps=fit["fits"][c["population"]]["tolerance"]
    actions=direction(obs,eps)
    tie=float((actions==.5).double().mean())
    # Overall archived factual exclusion is independent of Phase 7 prospective outcomes.
    er=float(ok.double().mean())
    pilot=[read(OUT/"core"/model/f"U{j:03}.json") for j in range(4)]
    cost=tensor([r["seconds"] for r in pilot]).mean()
    rows=[]
    for n in CONFIG["roster_options"]:
        gen=rng(632+n)
        nrep=4096
        take=torch.rand(nrep,n,device=GPU,generator=gen)<er
        eligible=take.sum(1)
        u=torch.rand(nrep,n,device=GPU,generator=gen)
        ties=(u<tie)&take
        h1prob=(CONFIG["planned_h1_accuracy"]-.5*tie)/max(1-tie,1e-15)
        wins=((u>=tie)&(u<tie+(1-tie)*h1prob)&take).sum(1)
        h1=exact_binomial(n)[eligible-ties.sum(1),wins]
        good1=(h1<=.0125)&((wins+.5*ties.sum(1))/eligible>=CONFIG["h1_practical"])&(eligible>=CONFIG["minimum_eligible"])
        ix=torch.randint(len(paired),(nrep,n),device=GPU,generator=gen)
        centered=paired[ix]-mean
        for effect in (0.,.01,.015,.025,.04,None):
            d=centered+(mean if effect is None else effect)
            d=d*take[:,:,None]
            total=d.sum(1)
            # First Holm step is used for every component. Standardized sign sums approximate
            # the conditional randomization distribution for planning only.
            z=total/d.square().sum(1).sqrt().clamp_min(1e-30)
            h2=(z>=2.2414027)&(total/eligible[:,None]>=CONFIG["h2_practical"])
            rows.append(dict(assigned=n,expected_eligible=float(eligible.double().mean()),true_gain=effect,
                h1=float(good1.double().mean()),joint_h2=float((h2.all(1)&(eligible>=CONFIG["minimum_eligible"])).double().mean()),
                predicted_core_hours=float(cost*n/3600)))
    return dict(archived_test_n=len(obs),archive_eligibility=er,pilot_seconds=float(cost),
                pilot_eligible=sum(all(r["natural"]["exact"] for r in p["rows"]) for p in pilot),
                observed_paired_mean=mean.tolist(),paired_sd=paired.std(0).tolist(),correlation=float(torch.corrcoef(paired.T)[0,1]),
                archive_accuracy=float(actions.mean()),archive_tie_fraction=tie,rows=rows)


def sign_sensitivity(model,fit,n):
    """Check the planning approximation by simulating the actual paired randomization test."""
    b=load_arrays(OUT/"observers"/(model+".npz"))
    test=b["split_test"]&b["eligibility"]
    c=fit["choices"]
    scores=[b["archive_"+c[k]+"_cos"][test] for k in ("population","conventional","matched")]
    paired=torch.stack([scores[0]-scores[1],scores[0]-scores[2]],1)
    centered=paired-paired.mean(0)
    gen=rng(6871+MODELS.index(model))
    nrep=512; draws=2047
    accept=[];approx=[]
    for start in range(0,nrep,16):
        take=torch.rand(16,n,device=GPU,generator=gen)<b["eligibility"].double().mean()
        counts=take.sum(1)
        ix=torch.randint(len(paired),(16,n),device=GPU,generator=gen)
        diff=(centered[ix]+CONFIG["planned_h2_gain"])*take[:,:,None]
        signs=2*torch.randint(2,(16,draws,n),device=GPU,generator=gen)-1
        sums=signs.double()@diff
        total=diff.sum(1)
        p=(1+(sums>=total[:,None,:]-1e-14).sum(1))/(draws+1)
        practical=(total/counts[:,None]>=CONFIG["h2_practical"]).all(1)&(counts>=CONFIG["minimum_eligible"])
        accept.append((p<=.0125).all(1)&practical)
        approx.append((total/diff.square().sum(1).sqrt().clamp_min(1e-30)>=2.2414027).all(1)&practical)
    x=torch.cat(accept).double()
    return dict(simulations=nrep,permutations=draws,first_holm=.0125,simulated_joint_power=float(x.mean()),
                monte_carlo_se=float(x.std()/nrep**.5),normal_on_same_trials=float(torch.cat(approx).double().mean()))

def run(args,device):
    fs=read(DATA/"families.json")
    fits=read(OUT/"observers.json")["models"]
    models={m:power_for(m,fits[m]) for m in MODELS}
    candidates=[]
    for n in CONFIG["roster_options"]:
        at=[next(r for r in models[m]["rows"] if r["assigned"]==n and r["true_gain"]==CONFIG["planned_h2_gain"]) for m in MODELS]
        if min(min(r["h1"],r["joint_h2"]) for r in at)>=.80:candidates.append(n)
    n=candidates[0] if candidates else max(CONFIG["roster_options"])
    for m in MODELS:models[m]["sign_sensitivity"]=sign_sensitivity(m,fits[m],n)
    assigned=[f["id"] for f in fs[4:4+n]]
    put(OUT/"design.json",dict(device=device,models=models,assigned=assigned,pilots=[f["id"] for f in fs[:4]],
        reserve=[f["id"] for f in fs[4+n:]],n=n,within=assigned[:8],extension=assigned[:12],precision=assigned[:1],
        attained=bool(candidates),planning="4,096 joint roster resamples per scenario. Planned H1 accuracy 0.62, paired H2 mean angular gains 0.025 against each control. Independent family signs, archived dependence between controls, eligible minimum and observed practical gates included. Actual-primary H2 probabilities use Monte Carlo signs; planning uses the corresponding normal approximation."))
    print("Selected fixed roster",n,flush=True)
