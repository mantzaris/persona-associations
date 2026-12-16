"""Reproduce archived substitution and plan at the matched-quartet level on CUDA."""
import itertools
from .common import *

def permuted_diagonals(accuracy):
    perms=tensor(list(itertools.permutations(range(4))),torch.long)
    return accuracy[:,arange(4),perms].mean(-1)

def run(args,device):
    vals={}; rows=[]; archives={}
    for phase,label in ((7,"historical"),(8,"fresh")):
        expected=read_rows(V8/"tables"/("substitution_"+label+".csv"))
        for m in MODELS:
            fs,z,ok=old_data(m,phase);x,y=pairs(z);p=pack(m)
            B=uniform_blocks(fs,ok,phase); methods=dict(graph=graph_predict(x,pick(p,"graph"),y.shape[-1]),
                global_model=global_predict(x,pick(p,"global")),ridge=x@p["ridge_l"]@p["ridge_r"])
            for name,yp in methods.items():
                mat=score_blocks(yp,y,B); scores=orient(mat,1e-9)
                a,b,d=advantages(scores); c,e,f=advantages(mat)
                saved=next(q for q in expected if q["model"]==m and q["method"]==("global" if name=="global_model" else name))
                measured=[a.mean(),b.mean(),d.mean(),c.mean(),e.mean(),f.mean()]
                keys=("order_correct","order_mismatched","order_excess","correct_cosine","mismatched_cosine","cosine_excess")
                assert max(abs(float(value)-float(saved[key])) for value,key in zip(measured,keys))<2e-11
                rows.append(dict(phase=phase,model=m,method=name,blocks=len(B),**dict(zip(keys,[float(v) for v in measured])),
                    block_sd=float(d.std()),near_zero_001=float((mat.abs()<.01).double().mean())))
                if name=="graph":
                    vals[(m,phase)]=(d,(4/3)*permuted_diagonals(scores).std(1,correction=0),len(B)/(len(fs)//4))
                    archives[(m,phase)]=(B,mat)
    table("archival_substitution",rows)
    # Historical unit of uncertainty is one complete matched set. The conditional permutation variance
    # is exact per quartet; simulate eligibility jointly with resampled real block variability.
    scenarios=[]; gen=rng(400); ns=list(range(128,449,16)); ensembles=4096
    for n in ns:
        for phase in (7,8):
            d,sigma,elig=vals["phi",phase]
            # Phase 7 historical pseudoquartets pool eligible families. Apply observed prospective
            # quartet eligibility to both variability scenarios, conservatively capped at 90%.
            eligibility=min(.90,vals["phi",8][2])
            idx=torch.randint(len(d),(ensembles,n),generator=gen,device=GPU)
            valid=torch.rand(ensembles,n,generator=gen,device=GPU)<eligibility
            count=valid.sum(1).clamp_min(1)
            noise=((d[idx]-d.mean())*valid).sum(1)/count
            perm_se=(sigma[idx].square()*valid).sum(1).sqrt()/count
            # Continuity correction for the discrete diagonal statistic, one third of a paired hit per quartet.
            critical=1.6448536269514722*perm_se+1/(6*count)
            powers={str(effect):float((noise+effect>critical).double().mean()) for effect in (0.,.03,.05,.08)}
            scenarios.append(dict(assigned_quartets=n,variance_phase=phase,eligibility=eligibility,power=powers))
    choices=[n for n in ns if min(v["power"]["0.05"] for v in scenarios if v["assigned_quartets"]==n)>=.91]
    assert choices, "Expand the planning grid for the five-point target"
    selected=choices[0]
    put(OUT/"planning.json",dict(device=device,primary_quartets=selected,primary_families=4*selected,
        full_quartets=min(48,selected),percent_point_alternatives=[3,5,8],trials=ensembles,scenarios=scenarios,
        source="Centered historical quartet bootstrap with empirical conditional-permutation dispersion, prospective eligibility capped at .90, one-sided .05, 0.91 planning target including Monte Carlo margin. Real decision uses a discrete exact permutation distribution."))
    print("Primary planning:",selected,"quartets", [q for q in scenarios if q["assigned_quartets"]==selected],flush=True)
