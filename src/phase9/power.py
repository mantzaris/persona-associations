"""Secondary power with observed dependence across competing predictors and family loss."""
from .common import *

def simulation(v,n,alternatives,two_sided,seed,retention=.90):
    if v.ndim==1:v=v[:,None]
    gen=rng(seed);trial=4096;rows=[]
    ix=torch.randint(len(v),(trial,n),device=GPU,generator=gen);mask=torch.rand(trial,n,device=GPU,generator=gen)<retention
    N=mask.sum(1).clamp_min(2);sample=(v[ix]-v.mean(0))*mask[:,:,None];noise=sample.sum(1)/N[:,None]
    var=(sample.square().sum(1)-noise.square()*N[:,None])/(N[:,None]-1)
    se=(var.clamp_min(1e-24)/N[:,None]).sqrt()
    z=2.3939798 if two_sided else 2.1280452
    for f in alternatives:
        val=(noise+f)/se;pass_=(val.abs() if two_sided else val)>z
        rows.append(dict(shift_each_component=f,power=float(pass_.all(1).double().mean())))
    return dict(historical_blocks=len(v),planned=n,retention=retention,block_mean=v.mean(0).tolist(),
                block_sd=v.std(0).tolist(),alternatives=rows,trials=trial)

def run(args,device):
    rows={}
    for phase in (7,8):
        pair=load_arrays(OUT/"scores"/f"{phase}_paired.npz")["interaction"]
        residual=load_arrays(OUT/"scores"/f"{phase}_phi.npz")
        r=torch.stack([residual["full_residual_cosine_correct"]-residual[v+"_cosine_correct"] for v in ("global_low","ridge","rewired")],1)
        n=load_arrays(OUT/"template_scores"/f"{phase}_phi_joint.npz")["block"]
        targets=[float(n.abs().mean())*t for t in (.25,.5,1)]
        rows[phase]=dict(interaction=simulation(pair,288,[.03,.05,.08,.12],True,136),
            residual_IUT=simulation(r,288,[.0025,.005,.01,.02],False,137),
            template=simulation(n,48,targets,False,138))
    put(OUT/"secondary_power.json",dict(device=device,inputs=rows,alpha=.05/3,
        scope="Approximate studentized whole-block bootstrap power at the smallest Holm threshold. Residual draws retain all three comparator errors jointly. Template shifts equal 25%, 50% and 100% of mean absolute historical block score in native normalized-template units. Phase 8 contributes only eight full groups, so that planning distribution is uncertain."))