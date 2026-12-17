"""Verify printed confidence limits using independent scores, bootstrap counts and explicit order statistics."""
from .audit import coefficient, group_ids, paired_scores, read_xy
from .common import GPU, MODELS, OUT, SEED, load_arrays, pack, put, read, torch


def verify_group_intervals(values, expected, seed):
    keys=list(expected)
    columns=torch.stack([values[k] for k in keys],dim=1).double()
    n=len(columns)
    draws=8192
    generator=torch.Generator(device=GPU).manual_seed(SEED+seed)
    selected=torch.randint(n,(draws,n),device=GPU,generator=generator)
    groups=selected+torch.arange(draws,device=GPU)[:,None]*n
    frequencies=torch.bincount(groups.flatten(),minlength=draws*n).reshape(draws,n).double()
    ranked=(frequencies@columns/n).sort(dim=0).values
    estimates=[columns.sum(0)/n]
    for q in (.025,.975):
        position=(draws-1)*q
        low=int(position)
        estimates.append(ranked[low]+(position-low)*(ranked[low+1]-ranked[low]))
    checked={}
    for j,key in enumerate(keys):
        assert expected[key]["n"]==n
        observed={k:float(v[j]) for k,v in zip(("mean","lo","hi"),estimates)}
        error=max(abs(observed[k]-expected[key][k]) for k in observed)
        assert error<5e-12,(key,error)
        checked[key]={**observed,"max_abs_error":error}
    return checked


def source_columns(mat):
    hit=torch.where(mat>1e-9,1.,torch.where(mat< -1e-9,0.,.5)).double()
    off=~torch.eye(4,device=GPU,dtype=torch.bool)
    columns={}
    for name,a in (("order",hit),("cosine",mat)):
        own=a.diagonal(dim1=1,dim2=2).mean(1)
        wrong=a[:,off].mean(1)
        columns.update({name+"_correct":own,name+"_incorrect":wrong,name+"_delta":own-wrong})
    hit_counts={"correct_credit":float(hit.diagonal(dim1=1,dim2=2).sum()),"correct_pairings":4*len(hit),
                "substituted_credit":float(hit[:,off].sum()),"substituted_pairings":12*len(hit)}
    return columns,hit_counts


def run(args,device):
    assert not args
    pred=read(OUT/"predictions_9.json")
    templates=read(OUT/"templates_9.json")
    summary={}
    saved={}
    for m in MODELS:
        fs,ok,x,y=read_xy(m,9)
        blocks=group_ids(fs,ok,9)
        h=x@coefficient(pack(m))
        columns,counts=source_columns(paired_scores(h,y,blocks))
        sparse=pred["models"][m]["observers"]["sparse"]
        summary[m]={"groups":len(blocks),"credits":counts,
                    "sparse":verify_group_intervals(columns,{k:sparse[k] for k in columns},310)}
        saved[m]=(fs,ok,h,y)
    fs,pok,*_=saved["phi"]
    common=group_ids(fs,pok&saved["qwen"][1],9)
    paired={m:source_columns(paired_scores(*saved[m][2:],common))[0]["order_delta"] for m in MODELS}
    interaction=verify_group_intervals({"paired":paired["phi"]-paired["qwen"]},{"paired":pred["interaction"]["estimate"]},330)
    raw=load_arrays(OUT/"template_scores/9_phi_joint.npz")
    g=raw["groups"]
    within=torch.stack([raw["mat"].diagonal()[g==group].mean() for group in g.unique()])
    four=verify_group_intervals({"Phi":within},{"Phi":templates["models"]["phi"]["joint"]["estimate"]},2102)
    scores=load_arrays(OUT/"scores/9_phi.npz")
    competitors=("global_low","ridge","rewired")
    gains={k:scores["full_residual_cosine_correct"]-scores[k+"_cosine_correct"] for k in competitors}
    reference={k:pred["models"]["phi"]["residual"][k]["gain"] for k in competitors}
    residual=verify_group_intervals(gains,reference,312)
    put(OUT/"interval_verification.json",{
        "device":device,"checkpoint":summary,"paired_interaction":interaction,"four_distinct_words":four,
        "residual_gains":residual,"draws":8192,"checked_interval_triples":17,
        "method":"Reassembled the sparse coefficient products and every source substitution from native measurements. Formed one frequency vector per registered quartet bootstrap draw. Recomputed the mean and both interpolated order statistics by independent linear algebra. Rechecked the four-word covariance diagonals and the three stored residual-gain contrasts.",
    })
