"""Compare the same observed families and independent response words for every observer."""
from .cohort import *
from .stats import exact,wild
from .predictors import models

def reduce_mat(mat):
    return dict(zip(("correct","incorrect","delta"),advantages(mat)))

def evaluate(m,phase):
    fs,z,ok=cohort(m,phase);x,y=pairs(z);B=uniform_blocks(fs,ok,phase);pred,b=models(m,x)
    rows=[];storage=dict(blocks=B,eligibility=ok);records={}
    for name,v in pred.items():
        candidates=v if name=="rewired" else v[None]
        values=[]
        for h in candidates:
            mat=score_blocks(h,y,B);ang=reduce_mat(mat);acc=reduce_mat(orient(mat,1e-9))
            directional=orient(h*y,1e-20).mean(1)
            mse=(h-y).square().sum(1)/b["reference_energy"]
            result={"cosine_"+key:q for key,q in ang.items()}|{"order_"+key:q for key,q in acc.items()}
            result.update(normalized_mse=mse[B].mean(1),coordinate_direction=directional[B].mean(1))
            values.append(result)
        result={key:torch.stack([item[key] for item in values]).mean(0) for key in values[0]}
        records[name]={key:ci(q,310) for key,q in result.items()}
        rows.append(dict(phase=phase,model=m,method=name,blocks=len(B),**{k:v["mean"] for k,v in records[name].items()}))
        storage.update({name+"_"+key:q for key,q in result.items()})
        if name=="sparse":
            storage["sparse_matrix"]=mat
            records[name]["exact"]=exact(orient(mat))
    contrasts={}
    for name in ("global_low","ridge","rewired","restricted_regression","equal_parameter","equal_rank","random_projection"):
        diff=storage["full_residual_cosine_correct"]-storage[name+"_cosine_correct"]
        contrasts[name]={"gain":ci(diff,312),"p":wild(diff,2021),"equivalence_margin":.01,
            "tost_p":max(wild(diff+.01,2021),wild(.01-diff,2022))}
    checkpoint(OUT/"scores"/f"{phase}_{m}.npz",**storage)
    return dict(eligible=int(ok.sum()),assigned=len(fs),blocks=len(B),observers=records,residual=contrasts,
        residual_IUT=max(contrasts[n]["p"] for n in ("global_low","ridge","rewired"))),rows,fs,ok,x,y,pred["sparse"]

def run(args,device):
    phase=int(args[0]);out={};rows=[];data={}
    for m in MODELS:
        out[m],v,*data[m]=evaluate(m,phase);rows+=v
    fs,ok,*_=data["phi"];assert [v["id"] for v in fs]==[v["id"] for v in data["qwen"][0]]
    common=uniform_blocks(fs,ok&data["qwen"][1],phase)
    def deltas(m):
        _,_,_,y,p=data[m];return advantages(orient(score_blocks(p,y,common)))[2]
    d=deltas("phi")-deltas("qwen");interaction=dict(estimate=ci(d,330),two_sided_p=wild(d,2201,True))
    checkpoint(OUT/"scores"/f"{phase}_paired.npz",blocks=common,interaction=d)
    table("observers_"+str(phase),rows)
    put(OUT/f"predictions_{phase}.json",dict(models=out,interaction=interaction,device=device,
        order_definition="The correct pairing gets one for cosine above +1e-9, zero below -1e-9 and a half otherwise. Wrong uses all twelve ordered substitutions in the same complete quartet.",
        averaging="One equal weight per quartet. Each of the 24 random residual graphs is scored separately before averaging. Normalized squared error is divided by development target energy."))