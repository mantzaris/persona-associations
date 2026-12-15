"""Compact representation costs and separately measured external-GPU encoding timings."""
import math
from .common import *
from .compression import nmf_basis,encode_nonnegative

METHODS=("full_sqrt","co_dc","propensity_block","mixed","pca","nmf","random_projection")

def bench(m):
    _,p,ok,sp=old(m);z=p[sp["train"]&ok,:,:,:64].sqrt().flatten(0,1).flatten(1)
    x=z[:64];sq=x.unflatten(-1,(64,64));pop=load_arrays(OUT/"population"/(m+".npz"))
    u,v=[pop["co_dc_8_"+k] for k in ("u","v")];u=u/u.sum(0).sqrt();v=v/v.sum(0).sqrt()
    e=pop["co_dc_8_e"].sum(0).sqrt()
    pu,pv=[pop["mixed_8_"+k] for k in ("u","v")]
    from .compression import orth
    pu,pv=orth(pu),orth(pv)
    _,_,pc=torch.linalg.svd(z-z.mean(0),full_matrices=False);pca=pc[:64].T.contiguous()
    rand=torch.linalg.qr(torch.randn(4096,64,device=GPU,generator=rng(6147),dtype=z.dtype),mode="reduced")[0]
    nf=nmf_basis(z,64)
    gates={"full_sqrt":lambda:x.clone(),"co_dc":lambda:(u.T@sq@v).contiguous(),
        "propensity_block":lambda:(u.T@sq@(v*e[:,None])).contiguous(),"mixed":lambda:(pu.T@sq@pv).contiguous(),
        "pca":lambda:x@pca,"nmf":lambda:encode_nonnegative(x,nf),"random_projection":lambda:x@rand}
    times=[]
    for key in METHODS:
        func=gates[key];func();torch.cuda.synchronize()
        tt=[]
        for j in range(24):
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(4):v0=func()
            end.record();end.synchronize()
            tt.append(start.elapsed_time(end)/256)
        times.append(tensor(tt))
    return torch.stack(times)

def run(args,device):
    if args==["measure"]:
        checkpoint(OUT/"encoding_timings.npz",**{m:bench(m) for m in MODELS})
        return
    ms=load_arrays(OUT/"encoding_timings.npz");rows=[];trows=[]
    for m in MODELS:
        for i,name in enumerate(METHODS):
            t=ms[m][i];trows.append(dict(model=m,method=name,ms_per_history_median=float(t.median()),
                iqr_ms=t.quantile(tensor([.25,.75])).tolist(),repeats=len(t)))
        rr=read(OUT/"compression_fresh.json")["rows"]
        for r in rr:
            if r["model"]!=m or r["lane"]!="same_cues":continue
            name=r["method"];k=r["k"];d=r["dynamic"]
            bits=math.ceil(math.log2(k))
            if name in ("full_sqrt","full_probability"):shared=0
            elif name in ("tied_dc","semantic"):shared=64*bits//8
            elif name=="propensity_block":shared=128*bits//8+64*8
            elif name=="mixed":shared=128*(k-1)*8
            elif name in ("neutral_svd","pca","random_projection","nmf"):shared=r["shared_entries"]*8
            else:shared=128*bits//8
            rows.append(dict(model=m,method=name,k=k,dynamic_entries=d,dynamic_bytes=d*8,shared_bytes=shared,
                total_1040_histories=shared+1040*d*8,ratio_dense_dynamic=4096/d,
                acquired_probes_per_history=64,source_probes_when_validating_disjoint_cues=32))
    put(OUT/"storage.json",dict(device=device,timings=trows,accounting=rows,
        interpretation="The logical storage convention uses double precision and packed fixed hard labels. Independent reference and basis-training costs are shared. Encoding times on 64 measured histories exclude inference, basis fitting, file I/O and the square-root transform. The raw baseline times copying its full vector."))
    rows_csv("storage.csv",rows);rows_csv("encoding_cost.csv",trows)
