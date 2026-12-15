"""Unopened prospective-cohort checks by independent packing, scaling and support."""
from .common import *
from .observer import split_views,forecast,measures,direction

def run(args,device):
    records={}
    for m in MODELS:
        spec=read(OUT/"observers.json")["models"][m]
        pop=load_arrays(OUT/"population"/(m+".npz"))
        book=load_arrays(OUT/"observers"/(m+".npz"))
        key=spec["choices"]["population"];cfg=spec["methods"][key.split(".")[0]]
        basis=cfg.get("basis_key",key.split(".")[0]);u,v=[pop[basis+"_"+x] for x in ("u","v")]
        sub={}
        for w in ("population","conventional","matched"):
            k=spec["choices"][w];par=spec["fits"][k]
            measures_by=[]
            for dfile,what in (("core","p"),("precision","alternate")):
                p=load_arrays(OUT/dfile/m/"U000.npz")[what][None]
                x,y=split_views(contrast(p),book["parts"])
                ans=forecast(x,book,spec["methods"],k)
                scores=measures(ans,y)
                scales=[measures(ans*a,y)["cos"] for a in (.001,1.,500.)]
                assert all(torch.allclose(scores["cos"],z,atol=1e-12,rtol=0) for z in scales)
                measures_by.append(float(scores["cos"]))
            discrepancy=abs(measures_by[0]-measures_by[1])
            floor=max(par["tolerance"],4*discrepancy)
            sub[w]=dict(method=k,angles=measures_by,absolute_error=discrepancy,
                archive_tolerance=par["tolerance"],tolerance=floor,agree=bool(direction(tensor(measures_by[:1]),floor)==direction(tensor(measures_by[1:]),floor)))
        support=[]
        for i,(s,t) in enumerate(book["parts"]):
            src=(u[s].sum(0)[:,None]*v[s].sum(0)[None,:])>1e-12
            dst=(u[t].sum(0)[:,None]*v[t].sum(0)[None,:])>1e-12
            support.append(dict(partition=i,dynamic_pairs=src.numel(),supported_source=int(src.sum()),target_pairs=int(dst.sum()),
                unsupported_target=int((dst&~src).sum()),target_cell_unsupported=float((u[t]@(~src).double()@v[t].T).mean())))
        records[m]=dict(scores=sub,coverage=support,cell_checks=read(OUT/"precision"/m/"U000.json"))
    put(OUT/"pilot_checks.json",dict(device=device,models=records))
