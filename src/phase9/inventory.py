"""Verify complete-family accounting, physical device, probabilities, and unchanged answers."""
from datetime import datetime,timezone
from .cohort import *
from .acquire import CONDITIONS
from phase6.common import INSTRUMENT
from phase4.design import slots,original

def run(args,device):
    d=read(OUT/"design.json");by={f["id"]:f for f in read(DATA/"matched.json")};qrows={};mrec={}
    for m in MODELS:
        result={};rows=[]
        for lane in ["core","alternate","originalends",*CONDITIONS]:
            ids=d["assigned" if lane=="core" else "intervention" if lane in CONDITIONS else lane]
            assert {f.stem for f in (OUT/lane/m).glob("*.npz")}==set(ids)|(set(d["pilot"]) if lane=="core" else set())
            measures=[];seconds=[];peak=[];groups={};eligible=0;ineligible=[];cells=0;maxerr=0.;minbin=1.;anchors={};offset_min=10**8;offset_max=0
            for key in ids:
                f=by[key];p,yes,meta=fresh_measure(m,f,lane);raw=load_arrays(OUT/lane/m/(key+".npz"))
                assert meta["device"]["device_id"]==device["device_id"] and meta["device"]["bus"]==device["bus"]
                err=float((p.sum(-1)+raw["bins"].sum(-1)-1).abs().max())
                valid=torch.isfinite(p).all()&torch.isfinite(raw["bins"]).all()&(p>=0).all()
                assert bool(valid) and err<2e-12
                maxerr=max(err,maxerr);minbin=min(float(raw["bins"].min()),minbin);cells+=p.numel();eligible+=int(yes)
                if not yes:ineligible.append(key)
                groups.setdefault(f["block"],[]).append(yes)
                for j,h in enumerate(meta["rows"]):
                    if j%2==0:
                        b=meta["rows"][j+1]
                        assert h["input_digest"]!=b["input_digest"]
                        assert all(h[k]==b[k] for k in ("turns","ending","multiset","anchor_offset","end_offset","probe_offsets"))
                    anchor=INSTRUMENT["anchors"][f["anchor"]][1];nat=h["natural"];anchors[anchor]=anchors.get(anchor,0)+int(nat["exact"])
                    assert (nat["ids"]==nat["expected"] and nat["stopped"])==nat["exact"]
                    offset_min=min(offset_min,h["anchor_offset"]);offset_max=max(offset_max,h["anchor_offset"])
                seconds.append(meta["seconds"]);peak.append(meta["peak_mib"])
                if lane=="core":
                    if meta["full"]:
                        src,tgt=partitions()[0];p=torch.stack([p[2*w:2*w+2][:,q][:,:,q] for w,q in enumerate((src,tgt))]).reshape(4,32,32)
                    coverage=p.sum(-1);full_law=torch.cat([p,(1-coverage).clamp_min(0)[:,:,None]],-1)
                    entropy=-torch.special.xlogy(full_law,full_law.clamp_min(1e-100)).sum(-1)
                    measures.append(torch.stack([coverage.mean(),entropy.mean(),p.amax(-1).mean(),p.square().sum(-1).mean(),p.diagonal(dim1=-2,dim2=-1).mean()]))
            result[lane]=dict(assigned=len(ids),eligible=eligible,ineligible=ineligible,full_eligible_quartets=sum(len(v)==4 and all(v) for v in groups.values()),
                families_per_block=[len(v) for v in groups.values()],named_probabilities=cells,histories=4*len(ids),maximum_conservation_error=maxerr,minimum_complement_bin=minbin,
                successful_literal_facts=anchors,anchor_token_positions=[offset_min,offset_max],observed_gpu_hours=sum(seconds)/3600,peak_mib=max(peak))
            if measures:
                desc=torch.stack(measures);result[lane]["measurement_descriptors"]=dict(zip(("coverage","coarse_entropy","maximum","concentration","self"),desc.mean(0).tolist()))
        mrec[m]=result
        for name in ("qwen","phi"):
            if name not in qrows:
                review=read_rows(OUT/"tables"/("review_"+name+".csv"))
                flags=[v for v in review if "/fidelity/" in v["key"] and not v["key"].startswith("control/")]
                qrows[name]=dict(controls=read(OUT/"quality"/(name+".json"))["rates"],evaluated=len(flags),
                    affirmative=sum(str(x["yes"]).lower() in ("true","1","1.0") for x in flags))
    put(OUT/"inventory.json",dict(device=device,models=mrec,rewrite_quality=qrows,
        definition="A complete enumerated native word event sums all distinct spelling variants with a native terminator. Named plus 32 complementary first-token bins account for each response law. Timing is observational and includes cache reuse where applicable."))