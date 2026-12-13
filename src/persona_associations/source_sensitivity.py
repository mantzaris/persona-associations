"""Secondary, prespecified-before-word-scoring checks on authorship and answer-state location."""
from collections import defaultdict
import json
import time

import torch

from .analysis import ci,get_units,vector
from .io import atomic_json,read_rows,write_rows
from .populations import natural_view


def run(out):
    start=time.perf_counter()
    materials=json.loads((out/"screened_materials.json").read_text())
    sources={p["pair"]:("two_local_writers" if len(p["source_ids"])==2 else "original_bank") for p in materials}
    provenance=[]
    for p in materials:
        values=[]
        for k in "AB":
            a=set(p["details"][k+"1"]);b=set(p["details"][k+"2"])
            values.append(len(a&b))
        provenance.append(dict(pair=p["pair"],origin=sources[p["pair"]],repeated_details_a=values[0],repeated_details_b=values[1]))
    write_rows(out/"material_provenance.csv",provenance)
    effects=read_rows(out/"pair_effects.csv");result=[];states=[];state_summary=[]
    for stage,size in (("evaluate","7B"),("replicate","1.5B")):
        for pop in ("natural","supplied"):
            block_rows=[r for r in effects if r["stage"]==stage and r["population"]==pop and r["arm"]=="ordinary" and r["screen"]=="True"]
            for field in ("T","B","geometry_rho"):
                blocks=defaultdict(list)
                for row in block_rows:
                    if row.get(field):blocks[row["pair"]].append(float(row[field]))
                for group in ("two_local_writers","original_bank"):
                    vals=[sum(v)/2 for pair,v in blocks.items() if sources[pair]==group and len(v)==2]
                    m,lo,hi=ci(vals)
                    result.append(dict(stage=stage,model=size,population=pop,source=group,metric=field,complete_pairs=len(vals),estimate=m,low=lo,high=hi))
        for path,raw in get_units(out,stage,size):
            u=raw["unit"]
            nv=natural_view(raw,path)
            for pop,post in [("supplied",raw["anchor"]["post"])]+([("natural",nv[1])] if nv is not None else []):
                for site,h in [("pre_answer",raw["anchor"]["pre"]),("after_visible_answer",post)]:
                    h=h.double();unit=torch.nn.functional.normalize(h,dim=1);sim=unit@unit.T
                    gaps=torch.stack([sim[0,1]-sim[0,3],sim[1,0]-sim[1,2],sim[2,3]-sim[2,1],sim[3,2]-sim[3,0]])
                    delta=h[:2]-h[2:]
                    states.append(dict(stage=stage,model=size,population=pop,site=site,layer=21,pair=u["pair"],anchor=u["anchor"],
                        retrieval=float(((gaps>0).double()+.5*(gaps==0)).mean()),
                        cosine_gap=float(gaps.mean()),rms=float(delta.square().mean().sqrt()),
                        cross_product=float((delta[0]*delta[1]).mean())))
    for size in ("7B","1.5B"):
        for pop in ("natural","supplied"):
            for site in ("pre_answer","after_visible_answer"):
                rows=[r for r in states if r["model"]==size and r["population"]==pop and r["site"]==site]
                for metric in ("retrieval","cosine_gap","rms","cross_product"):
                    pairs=defaultdict(list)
                    for r in rows:pairs[r["pair"]].append(r[metric])
                    vals=[sum(v)/2 for v in pairs.values() if len(v)==2]
                    m,lo,hi=ci(vals)
                    state_summary.append(dict(model=size,population=pop,site=site,metric=metric,complete_pairs=len(vals),estimate=m,low=lo,high=hi))
    write_rows(out/"source_sensitivity.csv",result);write_rows(out/"answer_states.csv",states);write_rows(out/"answer_state_summary.csv",state_summary)
    atomic_json(out/"source_sensitivity_receipt.json",dict(seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        scope="Secondary authorship cohorts and state positions. Declared after primary answer generation and before held-out complete-word scoring."))
