"""Compact GPU summaries for report tables and the release audit."""
import gzip
import csv
import re
from .statistics import *
from .common import *
from .blocks import load_arrays,metadata_path
def run():
    anchors=json_at(OUT/"freeze.json")["anchors"];fr=read_rows(OUT/"family_estimates.csv");ef=read_rows(OUT/"anchor_effects.csv")
    gm=read_rows(OUT/"network_metrics.csv");geo=read_rows(OUT/"geometry.csv");free=read_rows(OUT/"unrestricted.csv")
    families=json_at(OUT/"materials.json")
    supplement={"models":{},"panels":[],"time":{},"controls":{}}
    resources=[];cohort=[];state_rows=[]
    for m in ("qwen","phi"):
        ids=[r["family"] for r in fr if r["model"]==m and r["natural"]=="True"]
        fields=["rho","same_pass_rho","cue_geometry_repeat","network_repeat","symmetric_energy","retained_2d","cka"]
        gsum={s:interval([float(tensor([float(r[s]) for r in geo if r["model"]==m and r["family"]==f and r["layer"]==("21" if m=="qwen" else "24") and r[s]]).mean()) for f in ids]) for s in fields}
        reach={}
        for field in ("valid","inside","agrees"):
            reach[field]=interval([float(tensor([r[field]=="True" for r in free if r["model"]==m and r["family"]==f]).mean()) for f in ids])
        reach["agreement_given_panel"]=interval([float(tensor([r["agrees"]=="True" for r in free if r["model"]==m and r["family"]==f and r["inside"]=="True"]).mean()) for f in ids])
        supplement["models"][m]=dict(geometry=gsum,unrestricted=reach)
        for ai in anchors:
            unit=[r for r in ef if r["model"]==m and int(r["anchor"])==ai and r["m"]=="32" and r["family"] in ids]
            supplement["models"][m][f"anchor{ai}"]=dict(D=interval([float(r["D"]) for r in unit]),mass=interval([float(r["mass"]) for r in unit]),raw_D=interval([float(r["raw_D"]) for r in unit]))
        for path in sorted((OUT/"observations"/m).glob("*.json")):
            meta=json_at(path);ai=meta["anchor"];fid=meta["family"];o=meta["observations"]
            bad=[k for k,row in o.items() if not row["anchor"]["matched"]]
            unaligned=any(len({v["anchor"][j] for v in o.values()})!=1 for j in ("question_offset","answer_offset"))
            cohort.append(dict(model=m,family=fid,anchor=ai,stage=meta["split"],matched=meta["matched"],position_failure=unaligned,failed_strings=" ".join(bad),
                               minimum_p_first=min(v["anchor"]["p_first"] for v in o.values()),maximum_p_first=max(v["anchor"]["p_first"] for v in o.values())))
            resources.append(dict(model=m,family=fid,anchor=ai,stage=meta["split"],n=meta["concepts"],
                seconds=float(tensor([v["seconds"] for v in o.values()]).sum()),forwarded_tokens=sum(v["tokens"] for v in o.values()),
                peak_mib=max(v["peak_mib"] for v in o.values())))
            if meta["split"]!="evaluate":continue
            private=[LOCAL/"states"/m/f"{fid}_{ai}_{k}.npz" for k in ("base1","base2","relation1","relation2")]
            if all(p.exists() for p in private):
                h=torch.stack([load_arrays(p)["states"] for p in private])
                norms=(h[2:]-h[:2]).norm(dim=-1).mean(0)
                for l,values in zip(([7,14,21,28] if m=="qwen" else [8,16,24,32]),norms.tolist()):
                    state_rows.append(dict(model=m,family=fid,anchor=ai,layer=l,context=values[0],answer=values[1],terminator=values[2],cue_centroid=values[3]))
    if state_rows:write_rows(OUT/"state_distances.csv",state_rows)
    state_rows=read_rows(OUT/"state_distances.csv")
    for m in ("qwen","phi"):
        ref=[r for r in state_rows if r["model"]==m and r["layer"]==("21" if m=="qwen" else "24")]
        supplement["models"][m]["exact_state_distances"]={k:interval([float(tensor([float(r[k]) for r in ref if r["family"]==fid]).mean()) for fid in sorted({r["family"] for r in ref})]) for k in ("context","answer","terminator","cue_centroid")}
    write_rows(OUT/"resources.csv",resources);write_rows(OUT/"cohort.csv",cohort)
    for m in (32,64,128,256):
        sel=[r for r in ef if r["model"]=="qwen" and int(r["anchor"])==anchors[0] and int(r["m"])==m]
        row=dict(m=m,families=len(sel),D=interval([float(r["D"]) for r in sel]),mass=interval([float(r["mass"]) for r in sel]))
        fams={v["family"] for v in sel}
        comp=[v for v in ef if v["model"]=="qwen" and v["family"] in fams and int(v["anchor"])==anchors[0] and int(v["m"])==32]
        row["same_families_32"]=interval([float(r["D"]) for r in comp])
        for arm in ("relation","order"):
            gr=[r for r in gm if r["model"]=="qwen" and int(r["anchor"])==anchors[0] and int(r["m"])==m and r["arm"]==arm]
            row[arm]={k:interval([float(r[k]) for r in gr]) for k in gr[0] if k not in ("family","model","anchor","m","arm")}
        supplement["panels"].append(row)
    ctr=read_rows(OUT/"controls.csv")
    for tag in ("list","scrambled","neutral_end"):
        o={r["family"]:float(r["T"]) for r in ctr if r["control"]=="ordinary"}
        supplement["controls"]["ordinary_minus_"+tag]=interval([o[r["family"]]-float(r["T"]) for r in ctr if r["control"]==tag])
    with gzip.open(OUT/"temporal_forecasts.csv.gz","rt") as stream:rows=[r for r in csv.DictReader(stream) if r["mode"]=="schedule" and r["forecast"]=="equal"]
    changes=read_rows(OUT/"temporal_paths.csv")
    for kind in ("ordinary","controlled"):
        sub=[r for r in rows if r["kind"]==kind]
        ids=sorted({r["family"] for r in sub})
        def outcome(fid,s,t):return float(next(r["target"] for r in sub if r["family"]==fid and r["schedule"]==s and int(r["turn"])==t))
        d=dict(shared_final_eight=interval([outcome(fid,"abrupt",16)-outcome(fid,"repeat",16) for fid in ids]),
               before_shared_ending=interval([outcome(fid,"abrupt",8)-outcome(fid,"repeat",8) for fid in ids]),
               washout=interval([outcome(fid,"washout",16)-outcome(fid,"washout",8) for fid in ids]),points=len(sub),matched=sum(r["natural"]=="True" for r in sub))
        for field in ("largest_jump","change_variance"):
            d[field]=interval([float(tensor([float(r[field]) for r in changes if r["kind"]==kind and r["family"]==fid]).mean()) for fid in ids])
        supplement["time"][kind]=d
    supplement["resources"]=dict(measured_hours=float(tensor([r["seconds"] for r in resources]).sum()/3600),
        measured_forwarded_tokens=sum(r["forwarded_tokens"] for r in resources),max_mib=max(r["peak_mib"] for r in resources),
        temporal_worker_seconds=float(tensor([json_at(path)["seconds"] for path in (OUT/"time").glob("*/complete.json")]).sum()))
    atomic_json(OUT/"supplement.json",supplement)
