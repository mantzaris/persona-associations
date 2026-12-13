"""Post-lock descriptive diagnostics. No held-out retuning or model inference."""
import fcntl
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/"src"),str(root/".local/python")]
from persona_associations.device import isolate

def main():
    from phase2.common import OUT,OLD,FIG,NET,GPU,SEED,json_at,read_rows,write_rows,atomic_json
    from phase2.statistics import tensor,interval
    from phase2.blocks import load_arrays,unit_path
    from phase2.common import dump_gz
    from persona_associations.graphs import association,offdiag
    from phase2.archive import archive_data
    from phase2.network import leading_union
    from phase2.drawing import graph,save,INK
    import matplotlib.pyplot as plt
    import torch
    import networkx as nx
    import numpy as np
    lock=json_at(OUT/"freeze.json");evid={};out=[]
    for m in ("qwen","phi"):
        for f in json_at(OUT/"materials.json"):
            if f["split"]!="evaluate":continue
            records=[json_at(OUT/"observations"/m/(f["id"]+"_"+str(ai)+".json")) for ai in lock["anchors"]]
            if not all(r["matched"] for r in records):continue
            acc={k:[] for k in ("base","relation","order")}
            for rec in records:
                for v,x in rec["observations"].items():
                    q=x["binding"];pick=int(tensor(q["logp"]).argmax());acc[v[:-1]].append(pick==q["correct"])
            vals={k:float(tensor(a).mean()) for k,a in acc.items()}
            out.append(dict(model=m,family=f["id"],**vals,balanced=float(tensor([vals["base"],vals["relation"]]).mean())))
        evid[m]={k:interval([r[k] for r in out if r["model"]==m]) for k in ("base","relation","order","balanced")}
    write_rows(OUT/"binding_by_arm.csv",out);atomic_json(OUT/"binding_balance.json",evid)
    choices = [{row["key"]: int(row["yes"]) for row in read_rows(OUT/f"review_{model}.csv")}
               for model in ("qwen","phi")]
    adjudicator = {r["key"]: int(r["yes"]) for r in json_at(OUT/"review_conflicts.json")["verdicts"]}
    choices.append({key: (a if a == choices[1][key] else adjudicator[key]) for key,a in choices[0].items()})
    review = {}
    for label,votes in zip(("qwen","phi","adjudicated"),choices):
        settings = [f for f in json_at(OUT/"materials.json") if f["split"]=="evaluate"]
        unambiguous = tensor([[votes[f["id"]+"/"+v] for v in f["versions"]] for f in settings]).bool()
        distant = ~tensor([votes[f["id"]+"/distance"] for f in settings]).bool()
        review[label] = dict(families=len(settings), scripts=len(settings)*6,
                             unambiguous_scripts=int(unambiguous.sum()), all_six_unambiguous=int(unambiguous.all(1).sum()),
                             distant_settings=int(distant.sum()), joint=int((distant & unambiguous.all(1)).sum()))
    atomic_json(OUT/"review_sensitivity.json",review)
    sensitivity=[];massrows=[];coverage=[];settings=json_at(OUT/"materials.json");words=json_at(OUT/"panel.json")
    for model in ("qwen","phi"):
        dev=[f for f in settings if f["split"]=="develop"]
        ref=torch.stack([association(load_arrays(unit_path(model,f["id"],ai,"base"+str(v)))["logp"][:32,:32])[1] for f in dev for ai in lock["anchors"] for v in (1,2)]).mean(0)
        mask=offdiag(32)
        weight={"all":mask.double(),"development_share":ref,"top5":leading_union(ref,ref,5).double(),"top10":leading_union(ref,ref,10).double()}
        for f in (f for f in settings if f["split"]=="evaluate"):
            records=[json_at(OUT/"observations"/model/(f["id"]+"_"+str(ai)+".json")) for ai in lock["anchors"]];natural=all(r["matched"] for r in records)
            terms={k:[] for k in weight}
            for meta in records:
                ai=meta["anchor"];lpk=[]
                for lab in ("base1","relation1","order1","base2","relation2","order2"):
                    o=meta["observations"][lab];raw=load_arrays(unit_path(model,f["id"],ai,lab))["logp"];lpk.append(raw[:32,:32])
                    coverage.append(dict(model=model,family=f["id"],anchor=ai,arm=lab[:-1],rewrite=lab[-1],exact=o["anchor"]["matched"],start=o["anchor"]["answer_offset"],p_first=o["anchor"]["p_first"],first_margin=o["anchor"]["first_margin"]))
                    for n in (32,64,128,256):
                        if n>len(raw):continue
                        m=raw[:n,:n].double().exp().masked_fill(~offdiag(n),0).sum(1).tolist()
                        massrows.extend(dict(model=model,family=f["id"],anchor=ai,variant=lab,m=n,cue=w,nonself_complete_mass=v) for w,v in zip(words,m))
                r=association(torch.stack(lpk))[0].reshape(2,3,32,32);diff=r[:,1:]-r[:,:1]
                prod=diff[0]*diff[1];delta=prod[0]-prod[1]
                for k,w in weight.items():terms[k].append((delta*w).sum()/w.sum())
            sensitivity.append(dict(model=model,family=f["id"],natural=natural,**{k:float(torch.stack(v).mean()) for k,v in terms.items()}))
    write_rows(OUT/"weight_sensitivity.csv",sensitivity);dump_gz(OUT/"panel_mass_by_cue.csv.gz",massrows);write_rows(OUT/"anchor_by_condition.csv",coverage)
    atomic_json(OUT/"weight_intervals.json",{m:{k:interval([r[k] for r in sensitivity if r["model"]==m and r["natural"]]) for k in ("all","development_share","top5","top10")} for m in ("qwen","phi")})
    # Descriptive follow-up: distinguish movement within one wording from recurrence across wordings.
    energy_rows = read_rows(OUT/"anchor_effects.csv")
    family_rows = read_rows(OUT/"family_estimates.csv")
    movement = {}
    for model in ("qwen","phi"):
        eligible = [r for r in family_rows if r["model"] == model and r["natural"] == "True"]
        ids = [r["family"] for r in eligible]
        subject = {}
        for arm in ("relation","order"):
            rms, agreement = [], []
            for fid in ids:
                selected = [r for r in energy_rows if r["model"] == model and r["family"] == fid and r["m"] == "32"]
                assert len(selected) == 2
                mean_energy = tensor([float(r[arm+"_energy"]) for r in selected]).mean()
                product = tensor([float(r[arm]) for r in selected]).mean()
                rms.append(mean_energy.sqrt())
                agreement.append(product / mean_energy if mean_energy > 0 else mean_energy.new_tensor(float("nan")))
            subject[arm] = dict(single_rewrite_rms=interval(torch.stack(rms)),
                                cross_rewrite_fraction=interval(torch.stack(agreement)))
        d = tensor([float(r["D"]) for r in eligible])
        removed = (d.sum()-d)/(len(d)-1)
        rules = {label: interval([float(r["D"]) for r in eligible if int(r["family"][1:])%2 == parity])
                 for parity,label in ((0,"adjacent"),(1,"outer_inner"))}
        movement[model] = dict(arms=subject, by_rule=rules,
                               leave_one_out_min=float(removed.min()), leave_one_out_max=float(removed.max()))
    atomic_json(OUT/"rewrite_movement.json",movement)
    forecasts=read_rows(OUT/"behavior_forecasts.csv")
    losses={}
    for model in ("qwen","phi"):
        losses[model]={}
        for outcome in ("open","closed"):
            subset=[r for r in forecasts if r["model"]==model and r["outcome"]==outcome and r["natural"]=="True"]
            losses[model][outcome]={name:interval([float(r["loss"]) for r in subset if r["forecast"]==name]) for name in ("zero","lexical","recency","signed","hidden","network","combined")}
    atomic_json(OUT/"behavior_losses.json",losses)
    # Toy vectors isolate the mathematical conditions on the cross-rewrite estimator.
    gen=torch.Generator(device=GPU).manual_seed(SEED+192)
    sample=lambda:torch.randn(4096,128,device=GPU,generator=gen,dtype=torch.double)
    signal=.2*sample();extra=.3*sample();e1,e2,o1,o2=[sample() for _ in range(4)]
    order=((signal+o1)*(signal+o2)).mean(1)
    sims={}
    for label,first,second in (("matched_order_only",signal,signal),("added_relation",signal+extra,signal+extra),
            ("added_shared_positional_nuisance",signal+extra,signal+extra),("reversed_extra",signal+extra,signal-extra)):
        effects=((first+e1)*(second+e2)).mean(1)-order
        sims[label]=dict(mean=float(effects.mean()),monte_carlo_se=float(effects.std()/len(effects)**.5))
    atomic_json(OUT/"theory_phase2.json",dict(simulated_families=4096,coordinates=128,noise_sd=1.0,extra_sd=.3,scenarios=sims))
    means={}
    for case in json_at(OUT/"atlas_cases.json"):
        means[case["id"]]=[dict(target=e["target"],A=float(tensor([e["A1"],e["A2"]]).mean()),B=float(tensor([e["B1"],e["B2"]]).mean()),repeat=bool(torch.prod(tensor([e["B1"],e["B2"]])-tensor([e["A1"],e["A2"]]))>0)) for e in case["edges"]]
    atomic_json(OUT/"case_readouts.json",means)
    # A common change scale shows what the role-preserving order edit does in the same case.
    first_anchor = lock["anchors"][0]
    from phase2.atlas import getlogs
    from phase2.export import export
    from phase2.materials import ANCHORS
    nodes64 = [dict(id=row["id"], label=row["label"], community=int(row["community"]),
                    **{k:float(row[k]) for k in ("x","y","incoming","pagerank","entropy_nats")})
               for row in read_rows(NET/"panel64_nodes.csv")]
    raw64 = getlogs("E08", first_anchor, 64)
    residual64, share64, _ = association(raw64)
    export("E08_64", words[:64], nodes64, share64,
           dict(model="Qwen2.5-7B-Instruct", anchor=ANCHORS[first_anchor][0], answer=ANCHORS[first_anchor][1],
                topic_A="original partnerships", topic_B="changed partnerships",
                source="E08 first registered anchor. All six measured histories archived in measurements/qwen."),
           residual64, raw64)
    panel = words[:32]
    layouts = read_rows(NET / "panel32_nodes.csv")
    coords = [[float(x["x"]), float(x["y"])] for x in layouts]
    groups = [int(x["community"]) for x in layouts]
    strength = [float(x["incoming"]) for x in layouts]
    mean_arms = {}
    for arm in ("base", "relation", "order"):
        history_logs = torch.stack([load_arrays(unit_path("qwen", "E08", first_anchor, arm + str(v)))["logp"][:32, :32] for v in (1, 2)])
        mean_arms[arm] = association(history_logs)[1].mean(0)
    changes = [mean_arms[arm] - mean_arms["base"] for arm in ("relation", "order")]
    display = leading_union(changes[0].abs(), changes[1].abs(), 2)
    scale = max(float(x.abs().max()) for x in changes)
    if scale == 0:
        scale = 1.0
    dump_gz(NET/"E08_edit_changes.csv.gz", [
        dict(cue=panel[i], target=panel[j], partner_minus_base=float(changes[0][i,j]),
             order_minus_base=float(changes[1][i,j]), displayed=bool(display[i,j]))
        for i,j in torch.nonzero(offdiag(32)).tolist()])
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))
    fig.subplots_adjust(left=.01, right=.99, top=.91, bottom=.11, wspace=.04)
    for ax,delta,title in zip(axes, changes, ("Changing partners", "Changing order while keeping partners")):
        graph(ax, panel, coords, groups, strength, (delta/scale).tolist(), display.tolist(), difference=True)
        ax.set_title(title, loc="left", fontsize=15, color=INK)
    fig.text(.025,.036,f"Teal gain  •  rust loss     |     {int(display.sum())} of 992 links     |     Largest absolute change on the shared scale: {100*scale:.2f} percentage points.",color=INK,fontsize=11)
    save(fig,FIG/"paired_edit_changes")
    names,blocks=archive_data();pooled=torch.stack(list(blocks.values())).mean((0,1))
    keep=leading_union(pooled,pooled,5);strength=pooled.sum(0).tolist()
    nodes=read_rows(NET/"legacy32_layout.csv");groups=[int(x["community"]) for x in nodes]
    g=nx.Graph();g.add_nodes_from(range(32));p=pooled.tolist()
    for i in range(32):
        for j in range(i):g.add_edge(i,j,weight=(p[i][j]+p[j][i])**.55+.0001)
    spring=nx.spring_layout(g,seed=SEED,iterations=300,weight="weight",k=.35)
    x=np.array([spring[i] for i in range(32)]);x-=.5*(x.max(0)+x.min(0));x/=abs(x).max()
    for _ in range(100):
        d=x[:,None]-x[None,:];length=np.sqrt((d*d).sum(-1)).clip(1e-9)
        x+=.18*(d/length[:,:,None]*np.maximum(.22-length,0)[:,:,None]).sum(1)
    x-=.5*(x.max(0)+x.min(0));x/=abs(x).max()
    write_rows(NET/"legacy32_spring_layout.csv",[dict(node=n,x=float(pt[0]),y=float(pt[1])) for n,pt in zip(names,x)])
    fig,axes=plt.subplots(1,2,figsize=(14,6));fig.subplots_adjust(left=.01,right=.99,top=.90,bottom=.10,wspace=.03)
    for ax,coords,title in zip(axes,([[float(n["x"]),float(n["y"])] for n in nodes],x.tolist()),("ForceAtlas2","Fruchterman–Reingold")):
        graph(ax,names,coords,groups,strength,p,keep.tolist());ax.set_title(title,loc="left",color=INK)
    fig.text(.02,.025,"The same pooled 32-concept graph, 160 directed arrows, communities and visual scales. Only the layout algorithm changes.",color=INK)
    save(fig,FIG/"layout_sensitivity")
if __name__=="__main__":
    with (root/".local/ada.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        isolate()
        import torch
        with torch.inference_mode():main()
