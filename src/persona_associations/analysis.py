"""Clustered inference and export from verified local units."""
from collections import defaultdict
import csv
import gzip
import itertools
import json
import math
from pathlib import Path
import time
import torch

from .experiment import load_unit,measurement_digest
from .graphs import association,offdiag,rank_corr
from .io import ROOT,atomic_json,digest,read_rows,settings,write_rows
from .populations import natural_view
from .prediction import fit
from .stimuli import BANK,panel
from .summaries import GPU,Pool,asnum,block

CFG=settings()
GEN=torch.Generator(device=GPU).manual_seed(CFG["seed"]+743)


def vector(values):
    return torch.as_tensor(values,dtype=torch.double,device=GPU)


def ci(x,draws=None):
    x=vector(x)
    if x.numel()==0:
        return None,None,None
    if x.numel()==1:
        return float(x.mean()),None,None
    ix=torch.randint(len(x),(draws or CFG["draws"],len(x)),generator=GEN,device=GPU)
    lo,hi=torch.quantile(x[ix].mean(-1),vector([.025,.975])).tolist()
    return float(x.mean()),lo,hi


def grouped(rows,field,require=1):
    groups=defaultdict(list)
    for row in rows:
        if row.get(field) is not None:
            groups[row["pair"]].append(float(row[field]))
    return {k:sum(v)/len(v) for k,v in groups.items() if len(v)>=require}


def get_units(out,stage,size):
    index=out/f"index_{stage}_{size}.json"
    if not index.exists():
        return
    idx=json.loads(index.read_text())
    for name in idx["units"]:
        path=ROOT/idx["folder"]/(name+".pt")
        d=load_unit(path)
        if d is None:
            raise RuntimeError(f"Missing or corrupt {path}")
        yield path,d


def baseline(out,size,full=False):
    direction=[]
    for _,d in get_units(out,"develop",size):
        if d["unit"]["arm"]=="controlled":
            s=d["anchor"]["post"].double()
            direction.append((s[:2]-s[2:]).mean(0))
    if size=="1.5B" and not direction:
        direction=[]
        for _,d in get_units(out,"pilot",size):
            if d["unit"]["arm"]=="controlled":
                h=d["anchor"]["post"].double()
                direction.append((h[:2]-h[2:]).mean(0))
    if not direction:
        raise RuntimeError("Missing independent controlled calibration")
    v=torch.stack(direction).mean(0)
    ref=None
    for path,d in get_units(out,"pilot",size):
        if d["unit"]["arm"]=="reset":
            measured=load_unit(path.with_name(path.stem+".words.supplied.pt"))["logp"][0] if full else d["profiles"][0]["logp"]
            ref=association(measured.double())[1]
    return v/v.norm().clamp_min(1e-15),ref


def review_filters(out):
    rows=read_rows(out/"review_decisions.csv")
    okitems={sp:[i for i,(cue,*_) in enumerate(items) if any(r["key"]==f"item/{sp}/{cue}" and r["yes"]=="1" for r in rows)]
                        for sp,items in BANK["choices"].items()}
    quart={name:[i for i in range(8) if any(r["key"]==f"quartet/{name}/{i}" and r["yes"]=="1" for r in rows)]
                       for name in BANK["panels"]}
    eligible={}
    blocked=defaultdict(set)
    for r in rows:
        if r["kind"] not in ("distance","anchor"):
            continue
        flagged=r["yes"]=="1" or r.get("lexical")=="True"
        if not flagged:
            continue
        if r["bank"]=="choices" and int(r["group"]) not in okitems[r["split"]]:
            continue
        key=(r["pair"] if r["kind"]=="distance" else (r["split"],int(r["anchor"])))
        blocked[key].add(r["bank"])
    for sp,prefix,n in (("pilot","P",4),("develop","D",16),("evaluate","E",32)):
        for i in range(1,n+1):
            pair=f"{prefix}{i:02}"
            for name in BANK["panels"]:
                for a in range(2):
                    bans=blocked[pair]|blocked[(sp,a)]
                    eligible[(pair,a,name)]=not {name,"choices"} & bans
    selected=out/"screened_materials.json"
    if selected.exists():
        conflicts=defaultdict(set)
        for v in read_rows(out/"candidate_decisions.csv"):
            if v["bank"]=="choices" and int(v["group"]) not in okitems["evaluate"]:continue
            if v["yes"]=="1" or v["lexical"]=="True":conflicts[v["topic_id"]].add(v["bank"])
        for m in json.loads(selected.read_text()):
            ids=m["source_ids"]
            for name in BANK["panels"]:
                for a in (0,1):
                    eligible[(m["pair"],a,name)]=(eligible[(ids[0],a,name)] if len(ids)==1 else not bool({name,"choices"}&(conflicts[ids[0]]|conflicts[ids[1]]|blocked[("evaluate",a)])))
    return rows,okitems,quart,eligible


def empty_tables():
    return {k:[] for k in ("pair_effects","layer_profiles","retention","exclusions","choice_scores","forecasts",
                 "resources","word_audit","node_displacement","example_edges","anchor_steps","estimates","layer_bands",
                 "network_spectrum","anchor_diagnostics","geometry_coordinates","geometry_examples","review_sensitivity","label_null","anchor_examples","quartet_scores","joint_uncertainty")}


def gather(out,stages,models,filters=None,examples=False,full=False):
    tables=empty_tables()
    feats=defaultdict(list)
    records=[]
    if filters: _,okitems,quart,eligible=filters
    for size in models:
        direction,neutral=baseline(out,size,full)
        pool=Pool(size)
        second_neutral=None
        if "second" in stages:
            for path,case in get_units(out,"second",size):
                if case["unit"]["arm"]=="reset":
                    gold=load_unit(path.with_name(path.stem+".words.supplied.pt"))["logp"][0] if full else case["profiles"][0]["logp"]
                    second_neutral=association(gold.double())[1]
        reference=None
        if examples and size=="7B":
            for _,case in get_units(out,"pilot",size):
                if case["unit"]["arm"]=="reset":
                    reference=principal_coordinates(case["profiles"][0]["g"][3])[0]
        for stage in stages:
            for path,d in get_units(out,stage,size):
                u=d["unit"]; a=d["anchor"]; sp=u["split"]; pair=u["pair"]; arm=u["arm"]; name=u["panel"]
                base=dict(stage=stage,model=size,arm=arm,pair=pair,anchor=u["anchor"],panel=name)
                approved=eligible.get((pair,u["anchor"],name),True) if filters else True
                keep_items=okitems[sp] if filters else list(range(len(BANK["choices"][sp])))
                keep_q=quart[name] if filters else list(range(8))
                nview=natural_view(d,path)
                reason="matched" if nview else a["reason"]
                status=dict(**base,reason=reason,canonical_reason=a["reason"],screen=bool(approved),
                     min_length=min(a["lengths"]),max_length=max(a["lengths"]),exact_canonical=sum(a["correct"]),
                     all_agree=len({tuple(o["ids"]) for o in a["outputs"]})==1,natural_answer=nview[2] if nview else "",
                     unrestricted_correct=sum(o["terminated"] and o["text"] in ({u["answer"],u["answer"]+"."} if u["answer"] in {"Yes","No","North"} else {u["answer"]}) for o in a["outputs"]))
                tables["retention"].append(status)
                if examples:
                    for j,(steps,ans) in enumerate(zip(a["steps"],a["outputs"])):
                        for t,v in enumerate(steps):
                            js_values={f"js_to_{k}":a["js"][t].get(f"{min(j,k)}-{max(j,k)}") for k in range(4) if k!=j}
                            tables["anchor_diagnostics"].append(base|v|js_values|dict(history=("A1","A2","B1","B2")[j],
                                step=t,ended=ans["terminated"],correct=a["correct"][j],question_position=a["question_positions"][j],
                                answer_position=a["lengths"][j],natural_reason=reason))
                if reason!="matched" or not approved:
                    tables["exclusions"].append(status)
                tables["resources"].append(base|d["resources"]|{"local_bytes":path.stat().st_size})
                for audit in d["audit"]:
                    tables["word_audit"].append(base|{k:v for k,v in audit.items() if k!="free"}|{"one_word":bool(audit["terminated"] and len(audit["free"].strip().split())==1)})
                if examples and arm=="ordinary" and pair in CFG["example_order"] and u["anchor"]==0 and size=="7B" and name=="primary":
                    for label,steps,o in zip(("A1","A2","B1","B2"),a["steps"],a["outputs"]):
                        tables["anchor_examples"].append(base|dict(history=label,question=u["question"],text=o["text"],topic=u["topics"][0 if label[0]=="A" else 1],
                            first_detail=u["details"][label][0],tokens=" ".join(map(str,o["ids"]))))
                        for j,v in enumerate(steps):
                            tables["anchor_steps"].append(base|dict(history=label,step=j,js_pass1=a["js"][j].get("0-2"))|v)
                views=[("supplied",d["profiles"],a["post"])]
                if nview: views.append(("natural",nview[0],nview[1]))
                reused={}
                full_stats={}
                for pop,profiles,post in views:
                    meta=base|dict(population=pop,screen=bool(approved))
                    if id(profiles) not in reused:
                        inputs=profiles
                        data_for_stats=d
                        if full:
                            suffix="natural" if pop=="natural" and a["reason"]!="matched" else "supplied"
                            file=path.with_name(path.stem+".words."+suffix+".pt")
                            packed=load_unit(file)
                            if packed is None:raise RuntimeError(f"Missing complete word probabilities: {file}")
                            inputs=[dict(p,logp=x) for p,x in zip(profiles,packed["logp"])]
                            if packed["anchor_stats"]:
                                data_for_stats=dict(d,anchor=d["anchor"]|packed["anchor_stats"])
                            tables["resources"].append(base|dict(stage="word_"+stage,seconds=packed["seconds"],allocated_mib=packed["allocated_mib"],reserved_mib=packed["reserved_mib"],forward_tokens=packed["forward_tokens"],local_bytes=file.stat().st_size))
                        stats,ls,f,detail=block(data_for_stats,inputs,post,pool,direction,neutral if name=="primary" else second_neutral,keep_q,keep_items)
                        if full:
                            from .graphs import cross_effect,residual
                            token=residual(torch.stack([p["logp"] for p in profiles]))
                            stats["token_T"]=float(cross_effect(token,offdiag(token.shape[-1])))
                        reused[id(profiles)]=(stats,ls,f,detail)
                    stats,ls,f,detail=reused[id(profiles)]
                    row=meta|stats
                    if pop=="natural" and a["reason"]!="matched":
                        row.update(factual=None,near_logodds=None)
                    tables["pair_effects"].append(row)
                    tables["layer_profiles"].extend(meta|v for v in ls)
                    feats[(size,name,pop,stage,arm)].append(f|{"meta":meta,"row":row})
                    if not examples:
                        continue
                    for j,p in enumerate(profiles):
                        eigen=detail["eigenvalues"][j].tolist()
                        tables["network_spectrum"].append(meta|dict(history=("A1","A2","B1","B2")[j],
                              **{f"eigenvalue_{k}":v for k,v in enumerate(eigen,1)}))
                        for choice in p["choices"]:
                            tables["choice_scores"].append(meta|dict(history=("A1","A2","B1","B2")[j],cue=choice["cue"],order=choice["order"],score=choice["score"],terminated=choice["terminated"]))
                        for qi,v in enumerate(detail["q"][j].tolist()):
                            tables["quartet_scores"].append(meta|dict(history=("A1","A2","B1","B2")[j],quartet=qi,q=v))
                    if size=="7B" and arm=="ordinary" and pair in CFG["example_order"] and u["anchor"]==0 and name=="primary" and pop=="natural":
                        nodes=panel(name)
                        for hidx,history in enumerate(("A1","A2","B1","B2")):
                            matrix=detail["g"][hidx,3].double()
                            coords,fraction=principal_coordinates(matrix)
                            left,_,right=torch.linalg.svd(coords.T@reference)
                            coords=coords@(left@right)
                            for i,w in enumerate(nodes):
                                tables["geometry_coordinates"].append(meta|dict(history=history,i=i,node=w,x=float(coords[i,0]),y=float(coords[i,1]),fraction=float(fraction)))
                            for i,j in itertools.combinations(range(len(nodes)),2):
                                tables["geometry_examples"].append(meta|dict(history=history,i=i,j=j,normalized_squared_distance=float(-matrix[i,j])))
                        rr,pp=detail["r"].tolist(),detail["p"].tolist()
                        for i,node in enumerate(nodes):
                            tables["node_displacement"].append(meta|dict(node=node,rms=float(detail["shift"][i])))
                            for j,target in enumerate(nodes):
                                if i==j: continue
                                edge=dict(cue=node,target=target,i=i,j=j)
                                for r,key in enumerate(("A1","A2","B1","B2")):
                                    edge["P_"+key]=pp[r][i][j]; edge["R_"+key]=rr[r][i][j]
                                tables["example_edges"].append(meta|edge)
                    if stage in ("evaluate","replicate") and name=="primary" and arm=="ordinary" and pop=="natural":
                        records.append((meta,detail["geom_delta"][:,3].clone(),detail["r_delta"].clone()))
        del pool
    return tables,feats,records


def principal_coordinates(negative_squared_distances):
    matrix=negative_squared_distances.double()
    gram=(matrix-matrix.mean(0)-matrix.mean(1,keepdim=True)+matrix.mean())/2
    eigenvalues,basis=torch.linalg.eigh(gram)
    positive=eigenvalues.clamp_min(0)
    indices=[-1,-2]
    return basis[:,indices]*positive[indices].sqrt(), positive[indices].sum()/positive.sum().clamp_min(1e-14)


def calibrate(out,full=False):
    ts,f,_=gather(out,["pilot","develop"],["7B","1.5B"],filters=review_filters(out) if full else None,full=full)
    result={}
    for size in ("7B","1.5B"):
        rr=[r for r in ts["retention"] if r["model"]==size and r["arm"]=="ordinary" and r["stage"]=="pilot"]
        choice=[r["choice_valid"] for r in ts["pair_effects"] if r["model"]==size and r["population"]=="supplied" and r["arm"]=="ordinary" and r["stage"]=="pilot"]
        audit=[r for r in ts["word_audit"] if r["model"]==size]
        positive=[r["near_logodds"] for r in ts["pair_effects"] if r["model"]==size and r["population"]=="supplied" and r["arm"]=="ordinary" and r["near_logodds"] is not None]
        result[size]=dict(pilot_attempts=len(rr),pilot_natural=sum(r["reason"]=="matched" for r in rr),choice_valid=float(vector(choice).mean()),
                      word_audit_n=len(audit),word_rank=float(vector([r["rank"] for r in audit]).median()),
                      free_in_panel=float(vector([r["in_panel"] for r in audit]).mean()),near_logodds=float(vector(positive).mean()))
    dev=f[("7B","primary","natural","develop","ordinary")]
    train=[v for v in dev if sum(x["pair"]==v["pair"] for x in dev)==2]
    if len(train)<6: raise ValueError("Too few matched development pairs for calibration")
    fitted=fit(train,train)
    _,oof,models=fitted
    target=torch.cat([v["y"] for v in train]); loss=(oof["simple"]-target).square()
    gain=loss-(oof["graph"]-target).square()
    b=[float(v) for v in gain.reshape(-1,4).mean(1)]
    t=list(grouped([v["row"] for v in train],"T",2).values())
    n=len(t); sd_t=float(vector(t).std()); sd_b=float(vector(b).std()); loss0=float(loss.mean())
    min_b=.05*loss0
    def power(values,delta,k):
        v=vector(values); v=v-v.mean()+delta
        ix=torch.randint(len(v),(2000,k),generator=GEN,device=GPU)
        draws=v[ix]
        return float((draws.mean(1)>1.96*draws.std(1)/math.sqrt(k)).double().mean())
    result["development"]=dict(pairs=n,attempted=16,sd_T=sd_t,sd_B=sd_b,baseline_loss=loss0,
            target_B=min_b,required_T=math.ceil((2.8*sd_t/.0025)**2),
            required_B=math.ceil((2.8*sd_b/min_b)**2) if sd_b>1e-12 and min_b>0 else None,
            power_T_32=power(t,.0025,32),power_B_32=(power(b,min_b,32) if sd_b>1e-12 else None),
            anchor_JS_cut=float(vector([v["row"]["max_anchor_JS"] for v in train]).median()),
            model_cv=models)
    resources=[]
    for size,stage in itertools.product(("7B","1.5B"),("pilot","develop")):
        rr=[r for r in ts["resources"] if r["stage"]==stage and r["model"]==size and r["arm"]=="ordinary"]
        if rr:
            seconds=vector([r["seconds"] for r in rr])
            resources.append(dict(size=size,stage=stage,n=len(rr),p50=float(seconds.median()),p90=float(seconds.quantile(.9)),
                mean_bytes=sum(r["local_bytes"] for r in rr)/len(rr),max_allocated=max(r["allocated_mib"] for r in rr)))
    result["workload"]=resources
    atomic_json(out/("calibration_words.json" if full else "calibration.json"),result)
    print(json.dumps({k:{i:j for i,j in v.items() if i!="model_cv"} for k,v in result.items() if isinstance(v,dict)}),flush=True)


def perm_sign(values):
    x=vector(values);n=len(x)
    if not n:return None
    if n<=16:
        mask=(torch.arange(2**n,device=GPU)[:,None]>>torch.arange(n,device=GPU))%2
        return float((((mask*2-1)*x).mean(1)>=x.mean()-1e-14).double().mean())
    mask=torch.randint(2,(CFG['draws'],n),generator=GEN,device=GPU)
    return float((1+(((mask*2-1)*x).mean(1)>=x.mean()).sum())/(len(mask)+1))


def select_complete(rows,screen,required=2):
    if screen:
        rows=[r for r in rows if r['screen']]
    counts=defaultdict(set)
    for r in rows:counts[r['pair']].add(r['anchor'])
    return [r for r in rows if len(counts[r['pair']])>=required]


def attach_forecasts(tables,features):
    models={}
    for (size,panel_name,pop,stage,arm),rows in list(features.items()):
        if stage not in ('evaluate','replicate','second') or arm!='ordinary':continue
        train=features.get((size,'primary',pop,'develop','ordinary'),[])
        complete=select_complete([r['meta'] for r in train],False)
        train=[r for r in train if r['meta'] in complete]
        if not rows or len(set(r['pair'] for r in train))<3:continue
        fitted=fit(train,rows)
        pred,_,choices=fitted
        models['/'.join([size,panel_name,pop,stage])]=dict(training_pairs=len({v['pair'] for v in train}),models=choices,
            training_panel='primary',test_panel=panel_name)
        for i,v in enumerate(rows):
            t=v['y']; meta=v['meta']; row=v['row']; losses={}
            for model,ys in pred.items():
                yhat=ys[2*i:2*i+2]; losses[model]=float((t-yhat).square().mean())
                row['mse_'+model]=losses[model]; row['mae_'+model]=float((t-yhat).abs().mean())
                for j in (0,1):
                    tables['forecasts'].append(meta|dict(predictor=model,source_pass=j+1,target_pass=2-j,observed=float(t[j]),prediction=float(yhat[j]),training='development grouped by topic'))
            row['B']=losses['simple']-losses['graph']; row['B_zero']=losses['zero']-losses['graph']
            if v['yvalid'] is not None:
                valid=v['yvalid'];simple=pred['simple'][2*i:2*i+2];graph=pred['graph'][2*i:2*i+2]
                row['valid_only_B']=float(((valid-simple).square()-(valid-graph).square()).mean())
            v['simple_pred']=pred['simple'][2*i:2*i+2];v['graph_pred']=pred['graph'][2*i:2*i+2]
    return models


def forecast_diagnostics(out,tables):
    summaries=[]
    grouped_forecasts=defaultdict(list)
    for r in tables['forecasts']:
        grouped_forecasts[(r['stage'],r['model'],r['population'],r['predictor'])].append(r)
    for (stage,size,pop,kind),all_rows in grouped_forecasts.items():
        rows=select_complete(all_rows,True)
        if not rows:continue
        x=vector([r['prediction'] for r in rows]);y=vector([r['observed'] for r in rows])
        dx=x-x.mean();dy=y-y.mean();den=dx@dx
        slope=float((dx@dy)/den) if den>1e-14 else None
        summaries.append(dict(stage=stage,model=size,population=pop,predictor=kind,
            pairs=len({r['pair'] for r in rows}),passes=len(x),mean_prediction=float(x.mean()),mean_observed=float(y.mean()),
            calibration_slope=slope,intercept=float(y.mean()-slope*x.mean()) if slope is not None else None,
            prediction_sd=float(x.std()),observed_sd=float(y.std()),mae=float((y-x).abs().mean())))
    write_rows(out/'forecast_calibration.csv',summaries)


def uncertainty(tables,features,out):
    metrics=('T','token_T','weighted_T','rank_T','dispersion_T','retrieval','geometry_rho','geometry_T21','cosine_T21','B','B_zero','valid_only_B','mse_simple','mse_graph','mse_answer','mse_extended','mse_answer_components','mse_zero','Q_AminusB','Y_AminusB','Y_valid_delta','choice_valid','reversal','near_logodds','between_JS','within_JS','factual','mass','within','across','spectral_distance')
    groups=defaultdict(list)
    keys=('stage','model','arm','panel','population')
    for r in tables['pair_effects']:groups[tuple(r[k] for k in keys)].append(r)
    for group,raw in groups.items():
        base=dict(zip(keys,group));ordinary=base['arm']=='ordinary'
        strata=['all','screened'] if ordinary and base['stage'] in ('evaluate','replicate','second') else ['all']
        for stratum in strata:
            rows=select_complete(raw,stratum=='screened',2 if ordinary else 1)
            for m in metrics:
                vals=list(grouped(rows,m,2 if ordinary else 1).values())
                if not vals:continue
                mean,lo,hi=ci(vals)
                tables['estimates'].append(base|dict(stratum=stratum,metric=m,n_pairs=len(vals),estimate=mean,low=lo,high=hi,
                    sign_null=perm_sign(vals) if m=='T' and len(vals)>1 else None))
            if ordinary and base['stage'] in ('evaluate','replicate','second'):
                zero_rows=[dict(r,rho_with_constant_zero=(r['geometry_rho'] if r['geometry_rho'] is not None else 0.)) for r in rows]
                vals=list(grouped(zero_rows,'rho_with_constant_zero',2).values());me,lo,hi=ci(vals)
                tables['review_sensitivity'].append(base|dict(stratum=stratum,check='constant_correspondence_as_zero',n_pairs=len(vals),estimate=me,low=lo,high=hi))
            if ordinary and base['stage'] in ('evaluate','replicate','second'):
                limits=json.loads((out/'calibration.json').read_text())['development']['anchor_JS_cut']
                for label,sub in [('one_complete_anchor',select_complete(raw,stratum=='screened',1)),('strict_anchor_JS',[v for v in rows if limits is not None and v['max_anchor_JS'] is not None and v['max_anchor_JS']<=limits])]:
                    values=grouped(sub,'T',1 if label=='one_complete_anchor' else 2)
                    me,lo,hi=ci(list(values.values()))
                    tables['review_sensitivity'].append(base|dict(stratum=stratum,check=label,n_pairs=len(values),estimate=me,low=lo,high=hi))
                counted={v['pair'] for v in rows}
                f=[v for v in features[(base['model'],base['panel'],base['population'],base['stage'],base['arm'])] if v['pair'] in counted and 'simple_pred' in v]
                if not f:continue
                # Crossed resampling of item families and whole topic pairs, retaining both passes and anchors.
                by=defaultdict(list)
                for v in f:by[v['pair']].append(v)
                families=list(by.values());n=len(families)
                target=torch.stack([torch.stack([v['items'] for v in fam]) for fam in families])
                f0=torch.stack([torch.stack([v['simple_pred'] for v in fam]) for fam in families]);f1=torch.stack([torch.stack([v['graph_pred'] for v in fam]) for fam in families]);ni=target.shape[-1]
                draws=[]
                for beg in range(0,CFG['draws'],250):
                    k=min(250,CFG['draws']-beg)
                    pi=torch.randint(n,(k,n),generator=GEN,device=GPU);ii=torch.randint(ni,(k,ni),generator=GEN,device=GPU)
                    obs=target[pi].gather(-1,ii[:,None,None,None,:].expand(-1,n,2,2,-1)).mean(-1)
                    draws.append(((obs-f0[pi]).square()-(obs-f1[pi]).square()).mean((1,2,3)))
                lo,hi=torch.cat(draws).quantile(vector([.025,.975])).tolist()
                tables['joint_uncertainty'].append(base|dict(stratum=stratum,metric='B',topics=n,items=ni,low=lo,high=hi))


def layer_uncertainty(tables):
    grouped_rows=defaultdict(list)
    for r in tables['layer_profiles']:
        if r['stage'] not in ('evaluate','replicate','second') or r['arm']!='ordinary':continue
        grouped_rows[(r['stage'],r['model'],r['population'],r['panel'])].append(r)
    for (stage,size,pop,name),raw in grouped_rows.items():
        for label in ('all','screened'):
            for met in ('rho','T','centroid_rms','within','across','scale'):
                base=dict(stage=stage,model=size,population=pop,panel=name,stratum=label,metric=met)
                rows=select_complete(raw,label=='screened'); per=[]
                for depth in CFG['layers']:
                    per.append(grouped([r for r in rows if r['layer']==depth],met,2))
                # Constants at input lookup have undefined correlation; keep that depth explicitly missing.
                used=[i for i,v in enumerate(per) if v]
                if not used:continue
                both=sorted(set.intersection(*(set(per[i]) for i in used)))
                if not both:continue
                x=vector([[per[i][k] for i in used] for k in both]);mu=x.mean(0)
                ix=torch.randint(len(x),(CFG['draws'],len(x)),generator=GEN,device=GPU)
                boot=x[ix].mean(1);se=boot.std(0);crit=((boot-mu).abs()/se.clamp_min(1e-15)).amax(1).quantile(.95)
                for j,i in enumerate(used):tables['layer_bands'].append(base|dict(layer=CFG['layers'][i],n_pairs=len(both),estimate=float(mu[j]),low=float(mu[j]-crit*se[j]),high=float(mu[j]+crit*se[j])))


def perm_geometry(tables,records,out):
    from .graphs import ranks
    for size in ('7B','1.5B'):
        _,neutral=baseline(out,size,True);n=32;tri=torch.triu(offdiag(n),1)
        freq=neutral.sum(0).argsort().reshape(4,8)
        perms=torch.arange(n,device=GPU).expand(2000,n).clone()
        for group in freq:
            order=torch.rand((2000,len(group)),device=GPU,generator=GEN).argsort(1)
            perms[:,group]=group[order]
        for stratum in ('all','screened'):
            raw=[(m,g,r) for m,g,r in records if m['model']==size and (stratum=='all' or m['screen'])]
            complete=select_complete([m for m,_,_ in raw],False)
            test=[(m,g,r) for m,g,r in raw if m in complete];null=[];obs=[]
            for meta,g,r in test:
                def norm(z):
                    a=ranks(z[:,tri]);a-=a.mean(1,keepdim=True);return a/a.norm(dim=1,keepdim=True)
                gv=norm(g);rv=norm(r).flip(0)
                if not (gv.isfinite().all() and rv.isfinite().all()):continue
                packed=torch.zeros((2,n,n),device=GPU,dtype=torch.double);packed[:,tri]=gv;packed=packed+packed.transpose(-1,-2)
                blocknull=[]
                for perm in perms.split(250):
                    permuted=packed[:,perm[:,:,None],perm[:,None,:]][:,:,tri]
                    blocknull.append((permuted*rv[:,None,:]).sum(-1).mean(0))
                null.append(torch.cat(blocknull));obs.append((gv*rv).sum(-1).mean())
            if null:
                d=torch.stack(null).mean(0);o=torch.stack(obs).mean();p=float((1+(d>=o).sum())/(len(d)+1));lo,hi=d.quantile(vector([.025,.975])).tolist()
                tables['label_null'].append(dict(model=size,stratum=stratum,blocks=len(null),observed=float(o),null_low=lo,null_high=hi,permutation_p=p,draws=len(d)))


def aggregate_arms(tables):
    controls=[r for r in tables['pair_effects'] if r['stage']=='controls' and r['arm'] in ('controlled','order_only')]
    out=[]
    for pop in ('natural','supplied'):
        for metric in ('Q_AminusB','Y_AminusB'):
            a={r['pair']:r[metric] for r in controls if r['arm']=='controlled' and r['population']==pop}
            b={r['pair']:r[metric] for r in controls if r['arm']=='order_only' and r['population']==pop}
            for label,vs in [('controlled',list(a.values())),('controlled_minus_order',[a[k]-b[k] for k in sorted(a.keys()&b.keys())])]:
                avg,lo,hi=ci(vs);out.append(dict(population=pop,contrast=label,metric=metric,n=len(vs),estimate=avg,low=lo,high=hi))
    return out


def write_compact(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with gzip.GzipFile(filename=str(path),mode='wb',mtime=0) as stream:
        import io
        with io.TextIOWrapper(stream,encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n');w.writeheader();w.writerows(rows)


def analyze(out):
    t=time.perf_counter(); filters=review_filters(out)
    stages=['pilot','develop','evaluate','replicate','controls','second']
    tables,feats,records=gather(out,stages,['7B','1.5B'],filters,True,True)
    models=attach_forecasts(tables,feats); forecast_diagnostics(out,tables);uncertainty(tables,feats,out);layer_uncertainty(tables);perm_geometry(tables,records,out)
    layout_and_replication(out,tables)
    paired_controls(out,tables)
    from .domains import sensitivity
    sensitivity(out,tables)
    tables['controlled_contrasts']=aggregate_arms(tables)
    for key,rows in tables.items():
        if key in ('example_edges','choice_scores','quartet_scores','geometry_examples','network_spectrum','anchor_diagnostics'):
            write_compact(out/({'example_edges':'network_edges'}.get(key,key)+'.csv.gz'),rows)
        else:write_rows(out/(key+'.csv'),rows)
    atomic_json(out/'forecast_models.json',models)
    atomic_json(out/'analysis_receipt.json',dict(seconds=time.perf_counter()-t,draws=CFG['draws'],seed=CFG['seed']+743,
        peak_mib=torch.cuda.max_memory_allocated()/2**20,cluster='topic pair or entire scenario',label_permutations=2000,
        rows={k:len(v) for k,v in tables.items()}))


def layout_and_replication(out,tables):
    from .graphs import association
    import itertools
    _,neutral=baseline(out,'7B',True);words=panel('primary');coords=[]
    sym=(neutral+neutral.T)/2
    lap=torch.diag(sym.sum(-1))-sym
    vals,vec=torch.linalg.eigh(lap)
    xy=vec[:,1:3];sg=torch.sign(xy[xy.abs().argmax(0),torch.arange(2,device=GPU)]);xy=xy*sg
    for i,w in enumerate(words):
        coords.append(dict(i=i,node=w,x=float(xy[i,0]),y=float(xy[i,1]),quartet=i//4,neutral_target_mass=float(neutral[:,i].mean())))
    quartet=range(4);orders=[(0,)+p for p in itertools.permutations([1,2,3])]
    order=max(orders,key=lambda o:sum(float(sym[o[i],o[(i+1)%4]]) for i in quartet))
    for j,i in enumerate(order):coords[i].update(display_x=[0,1,1,0][j],display_y=[1,1,0,0][j])
    write_rows(out/'nodes.csv',coords)
    raw=tables['pair_effects'];r=[]
    for pop in ('natural','supplied'):
        by={s:grouped([v for v in raw if v['stage']==phase and v['population']==pop and v['arm']=='ordinary'],'T',2) for s,phase in [('7B','evaluate'),('1.5B','replicate')]};both=sorted(by['7B'].keys()&by['1.5B'].keys());
        for k in both:r.append(dict(population=pop,pair=k,T_7B=by['7B'][k],T_small=by['1.5B'][k],difference=by['7B'][k]-by['1.5B'][k]))
    write_rows(out/'matched_models.csv',r)


def paired_controls(out,tables):
    rows=tables['pair_effects'];result=[]
    for pop in ('natural','supplied'):
        base={r['pair']:r for r in rows if r['stage']=='evaluate' and r['population']==pop and r['arm']=='ordinary' and r['anchor']==0}
        for arm in ('word_list','common_end'):
            comp={r['pair']:r for r in rows if r['stage']=='controls' and r['population']==pop and r['arm']==arm}
            both=sorted(base.keys()&comp.keys())
            for field in ('T','weighted_T','retrieval','geometry_rho','Y_AminusB'):
                v=[base[k][field]-comp[k][field] for k in both if base[k].get(field) is not None and comp[k].get(field) is not None]
                m,lo,hi=ci(v);result.append(dict(population=pop,control=arm,metric=field,n=len(v),ordinary_minus_control=m,low=lo,high=hi))
    write_rows(out/'paired_controls.csv',result)
