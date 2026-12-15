"""Sensitivity of the Phase 6 forward one-hop direction to calibration and null averaging."""
from .common import *
from phase6.graph import boundary,gains,source_prediction,measurements,weights,accuracy


def model_audit(m):
    ref=load_arrays(V6/"calibration"/(m+".npz"))
    fit=read(V6/"calibration"/(m+".json"))
    frozen=read(V6/"primary.json")[m]["methods"]
    parts=ref["parts"]
    _,train,tm=load_cohort(m,"development")
    _,test,valid=load_cohort(m,"evaluation")
    alt=load_arrays(V6/"precision"/m/"N000.npz")["alternate"][None]
    tx,ty,_=boundary(train,parts)
    ex,ey,_=boundary(test[valid],parts)
    ax,ay,_=boundary(alt,parts)
    sg,tg=gains(ref["a"],parts,"raw")
    ops={key:ref["W_"+key] for key in ("out","null_out","label_out")}
    nulls=[torch.stack([weights("out",ref,p,a) for p in parts]) for a in ref["nulls"]]
    assert torch.allclose(torch.stack(nulls).mean(0),ops["null_out"],rtol=1e-12,atol=1e-13)
    ops.update({f"draw_{i:02}":v for i,v in enumerate(nulls)})
    rows=[]
    scores={}
    for name,op in ops.items():
        def pred(x):
            return source_prediction(x,op,sg,tg)
        tr=measurements(pred(tx),ty)
        ev=measurements(pred(ex),ey)
        alt_margin=measurements(pred(ax),ay)["margin"]
        unit_eps=max(1e-15,4*abs(float(alt_margin-tr["margin"][:1])))
        energy=tr["energy"][tm].mean().clamp_min(1e-30)
        dot=tr["margin"][tm].mean()
        rms=(tr["target"][tm].mean()/energy).sqrt()
        ls=float((dot/energy).clamp(0,10))
        positive=float((dot/energy).clamp(min=0.01*rms,max=10*rms))
        pooled=ev["margin"]/(ev["energy"]*ev["target"]).sqrt().clamp_min(1e-30)
        scales={"unit":1.,"common_positive":fit["scales"]["out.raw"] or 1.,
                "independent_positive":positive,"development_ls":ls}
        if name+".raw" in fit["scales"]:
            scales["original_frozen"]=fit["scales"][name+".raw"]
        for convention,scale in scales.items():
            eps=(fit["floors"][name+".raw"] if convention=="original_frozen" else unit_eps*scale)
            margin=ev["margin"]*scale
            ac=accuracy(margin,eps)
            active=ac!=.5
            if convention=="original_frozen":
                assert abs(float(ac.mean())-frozen[name+".raw"]["accuracy"]["mean"])<1e-12
            key=name+"/"+convention
            scores[key]=ac
            mse=ev["target"]-2*margin+scale**2*ev["energy"]
            rows.append(dict(model=m,method=name,calibration=convention,
                scale=scale,tolerance=eps,families=len(ac),prediction_energy=float((scale**2*ev["energy"]).mean()),
                ties=int((~active).sum()),conditional=float(ac[active].mean()) if active.any() else None,
                accuracy=float(ac.mean()),mse=float(mse.mean()),raw_inner=float(ev["margin"].mean()),
                raw_pooled_cosine=float(pooled.mean()),mean_view_cosine=float(ev["cosine"].mean()),
                raw_cosine_order=float(accuracy(pooled,1e-12).mean()),
                raw_coordinate_sign=float(ev["direction"].mean())))
    comparisons={}
    for convention in ("original_frozen","unit","common_positive","independent_positive","development_ls"):
        a=scores["out/"+convention]
        for comp in ("null_out","label_out"):
            comparisons[convention+"/"+comp]=summary(a-scores[comp+"/"+convention],501)
    ac=torch.stack([scores[f"draw_{i:02}/unit"] for i in range(len(nulls))])
    comparisons["separate_draws_unit"]=dict(individual_accuracy=ac.mean(1).tolist(),
        mean_family_accuracy=summary(ac.mean(0),502),
        genuine_minus_separate=summary(scores["out/unit"]-ac.mean(0),503),
        averaged_operator_minus_separate=summary(scores["null_out/unit"]-ac.mean(0),504))
    return rows,comparisons


def run(args,device):
    rows=[]
    results={}
    for m in MODELS:
        table,results[m]=model_audit(m)
        rows.extend(table)
    rows_csv("phase6_calibration_audit.csv",rows)
    put(OUT/"phase6_audit.json",dict(device=device,models=results,rows=rows,
        convention="Unit and common positive tolerances are homogeneous in positive scale. Independent positive least squares is constrained to [0.01,10] times the development RMS energy-matching scale. Archived floors are used only for original_frozen. Conditional accuracy excludes numerical ties. Unscaled normalized inner products are computed before applying any fitted scale."))
