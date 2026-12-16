"""Finite perturbation responses and independent stimulus/vocabulary generalization."""
from .cohort import *
from .modes import basis,angular
from .predictors import lowrank,models
from .acquire import CFG,CONDITIONS
from .stats import wild

def ordered(m,ids,lane):
    by={f["id"]:f for f in read(DATA/"matched.json")};rows=[];ok=[]
    for key in ids:
        p,eligible,_=fresh_measure(m,by[key],lane);rows.append(p);ok.append(eligible)
    return torch.stack(rows),tensor(ok,torch.bool)

def slope_forecasts(source, target, axes, fit, test):
    if int(fit.sum())<3 or int(test.sum())<2:
        return dict(fit=int(fit.sum()),test=int(test.sum()),methods={},estimable=False)
    a,b=source[fit]@axes.T,target[fit]@axes.T
    ua,ub=a.mean(0),b.mean(0)
    ac=a-ua;bc=b-ub
    penalty=.30*ac.square().sum(0).mean().clamp_min(1e-40)
    beta=(ac*bc).sum(0)/(ac.square().sum(0)+penalty)
    sb,truth=source[test],target[test]
    modal=(((sb@axes.T)-ua)*beta+ub)@axes
    slope=(source[fit]*target[fit]).sum()/source[fit].square().sum().clamp_min(1e-40)
    mean=target[fit].mean(0).expand_as(truth)
    scale=target[fit].square().sum(1).mean().clamp_min(1e-40)
    energy=truth.square().sum(1)
    methods={}
    for name,pred in (("zero",torch.zeros_like(truth)),("mean",mean),("one_coefficient",slope*sb),("eight_modes",modal)):
        err=(pred-truth).square().sum(1)
        magnitude_error=(pred.norm(dim=1)-truth.norm(dim=1)).abs()
        methods[name]=dict(signed_cosine=ci(cos(pred,truth),943),normalized_squared_error=ci(err/scale,944),
            mse_gain_over_zero=ci((energy-err)/scale,945),absolute_norm_error=ci(magnitude_error,946),
            norm_error_gain_over_zero=ci(truth.norm(dim=1)-magnitude_error,947))
    return dict(fit=int(fit.sum()),test=int(test.sum()),estimable=True,training_scalar=float(slope),
        training_modal_slopes=beta.tolist(),observed_held_norm=ci(truth.norm(dim=1),948),methods=methods)

def perturbations(m):
    d=read(OUT/"design.json");ids=d["intervention"];panel=CFG["susceptibility_panel"]
    ix=tensor([WORDS.index(w) for w in panel],torch.long)
    base,ok=ordered(m,ids,"core");wide=base[:,:,ix][:,:,:,ix];data={};valid=ok
    for lane in CONDITIONS:
        p,ok=ordered(m,ids,lane);data[lane]=p;valid=valid&ok
    assert valid.sum()>=3;names=[k for k,b in zip(ids,valid.tolist()) if b]
    z={k:panel_contrast(v[valid]).flatten(2) for k,v in data.items()}
    b=load_arrays(OUT/"modes"/(m+".npz"));coord=(64*ix[:,None]+ix).flatten()
    axes=b["repro"][:8,coord];q=torch.linalg.qr(axes.T).Q.T
    rank=torch.linalg.svdvals(axes)
    fit=tensor([i%2==0 for i in range(len(ids))],torch.bool)[valid];test=~fit
    curves=[];differences=[];gradients={};forecasts={}
    for k,h in z.items():
        mode=h@q.T;expl=mode.square().sum(2)/h.square().sum(2).clamp_min(1e-40)
        curves.append(dict(lane=k,amplitude=ci(h.norm(dim=2).mean(1),901),mode_energy=ci(expl.mean(1),902),
                  across_wordings=ci(cos(h[:,0],h[:,1]),903),mode_cosine=ci(cos(mode[:,0],mode[:,1]),904),
                  restricted_axis_amplitudes=(h@unit(axes).T).mean((0,1)).tolist()))
    steps=[("lag_0_4","lag0","lag4",4),("lag_4_8","lag4","base8",4),("lag_8_16","base8","lag16",8),
           ("exposure_1_2","short8","base8",1),("exposure_2_4","base8","repeat8",2),("repeat_effect_lag0","lag0","repeat0",2)]
    for name,a,b,dx in steps:
        g=(z[b]-z[a])/dx;gradients[name]=g
        # Independent wording of the initial measured response forecasts attenuation.
        expected=-z[a][:,0];projected=(expected@q.T)@q
        forecasts[name]=slope_forecasts(z[a][:,0],g[:,1],q,fit,test)
        differences.append(dict(contrast=name,n=len(g),norm_per_unit=ci(g.norm(dim=2).mean(1),905),
          signed_alignment_with_recovery=ci(cos(projected,g[:,1]),906),rewrite_agreement=ci(cos(g[:,0],g[:,1]),907),
          mode_slope=(g@unit(axes).T).mean((0,1)).tolist()))
    interaction=(z["repeat8"]-z["repeat0"])-(z["base8"]-z["lag0"])
    linear=z["base8"]-.5*(z["lag0"]+z["lag16"])
    # Family-specific amplitude difference has no universal direction. Compare signed responses across independent wordings.
    inter=ci(cos(interaction[:,0],interaction[:,1]),908)
    checkpoint(OUT/"susceptibility"/(m+".npz"),**{k:v for k,v in z.items()},axes=axes,interaction=interaction,
               **{"slope_"+k:v for k,v in gradients.items()})
    return dict(ids=names,panel=panel,full_vs_panel_probability_max=float((wide-data["base8"]).abs().max()),counts={k:len(ids) for k in data},complete=len(names),curves=curves,slopes=differences,
        pooled_axis_condition=float(rank[0]/rank[-1]),interaction_norm=ci(interaction.norm(dim=2).mean(1),909),
        relative_interaction=float(interaction.square().sum().sqrt()/(z["repeat8"]-z["lag0"]).square().sum().sqrt().clamp_min(1e-40)),
        independent_slope_forecasts=forecasts,slope_development_ids=[k for k,v in zip(names,fit.tolist()) if v],
        slope_test_ids=[k for k,v in zip(names,test.tolist()) if v],
        interaction_repeatability=inter,lag_midpoint_departure=ci(linear.norm(dim=2).mean(1),910),
        exposure_curvature=ci((gradients["exposure_2_4"]-gradients["exposure_1_2"]).norm(dim=2).mean(1),911),
        description="The exposure units are one, two or four topical exchanges per topic. Repetition changes both recurrence and total length. Causal interpretation is limited to that joint intervention. Restricted full-vocabulary subspaces are orthonormalized only after restriction.")

def vocabulary(m):
    d=read(OUT/"design.json");ids=d["alternate"];by={f["id"]:f for f in read(DATA/"matched.json")};fs=[by[k] for k in ids]
    pp,ok=ordered(m,ids,"core");qq,keep=ordered(m,ids,"alternate");valid=ok&keep
    fit=tensor([k in set(d["alt_fit"]) for k in ids],torch.bool)&valid;test=(~tensor([k in set(d["alt_fit"]) for k in ids],torch.bool))&valid
    a=panel_contrast(pp);z=panel_contrast(qq);sem=load_arrays(OUT/"semantic.npz")["word_cosine"]
    transport=(sem[64:,:64]/.10).softmax(1);y=z[:,1].flatten(1);u=a[:,0].flatten(1)
    prediction=(transport@a[:,0]@transport.T).flatten(1)
    b=load_arrays(OUT/"modes"/(m+".npz"));v=b["repro"][:8].reshape(8,64,64)
    transported=(transport@v@transport.T).flatten(1);q=torch.linalg.qr(transported.T).Q.T
    v0=b["repro"][:8];amp=(u-b["mean"][0])@v0.T
    mode_pred=amp@transported
    ufit=amp[fit];yc=y[fit].mean(0);xc=ufit.mean(0);c=ufit-xc
    w=torch.linalg.solve(c.T@c+.30*len(c)*c.square().mean().clamp_min(1e-20)*eye(8),c.T@(y[fit]-yc))
    learned=yc+(amp-xc)@w
    first=z[fit].flatten(2);second=z[test].flatten(2);local,_=basis(first);held,_=basis(second)
    ax,bx=(first-first.mean(0)).unbind(1)
    weights=(ax.T@bx+bx.T@ax)/(2*(len(first)-1));weights/=weights.norm().clamp_min(1e-20)
    G=uniform_blocks(fs,test,9);tg=z.flatten(2)[G];tg=tg-tg.mean(1,keepdim=True)
    cov=((tg[:,:,0]@weights)*tg[:,:,1]).sum(-1).mean(1)
    out={}
    for name,pred in (("frozen_semantic_transport",prediction),("frozen_mode_transport",mode_pred),("new_supervised_map",learned)):
        mat=score_blocks(pred,y,G);ac=advantages(orient(mat));cc=advantages(mat)
        out[name]=dict(paired_cosine=ci(cc[0],911),order=ci(ac[0],912),substitution_cosine=ci(cc[2],913),substitution_order=ci(ac[2],914))
    cl=z.flatten(2);projects=(cl-local["mean"])@local["repro"][:8].T
    direct=(cl-local["mean"])@q.T
    return dict(fit=int(fit.sum()),test=int(test.sum()),test_quartets=len(G),methods=out,independent_network=ci(cov,915),
        new_network_cross_repeat=ci(cos(projects[:,0],projects[:,1])[G].mean(1),916),old_transport_cross_repeat=ci(cos(direct[:,0],direct[:,1])[G].mean(1),917),
        newly_estimated_subspace=angular(local["repro"],held["repro"],4),transported_vs_independent=angular(q,held["repro"],4),
        coverage_old=float(pp[test].sum(-1).mean()),coverage_new=float(qq[test].sum(-1).mean()))

def bookends(m):
    d=read(OUT/"design.json");ids=d["originalends"];by={f["id"]:f for f in read(DATA/"matched.json")};fs=[by[k] for k in ids]
    a,ok=ordered(m,ids,"core");b,keep=ordered(m,ids,"originalends");B=uniform_blocks(fs,ok&keep,9)
    def go(p):
        x=contrast(p).flatten(2);book=pack(m);src=x[:,0,book["s"]];y=x[:,1,book["t"]]
        yp=graph_predict(src,pick(book,"graph"),len(book["t"]));s=score_blocks(yp,y,B)
        return advantages(orient(s))[2],advantages(s)[2]
    shared,sha=go(a);own,ow=go(b)
    return dict(blocks=len(B),matched_frame_order=ci(shared,190),family_frame_order=ci(own,191),paired_order_difference=ci(own-shared,192),
        matched_cosine=ci(sha,193),family_cosine=ci(ow,194),paired_cosine_difference=ci(ow-sha,195))

def run(args,device):
    out={m:dict(perturbations=perturbations(m),alternative=vocabulary(m),bookends=bookends(m)) for m in MODELS}
    lines={}
    for m in MODELS:
        vals=load_arrays(OUT/"susceptibility"/(m+".npz"));words=CFG["susceptibility_panel"];lines[m]={}
        for a,b in (("banana","fruit"),("piano","music"),("river","water"),("chef","kitchen"),("key","lock"),("memory","recall"),("tree","seed")):
            e=words.index(a)*len(words)+words.index(b)
            lines[m][a+" → "+b]=[ci(vals[k][:,:,e].mean(1),2001) for k in ("lag0","lag4","base8","lag16")]
    put(OUT/"response_curves.json",dict(device=device,models=lines,unit="Mean square-root probability difference, AB minus BA, averaged across wordings per family."))
    put(OUT/"extensions.json",dict(device=device,models=out,exploratory=True))