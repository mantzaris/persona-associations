"""Outcome-blind controls for substitution, classification thresholds and score decomposition."""
import re
from phase4.design import original
from .cohort import *
from .stats import centered_contributions
from .predictors import models
from .matching import tokenizer

def off(v,u):
    return v-(v@u.T)@u

def descriptors(fs,z,m):
    # Each wording uses only its own named event menu. Complement is one coarse event.
    comp=(1-z.sum(-1,keepdim=True)).clamp_min(0);law=torch.cat((z,comp),-1)
    h=torch.stack([z.sum(-1).mean(-1),-torch.special.xlogy(law,law.clamp_min(1e-90)).sum(-1).mean(-1),
        z.amax(-1).mean(-1),z.square().sum(-1).mean(-1),z.diagonal(dim1=-2,dim2=-1).mean(-1)],-1)
    # Both arm mean and AB minus BA characterize coverage, entropy and conditioning.
    vals=torch.cat([h.mean(2),h[:,:,0]-h[:,:,1]],-1)
    tok=tokenizer(m); texts=[];mentioned=[]
    for f in fs:
        desc=[]; words=[]
        for r in (0,1):
            turns=original(f,r);ss=[u for t in turns for u in t]
            text=" ".join(ss);parts=re.findall("[a-z]+",text.lower());ws=set(parts)
            token_counts=[len(v) for v in tok(ss,add_special_tokens=False)["input_ids"]]
            desc.append([sum(token_counts),sum(token_counts[:6]),len(parts),len(ws),len(ws&set(WORDS)),len(text)])
            words.append([w in ws for w in WORDS])
        texts.append(desc);mentioned.append(words)
    return torch.cat([vals,tensor(texts)],-1),tensor(mentioned,torch.bool)

def pair_features(h,B,mu,sd):
    a,b=((h-mu)/sd).unbind(1);a=a[B].unsqueeze(2);b=b[B].unsqueeze(1)
    return torch.cat([a.expand(-1,-1,4,-1),b.expand(-1,4,-1,-1),(a-b).abs(),a*b],-1).clamp(-20,20)

def adjust(m,fs,z,B,x,y,raw,h):
    tr,train,ok=old_data(m,6);xx,yy=pairs(train);p=pack(m);g=pick(p,"graph")
    bt=uniform_blocks(tr,ok,6);ht,_=descriptors(tr,train,m)
    mu=ht[ok].mean(0);sd=ht[ok].std(0).clamp_min(1e-8)
    A=score_blocks(graph_predict(xx,g,len(p["t"])),yy,bt).flatten()
    fields={"history_and_output_covariates":list(range(h.shape[-1])),"coverage_alone":[0,5],
        "concentration_and_entropy":[1,2,3,4,6,7,8,9],"native_length_and_position":[10,11],
        "lexical_exposure":[12,13,14,15]}
    adjusted={}
    for name,selected in fields.items():
        aa=pair_features(ht[:,:,selected],bt,mu[:,selected],sd[:,selected]).flatten(0,2)
        bb=pair_features(h[:,:,selected],B,mu[:,selected],sd[:,selected])
        cen=aa.mean(0);u=aa-cen
        coef=torch.linalg.solve(u.T@u+.3*len(u)*eye(u.shape[-1]),u.T@(A-A.mean()))
        adjusted[name]=raw-(bb-cen)@coef
    return adjusted

def record(label,mat):
    acc=advantages(orient(mat));c=advantages(mat)
    return dict(control=label,blocks=len(mat),order=ci(acc[2],917),cosine=ci(c[2],918),
        correct=float(acc[0].mean()),wrong=float(acc[1].mean()))

def evaluate(m,phase):
    fs,z,ok=cohort(m,phase);x,y=pairs(z);B=uniform_blocks(fs,ok,phase);p=pack(m);g=pick(p,"graph")
    predictions,b=models(m,x,detail=False);v=predictions["sparse"];mat=score_blocks(v,y,B)
    rows=[record("frozen_off_diagonal",mat)]
    if phase==9:
        marked=read(OUT/"preflight.json")["text_audit"]["marked"]
        clean=tensor([f["id"] not in marked for f in fs],torch.bool)
        subset=clean[B].all(1)
        if subset.any():rows.append(record("omit_quartets_with_flagged_turns",mat[subset]))
    def project(label,xp,yt,vectors=None):
        yp=graph_predict(xp,g,len(p["t"]));yp=off(yp,vectors) if vectors is not None else yp
        rows.append(record(label,score_blocks(yp,yt,B)))
    ux,uy=unit(g["mean_x"].reshape(1,-1)),unit(g["mean_y"].reshape(1,-1))
    project("generic_source_and_target_removed",off(x,ux),off(y,uy),uy)
    project("source_global_basis_removed",off(x,b["base_basis"]),y)
    for k in (4,8,12,20):
        q=b["decomp"][:k];rows.append(record("target_subspace_removed_"+str(k),score_blocks(off(v,q),off(y,q),B)))
    for k in (1,4,8,16):
        q=b["target_pc"][:k];rows.append(record("target_variance_removed_"+str(k),score_blocks(off(v,q),off(y,q),B)))
    h,direct=descriptors(fs,z,m)
    rows.extend(record(name,scores) for name,scores in adjust(m,fs,z,B,x,y,mat,h).items())
    # A common-source forecast has equal diagonal and mismatch averages in every quartet.
    # Splitting around its accuracy makes the own-source uplift and mismatch loss explicit.
    common_x=g["mean_x"].reshape(1,-1).expand(len(B),-1)
    attrib={}
    for name,mean_x in (("frozen_training_mean",common_x),("matched_source_mean",x[B].mean(1))):
        yp=graph_predict(mean_x,g,len(p["t"]));base=unit(yp)[:,None,:]@unit(y[B]).transpose(1,2)
        metrics={}
        for key,score,baseline in (("order",orient(mat),orient(base)),("cosine",mat,base)):
            correct,wrong,delta=advantages(score);neutral=baseline.mean((1,2))
            own_gain=correct-neutral;wrong_loss=neutral-wrong
            error=float((own_gain+wrong_loss-delta).abs().max());assert error<1e-12
            metrics[key]=dict(common_source=ci(neutral,930),correct_minus_common=ci(own_gain,931),
                common_minus_wrong=ci(wrong_loss,932),delta=ci(delta,933),maximum_identity_error=error)
        attrib[name]=metrics
    sem=load_arrays(OUT/"semantic.npz");ids=read(OUT/"semantic.json")["ids"][str(phase)];index={key:j for j,key in enumerate(ids)}
    related=sem["related_"+str(phase)][[index[f["id"]] for f in fs],:64]>.35
    for label,unavailable in (("direct_lexical",direct.any(1)),("topic_related",related),("both",related|direct.any(1))):
        un=unavailable[B].any(1)
        def mask(c):return (~(un[:,c//64]|un[:,c%64])).double().unsqueeze(1)
        xp=x[B]*mask(p["s"]);yt=y[B]*mask(p["t"])
        yp=graph_predict(xp,g,len(p["t"]))*mask(p["t"])
        rec=record(label,unit(yp)@unit(yt).transpose(1,2));rec["target_fraction"]=float(mask(p["t"]).mean());rows.append(rec)
    # Counterfactual change to learned weights/support, holding this subject's observations fixed.
    other=pack(next(k for k in MODELS if k!=m));op=pick(other,"graph")
    rows.append(record("other_checkpoint_operator",score_blocks(graph_predict(x,op,len(p["t"])),y,B)))
    for label,gg in (("unit_scales",{**g,"sx":torch.ones_like(g["sx"]),"sy":torch.ones_like(g["sy"])}),
                     ("equal_unsigned_layers",{**g,"weights":torch.ones_like(g["weights"])})):
        rows.append(record(label,score_blocks(graph_predict(x,gg,len(p["t"])),y,B)))
    ps=OUT/"precision"/(m+".json")
    eps=read(ps)["secondary_tolerance"] if phase==9 else read(V8/"precision"/m/"tolerance.json")["tolerance"]
    cutoffs=sorted(set([0.,1e-9,eps,.001,.005,.01,.025,.05,.10]))
    margins=[dict(tolerance=tie,order_advantage=float(advantages(orient(mat,tie))[2].mean())) for tie in cutoffs]
    thresholds=[]
    for t in torch.linspace(-.5,.5,101,device=GPU,dtype=torch.double).tolist():
        u=advantages(orient(mat-t));thresholds.append(dict(t=t,correct=float(u[0].mean()),incorrect=float(u[1].mean()),delta=float(u[2].mean())))
    diagonal=mat.diagonal(dim1=-2,dim2=-1);wrong=mat[:,~eye(4).bool()]
    dist={k:dict(quantiles=v.flatten().quantile(tensor([0,.05,.25,.5,.75,.95,1])).tolist(),
        near_boundary=[float((v.abs()<=t).double().mean()) for t in cutoffs],
        histogram=torch.histc(v,bins=80,min=-1,max=1).long().tolist()) for k,v in (("correct",diagonal),("wrong",wrong))}
    parts,xc,yc=centered_contributions(predictions["sparse"],y,B)
    q=b["decomp"];mode=((xc@q.T)*(yc@q.T)).sum(1)/3
    components=torch.stack([mode[:,:4].sum(1),mode[:,4:8].sum(1),mode[:,8:12].sum(1),mode[:,12:].sum(1),parts.sum(1)-mode.sum(1)],1)
    # ∫[-1,1] 1(s>t)dt = s+1. Ties have zero Lebesgue measure.
    cut=mat.flatten(1).sort(1).values
    knots=torch.cat([cut.new_full((len(cut),1),-1.),cut,cut.new_ones(len(cut),1)],1)
    mid=(knots[:,1:]+knots[:,:-1])/2
    exceed=(mat[:,None]>mid[:,:,None,None]).double()
    integral=(advantages(exceed)[2]*(knots[:,1:]-knots[:,:-1])).sum(1)
    identity=float((parts.sum(1)-integral).abs().max());assert identity<1e-12
    checkpoint(OUT/"decomposition"/f"{phase}_{m}.npz",coordinates=p["t"],edges=parts.mean(0),components=components,
        coordinate_fraction=parts.abs().mean(0),thresholds=tensor([[v[k] for k in ("t","correct","incorrect","delta")] for v in thresholds]))
    return dict(controls=rows,source_attribution=attrib,ties=margins,thresholds=thresholds,distributions=dist,additive=[ci(q,913) for q in components.T],
        additive_labels=["global","predictive_1_4","predictive_5_8","predictive_9_16","orthogonal_remainder"],
        covariance_identity_max_error=identity,source_scale_range=[float(g["sx"].min()),float(g["sx"].max())],
        target_scale_range=[float(g["sy"].min()),float(g["sy"].max())],support_count=len(g["i"]),named_coverage=float(z.sum(-1).mean()),
        direct_mask_scope="All sources and targets within a quartet use the same union mask. The target mask and output-nuisance residualization are scoring sensitivities.")

def run(args,device):
    phase=int(args[0]);q={m:evaluate(m,phase) for m in MODELS}
    put(OUT/f"controls_{phase}.json",dict(device=device,models=q))
    table("substitution_controls_"+str(phase),[dict(model=m,control=v["control"],order=v["order"]["mean"],lo=v["order"]["lo"],hi=v["order"]["hi"],cosine=v["cosine"]["mean"],correct=v["correct"],incorrect=v["wrong"]) for m in MODELS for v in q[m]["controls"]])