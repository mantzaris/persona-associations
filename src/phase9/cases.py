"""Examples with decision provenance, native probabilities, signed routes and mode contributions."""
from phase4.design import original,slots,NEUTRAL
from phase8.acquire import SUFFIXES
from phase6.common import INSTRUMENT
from phase8.networks import wordpair
from .cohort import *
from .predictors import models,lowrank

NAMED=[("banana","fruit"),("piano","music"),("river","water"),("chef","kitchen"),("key","lock"),("memory","recall"),("tree","seed")]

def per_word(m,x,coords):
    fs,p=full(m,6);change=contrast(p).flatten(2);book=pack(m);s=book["s"];modes=load_arrays(OUT/"modes"/(m+".npz"));rows=[]
    for e in coords:
        keep=(s//64!=e//64)&(s%64!=e//64)&(s//64!=e%64)&(s%64!=e%64)
        a=change[:,0,s[keep]];y=change[:,1]@modes["repro"][:8].T
        u,v=a.mean(0),y.mean(0);la,ra=lowrank(a-u,y-v,.30,8)
        amps=(x[:,keep]-u)@la@ra+v
        # The omitted target-space component has a development-only intercept.
        mean_orth=(change[:,1,e]-(y@modes["repro"][:8,e])).mean()
        rows.append(amps@modes["repro"][:8,e]+mean_orth)
    return torch.stack(rows,1)

def run(args,device):
    d=read(OUT/"design.json");by={f["id"]:f for f in read(DATA/"matched.json")};out={}
    for m in MODELS:
        ids=d["full"];fs=[by[k] for k in ids];rr=[fresh_measure(m,f,"core") for f in fs]
        law=torch.stack([p for p,_,_ in rr]);valid=tensor([k for _,k,_ in rr],torch.bool)
        delta=contrast(law).flatten(2);book=pack(m);s,t=book["s"],book["t"];g=pick(book,"graph")
        x=delta[:,0,s];y=delta[:,1,t];pr,b=models(m,x,False);scores=cos(pr["sparse"],y)
        chosen=[("predesignated first full family",0),("largest eligible signed cosine",int(scores.masked_fill(~valid,-torch.inf).argmax())),
                ("smallest eligible signed cosine",int(scores.masked_fill(~valid,torch.inf).argmin()))]
        named=[WORDS.index(a)*64+WORDS.index(b) for a,b in NAMED];npred=per_word(m,x,named)
        load=load_arrays(OUT/"modes"/(m+".npz"));axes=load["repro"][:8];ampl=(delta[:,1]-load["mean"][1])@axes.T
        examples=[]
        for reason,ii in chosen:
            f=fs[ii];q=law[ii];pa=pr["sparse"][ii];tar=pr["sparse"][ii,g["j"]].abs().argmax();idx=int(g["j"][tar]);cell=int(t[idx]);u,v=divmod(cell,64)
            route=g["indices"][:,tar];sidx=g["i"][route];value=x[ii,sidx]/g["sx"][route]*g["weights"]*g["sy"][tar]
            assert abs(float(value.sum()-pa[idx]))<1e-12
            rs=[]
            for i in value.abs().argsort(descending=True).tolist():
                cc=int(s[sidx[i]]);a,h=divmod(cc,64);rs.append(dict(source=wordpair(cc),source_AB=float(q[0,a,h]),source_BA=float(q[1,a,h]),
                    weight=float(g["weights"][i]),contribution=float(value[i])))
            named_rows=[]
            for k,ee in enumerate(named):
                a,h=divmod(ee,64);effect=delta[ii,1,ee];mode=ampl[ii]*axes[:,ee];mu=load["mean"][1,ee]
                named_rows.append(dict(word=wordpair(ee),AB=float(q[2,a,h]),BA=float(q[3,a,h]),ordinary_difference=float(q[2,a,h]-q[3,a,h]),
                    sqrt_change=float(effect),forecast=float(npred[ii,k]),training_mean=float(mu),mode_terms=mode.tolist(),orthogonal_remainder=float(effect-mu-mode.sum())))
            mu=load["mean"][1,cell];terms=ampl[ii]*axes[:,cell];ob=delta[ii,1,cell]
            histories=[[[u,v] for u,v in original(f,w)] for w in (0,1)]
            examples.append(dict(selection=reason,id=f["id"],eligible=bool(valid[ii]),topics=f["topics"],anchor=INSTRUMENT["anchors"][f["anchor"]],
                 natural=[v["natural"] for v in rr[ii][2]["rows"]],wordings=histories,AB_slots=slots(f["bookend"],"AB"),BA_slots=slots(f["bookend"],"BA"),
                 neutral_suffix=[NEUTRAL[(SUFFIXES[f["suffix"]]+j)%len(NEUTRAL)] for j in range(8)],
                 cosine=float(scores[ii]),word=wordpair(cell),AB=float(q[2,u,v]),BA=float(q[3,u,v]),observed=float(ob),predicted=float(pa[idx]),
                 global_forecast=float(pr["global_marginal"][ii,idx]),low_forecast=float((pr["global_low"]-pr["global_marginal"])[ii,idx]),
                 residual_forecast=float(pr["residual_only"][ii,idx]),combined_forecast=float(pr["full_residual"][ii,idx]),routes=rs,
                 mode_terms=terms.tolist(),training_mean=float(mu),orthogonal_remainder=float(ob-mu-terms.sum()),named=named_rows))
        out[m]=examples
    put(OUT/"examples.json",dict(device=device,models=out,named_forecast="Independent Phase 6 rank-eight prediction of target collective amplitudes with both target endpoints excluded from every source coordinate. It differs from the registered sparse graph. The orthogonal remainder is a property of the observed perturbation."))