"""Competitive sparse conditional regression, explicit costs and family matching controls."""
from .inference import *
from .representations import pooled_basis


def run(args,device):
    phase=args[0];rows=[];controls=[]
    for m in MODELS:
        _,p,fit=archive(m,6)
        pa=load_arrays(OUT/"operators"/(m+".npz"));s,t=pa["s"],pa["t"];a=refs(m)["a"][:64,:64]
        g=pick(pa,"graph");x,y=matrices(contrast(p[fit]),s,t)
        if phase=="historical":
            fs,q,ok=archive(m,7);fs=[f for f,b in zip(fs,ok.tolist()) if b]
            xx,yy=matrices(contrast(q[ok]),s,t);xx=xx[:,0];yy=yy[:,1]
        else:
            d=read(OUT/"design.json");ids=d["assigned"];q,ok,meta=observations(m,ids)
            by={f["id"]:f for f in read(DATA/"families.json")};fs=[by[i] for i,v in zip(ids,ok.tolist()) if v]
            q=q[ok];off=~eye(32).bool()
            xx=(q[:,0,0].sqrt()-q[:,0,1].sqrt())[:,off];yy=(q[:,1,0].sqrt()-q[:,1,1].sqrt())[:,off]
        groups=historical_blocks(fs,torch.ones(len(fs),device=GPU,dtype=torch.bool),4,"fresh" if phase=="fresh" else "schedule")
        a1,b1=stack(x,y)
        def audit(label,pred,bytes_,coord,coeff,extra="",idpred=None):
            v=cos(pred,yy)
            mat=match_scores(pred if idpred is None else idpred,yy,g)
            res=[retrieval(mat[j][:,j]) for j in groups]
            valid=torch.stack([r["top1"].mean() for r in res]) if res else None
            cues=int((s[coord]//64).unique().numel())
            rows.append(dict(model=m,phase=phase,method=label,families=len(yy),cosine=float(v.mean()),
                accuracy=float(orient(v).mean()),lo=interval(v,557)["lo"],hi=interval(v,557)["hi"],
                family_identification=float(valid.mean()) if valid is not None else None,complete_quartets=len(res),
                source_coordinates=len(coord),source_cues=cues,queried_cue_prompts_two_source_arms=2*cues,
                packed_subject_forwards_two_source_arms=2*(1+(cues+1)//2),numeric_coefficients=coeff,
                serialized_array_payload_bytes=bytes_,accounting=extra))
        graph=graph_predict(xx,g,len(t))
        idpred=graph_predict(residual(xx,g["mean_x"]),g,len(t))
        measure=lambda z:sum(v.numel()*v.element_size() for v in z.values())
        atlas={k:v for k,v in g.items() if k in ("i","j","sx","sy","indices","weights")}
        audit("signed_matching_graph",graph,measure(atlas),g["i"],g["weights"].numel()+len(g["sx"])+len(g["sy"]),
              "int64 cell IDs/routes and float64 weights/scales; generic target/source directions add separate retrieval overhead",idpred)
        rr=pick(pa,"ridge");audit("unrestricted_ridge",xx@rr["l"]@rr["r"],measure(rr),arange(len(s)),sum(v.numel() for v in rr.values()))
        for name in ("reduced_rank","global"):
            z=pick(pa,"rr" if name=="reduced_rank" else "global")
            pred=xx@z["l"]@z["r"] if name=="reduced_rank" else global_predict(xx,z)
            audit(name,pred,measure(z),arange(len(s)),sum(v.numel() for v in z.values()))
        # Univariate cross covariance on the active panel, and batched multiple regression conditional on the selected source neighborhood.
        vx,_,_=reliability(x);vy,_,_=reliability(y)
        xs=(a1-a1.mean(0))/vx.sqrt().clamp_min(1e-10);yt=(b1-b1.mean(0))/vy.sqrt().clamp_min(1e-10)
        corr=xs.T@yt/len(a1)
        for neighbors in (1,4,8):
            k=min(g["i"].numel(),128);i=g["i"][:k];j=g["j"][:k]
            selected=i[corr[i][:,j].abs().topk(neighbors,dim=0).indices.T]
            z=a1[:,selected].permute(1,0,2);b=b1[:,j].T
            normal=z.transpose(1,2)@z
            penalty=.30*normal.diagonal(dim1=1,dim2=2).mean(1)
            coef=torch.linalg.solve(normal+penalty[:,None,None]*eye(neighbors),(z.transpose(1,2)@b[:,:,None])).squeeze(-1)
            yp=yy.new_zeros(yy.shape);yp[:,j]=(xx[:,selected]*coef).sum(-1)
            cid=selected.unique()
            audit("conditional_neighbors_"+str(neighbors),yp,(coef.numel()+selected.numel()+len(j))*8,cid,coef.numel(),
                  "per-target multivariate coefficients, source IDs and active target IDs")
        for num in (4,16,64):
            basis=torch.linalg.svd(a1-a1.mean(0),full_matrices=False).Vh[:num]
            l,r=ridge_factors(a1@basis.T,b1,.3)
            coef=l@r;yp=(xx@basis.T)@coef
            audit("source_PCA_"+str(num),yp,(basis.numel()+coef.numel())*8,arange(len(s)),basis.numel()+coef.numel())
        labels=load_arrays(OUT/"representations"/(m+".npz"))
        for lab in ("neutral_coblock","signed_edge_modules"):
            membership=labels[lab];sg=torch.ones(4096,device=GPU,dtype=torch.double)
            if lab=="signed_edge_modules":
                df=contrast(p[fit]).flatten(0,1).flatten(1);v=torch.linalg.svd(df-df.mean(0),full_matrices=False).Vh[0]
                sg=v.sign();sg[sg==0]=1
            bs=pooled_basis(membership,sg,s,64);bt=pooled_basis(membership,sg,t,64)
            reg=fit_ridge(x@bs,y@bt,.3,8);yp=((xx@bs)@reg["l"]@reg["r"])@bt.T
            audit(lab,yp,measure(reg)+membership.numel()*8+(sg.numel()*8 if lab=="signed_edge_modules" else 0),arange(len(s)),
                  sum(v.numel() for v in reg.values()),"membership assignment, rank-eight factors and signed orientation if used")
        # Wrong-source controls for high-performing conventional order predictors as well as the sparse graph.
        for name,yp in (("graph",graph),("ridge",xx@rr["l"]@rr["r"]),("global",global_predict(xx,pick(pa,"global")))):
            scores=unit(yp)@unit(yy).T
            zz=torch.stack([scores[b][:,b] for b in groups]);other=~eye(4).bool()
            real=zz.diagonal(dim1=1,dim2=2).mean(1);wrong=zz[:,other].mean(1)
            targets=orient(zz);u=targets.diagonal(dim1=1,dim2=2).mean(1);v=targets[:,other].mean(1)
            controls.append(dict(model=m,phase=phase,method=name,blocks=len(groups),correct_cosine=float(real.mean()),
                mismatched_cosine=float(wrong.mean()),cosine_excess=float((real-wrong).mean()),order_correct=float(u.mean()),
                order_mismatched=float(v.mean()),order_excess=float((u-v).mean()),order_excess_lo=interval(u-v,563)["lo"],order_excess_hi=interval(u-v,563)["hi"]))
    table("competitors_"+phase,rows);table("substitution_"+phase,controls)
