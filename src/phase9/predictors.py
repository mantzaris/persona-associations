"""Train global, reduced-rank and genuinely cross-fitted sparse residual observers."""
from .common import *
from phase8.operators import fit_graph, random_routes

def xy_training(m):
    fs,p,ok=archive(m,6); pars=pack(m)
    d=contrast(p[ok]).flatten(2)
    return [f for f,v in zip(fs,ok.tolist()) if v],d[:,:,pars["s"]],d[:,:,pars["t"]].flip(1)

def lowrank(x,y,alpha,rank):
    gram=x@x.T
    dual=torch.linalg.solve(gram+alpha*gram.diagonal().mean().clamp_min(1e-20)*eye(len(x)),y)
    fit=gram@dual
    # Compact eigendecomposition from the family Gram, with canonical coordinate signs.
    vals,u=torch.linalg.eigh(fit@fit.T)
    ix=arange(len(vals)).flip(0)[:rank]
    v=(u[:,ix].T@fit)/vals[ix].clamp_min(1e-24).sqrt()[:,None]
    signs=v[arange(len(v)),v.abs().argmax(1)].sign();v=v*signs[:,None]
    return x.T@(dual@v.T),v

def base_fit(x,y,basis):
    xx,yy=x.flatten(0,1),y.flatten(0,1)
    mu,nu=xx.mean(0),yy.mean(0)
    a,b=xx-mu,yy-nu;q=a@basis.T
    gram=q.T@q;lam=.30*gram.diagonal().mean().clamp_min(1e-20)
    coef=torch.linalg.solve(gram+lam*eye(len(gram)),q.T@b)
    left,right=lowrank(a-q@basis,b-q@coef,.3,8)
    pl,pr=lowrank(a,b,.3,8)
    return dict(mu=mu,nu=nu,basis=basis,coef=coef,left=left,right=right,pure_l=pl,pure_r=pr)

def base_predict(x,b):
    a=x-b["mu"];q=a@b["basis"].T
    global_=b["nu"]+q@b["coef"]
    low=(a-q@b["basis"])@b["left"]@b["right"]
    return global_,low

def route_fit(x,y,g,route):
    # Fit the same number of shared layer weights for each real/random routing.
    xx=x[...,g["i"]]/g["sx"];yy=y[...,g["j"]]/g["sy"]
    z=xx[...,route].transpose(-1,-2).reshape(-1,len(route));tt=yy.reshape(-1)
    gram=z.T@z
    return torch.linalg.solve(gram+.05*gram.diagonal().mean().clamp_min(1e-28)*eye(len(gram)),z.T@tt)

def fit(m):
    fs,x,y=xy_training(m);p=pack(m);basis=p["global_basis"]
    fold=tensor([(f["index"]//16)%5 for f in fs],torch.long)
    oof=torch.empty_like(y);counts=[]
    for k in range(5):
        use=fold!=k; b=base_fit(x[use],y[use],basis)
        g,l=base_predict(x[~use],b);oof[~use]=g+l;counts.append(int((~use).sum()))
    e=y-oof;b=base_fit(x,y,basis)
    # fit_graph internally pairs wording 1 to wording 2, so reverse the already paired residuals once.
    neutral=refs(m)["a"][:64,:64].flatten()
    g=fit_graph(x,e.flip(1),neutral[p["s"]],neutral[p["t"]],64,4)
    routes=torch.stack([random_routes(g,k) for k in range(24)])
    weights=torch.stack([route_fit(x,e,g,r) for r in routes]);w=route_fit(x,e,g,g["indices"])
    assert (w-g["weights"]).abs().max()<1e-10
    a=x[:,:,g["i"]].flatten(0,1);t=e[:,:,g["j"]].flatten(0,1)
    gram=a.T@a;conditional=torch.linalg.solve(gram+.3*gram.diagonal().mean()*eye(len(gram)),a.T@t)
    rl,rr=lowrank(x.flatten(0,1),e.flatten(0,1),.3,4)
    # Fixed random signed projections have four coefficients and the same active cells per side.
    u=torch.randint(2,(64,4),generator=rng(110),device=GPU).double()*2-1
    v=torch.randint(2,(4,64),generator=rng(111),device=GPU).double()*2-1
    z=((a/g["sx"])@u)[:,None,:]*v.T[None,:,:];z=z.reshape(-1,4)
    h=z.T@z;weights_random=torch.linalg.solve(h+.05*h.diagonal().mean()*eye(4),z.T@(t/g["sy"]).flatten())
    # Four conventional group coefficients on the same 64 cells, ordered by neutral strength.
    same=torch.argsort(neutral[p["s"][g["i"]]])[torch.argsort(torch.argsort(neutral[p["t"][g["j"]]]))]
    group=arange(64)%4; scaled=a[:,same]/g["sx"][same]; outcome=t/g["sy"]
    feat=scaled[:,:,None]*torch.nn.functional.one_hot(group,4).double()
    zh=feat.flatten(0,1);hh=zh.T@zh
    equal_w=torch.linalg.solve(hh+.05*hh.diagonal().mean()*eye(4),zh.T@outcome.flatten())
    # Fixed source and target scales for matching, learned solely from Phase 6.
    ty=y.flatten(0,1);cy=ty-ty.mean(0)
    _,target_v=lowrank(x.flatten(0,1)-x.mean((0,1)),cy,.30,16)
    ty_gram=cy@cy.T;val,vec=torch.linalg.eigh(ty_gram)
    order=arange(len(val)).flip(0)[:24];pc=(vec[:,order].T@cy)/val[order].clamp_min(1e-24).sqrt()[:,None]
    train_global=base_predict(x,b)[0].flatten(0,1)
    gv,gu=torch.linalg.eigh(train_global@train_global.T)
    jj=arange(len(gv)).flip(0)[:4]
    gvectors=(gu[:,jj].T@train_global)/gv[jj].clamp_min(1e-24).sqrt()[:,None]
    # Ordered orthogonalization makes global and subsequent predictive subspaces additive.
    q,_=torch.linalg.qr(torch.cat([gvectors,target_v],0).T,mode="reduced")
    values={**{"base_"+key:v for key,v in b.items()},**{"res_"+key:v for key,v in g.items()},
        "null_routes":routes,"null_weights":weights,"restricted":conditional,"rl":rl,"rr":rr,
        "equal_route":same,"equal_group":group,"equal_w":equal_w,"random_u":u,"random_v":v,"random_w":weights_random,"modes":target_v,"target_pc":pc,
        "target_sd":cy.square().mean(0).clamp_min(1e-12).sqrt(),"decomp":q.T,"fold":fold,
        "reference_energy":ty.square().sum(1).mean()}
    checkpoint(OUT/"observers"/(m+".npz"),**values)
    return dict(families=len(fs),held_family_counts=counts,oof_mse=float(e.square().mean()),
                inactive_routes=int((g["weights"].abs()<1e-12).sum()),source_active=len(g["i"]),target_active=len(g["j"]),
                residual_layers=len(w),actual_links=g["indices"].numel(),source_cues=int((p["s"][g["i"]]//64).unique().numel()),
                max_shared_weight_refit_error=float((w-g["weights"]).abs().max()))

def models(m,x,detail=True):
    p=pack(m);b=load_arrays(OUT/"observers"/(m+".npz"));base=pick(b,"base");res=pick(b,"res")
    g,l=base_predict(x,base); s=graph_predict(x,res,len(p["t"]));combined=g+l
    raw=graph_predict(x,pick(p,"graph"),len(p["t"]))
    result=dict(zero=torch.zeros_like(g),generic=base["nu"].expand_as(g),global_marginal=g,
        low_rank=base["nu"]+(x-base["mu"])@base["pure_l"]@base["pure_r"],sparse=raw,
        global_low=combined,full_residual=combined+s,ridge=x@p["ridge_l"]@p["ridge_r"],
        original_global=global_predict(x,pick(p,"global")),residual_only=s)
    conventional=torch.zeros_like(g);conventional[:,res["j"]]=x[:,res["i"]]@b["restricted"]
    random=torch.zeros_like(g);random[:,res["j"]]=(((x[:,res["i"]]/res["sx"])@b["random_u"])*b["random_w"])@b["random_v"]*res["sy"]
    eq=torch.zeros_like(g);idx=b["equal_route"]
    eq[:,res["j"]]=x[:,res["i"][idx]]/res["sx"][idx]*b["equal_w"][b["equal_group"]]*res["sy"]
    result["equal_parameter"]=combined+eq
    result.update(restricted_regression=combined+conventional,equal_rank=combined+x@b["rl"]@b["rr"],random_projection=combined+random)
    if detail:
        result["rewired"]=torch.stack([combined+graph_predict(x,res,len(p["t"]),route,w) for route,w in zip(b["null_routes"],b["null_weights"])])
    return result,b

def run(args,device):
    put(OUT/"observer_fit.json",dict(device=device,models={m:fit(m) for m in MODELS},
            specification="Five family-grouped folds on Phase 6. The residual graph fits target errors from an observer trained outside each fold. The common marginal basis is independently neutral. All conventional and random residual fits use the same out-of-fold target errors."))
