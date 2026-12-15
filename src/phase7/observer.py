"""Forecasts using only a labeled source tile and fixed, independently learned parameters."""
from .common import *
from .populations import hard

MAIN_PARTS=8
MODES=("raw","scaled")


def parts(emb):
    k=8
    semantic=cluster(unit(emb),k,1711)
    result=[]
    gen=rng(201)
    for j in range(4):
        order=torch.randperm(64,device=GPU,generator=gen)
        if j<2:
            order=order[semantic[order].argsort(stable=True)]
            s,t=order[::2],order[1::2]
        else:s,t=order.chunk(2)
        result.extend((torch.stack((s,t)),torch.stack((t,s))))
    z=emb-emb.mean(0)
    u,_,_=torch.linalg.svd(z,full_matrices=False)
    s,t=u[:,0].argsort().chunk(2)
    result.extend((torch.stack((s,t)),torch.stack((t,s))))
    return torch.stack(result),semantic


def tiles(d,part):
    return d[...,part[:,:,None],part[:,None,:]]


def split_views(d,p):
    """No full-history array is accepted after this call."""
    return tiles(d,p[:,0]),tiles(d.flip(1),p[:,1])


def roles_operator(u,v,p):
    def interpolate(g,s,t):
        observed=g[s]
        target=g[t]
        eye=torch.eye(g.shape[1],device=GPU,dtype=g.dtype)
        return target@torch.linalg.solve(observed.transpose(1,2)@observed+.4*eye,observed.transpose(1,2))
    return interpolate(u,p[:,0],p[:,1]),interpolate(v,p[:,0],p[:,1])


def stratified(g,values,seed,matched):
    labels=values.argsort().argsort()//8 if matched else torch.zeros_like(g[:,0],dtype=torch.long)
    perm=torch.arange(len(labels),device=GPU)
    for value in labels.unique():
        ids=(labels==value).nonzero().flatten()
        perm[ids]=ids[torch.randperm(len(ids),device=GPU,generator=rng(seed+int(value)))]
    return g[perm]


def row_features(a):
    q=prob(a)
    return torch.stack([a.sum(1).clamp_min(1e-20).log(),(-phi(q).sum(1)),a.diag().clamp_min(1e-20).log()],1)


def nearest(features,p,k=5):
    z=unit(features)
    sim=z[p[:,1]]@z[p[:,0]].transpose(1,2)
    val,ix=sim.topk(k,-1)
    return torch.zeros_like(sim).scatter(-1,ix,(5*val).softmax(-1))


def ridge(x,y,r):
    # x and y are training/family, writer, partition, source-by-source or target-by-target.
    xx=x.flatten(0,1).flatten(-2).transpose(0,1)
    yy=y.flatten(0,1).flatten(-2).transpose(0,1)
    u,s,v=torch.linalg.svd(xx,full_matrices=False)
    r=min(r,len(s[0]))
    lam=.1*s.square().sum(-1,keepdim=True)/s.shape[-1]
    return v[:,:r].transpose(1,2),(s[:,:r]/(s[:,:r].square()+lam))[:,:,None]*(u[:,:,:r].transpose(1,2)@yy)


def block_basis(g,nodes):
    z=g[nodes]
    w,v=torch.linalg.eigh(z.transpose(1,2)@z)
    return z@((v*(w.clamp_min(0)+.4).rsqrt()[:,None,:])@v.transpose(1,2))


def learned_transport(u,v,parts,x,y,gs,gt,rank):
    def design(nodes):
        a,b=block_basis(u,nodes),block_basis(v,nodes)
        return torch.einsum("pia,pjb->pijab",a,b).flatten(1,2).flatten(2,3)
    src=design(parts[:,0]);dst=design(parts[:,1])
    k=u.shape[1]
    xs=torch.einsum("frpc,pck->frpk",(x/gs).flatten(-2),src).unflatten(-1,(k,k))
    ys=torch.einsum("frpc,pck->frpk",(y/gt).flatten(-2),dst).unflatten(-1,(k,k))
    l,r=ridge(xs,ys,rank)
    return src@l,r@dst.transpose(1,2)


def build(m,d,train):
    ref=load_arrays(V6/"calibration"/(m+".npz"))
    pop=load_arrays(OUT/"population"/(m+".npz"))
    a,emb=ref["a"],ref["emb"]
    p,sem=parts(emb)
    x,y=split_views(d[train],p)
    book={};info={}
    def add(key,lr,group,kind="separable",k=0):
        book[key+"_l"],book[key+"_r"]=lr
        info[key]=dict(group=group,kind=kind,k=k)
    def byroles(key,u,v,group):
        add(key,roles_operator(u,v,p),group,k=u.shape[-1])
    for key in [s[:-2] for s in pop if s.endswith("_u")]:
        byroles(key,pop[key+"_u"],pop[key+"_v"],"population")
    byroles("uniform",torch.ones_like(a[:,:1]),torch.ones_like(a[:,:1]),"conventional")
    l,r=nearest(emb,p),nearest(emb,p)
    add("embedding_neighbors",(l,r),"conventional")
    for k in SIZES:
        distance=onehot(cluster(unit(emb),k,383),k)
        byroles(f"embedding_{k}",distance,distance,"conventional")
        u,v=[onehot((v.argsort().argsort()*k)//64,k) for v in (a.sum(1),a.sum(0))]
        byroles(f"strength_{k}",u,v,"conventional")
    for dim in (4,8,16,32):
        add(f"lowrank_{dim}",ridge(x,y,dim),"conventional","ridge",dim)
    add("neutral_profiles",(nearest(prob(a).sqrt(),p),nearest(prob(a.T).sqrt(),p)),"profile")
    add("zero",(torch.zeros_like(l),torch.zeros_like(r)),"zero")
    for mode in MODES:
        g=(a+1e-4).pow(.25) if mode=="scaled" else torch.ones_like(a)
        book["source_gain_"+mode]=tiles(g,p[:,0]);book["target_gain_"+mode]=tiles(g,p[:,1])
    for mode in MODES:
        gs=book["source_gain_"+mode];gt=book["target_gain_"+mode]
        if mode=="scaled":
            for rank in (4,8,16,32):
                key=f"scaled_lowrank_{rank}"
                add(key,ridge(x/gs,y/gt,rank),"conventional","ridge",rank)
                info[key]["modes"]=[mode]
        for basis in ("co_dc","tied_dc","nested","mixed"):
            for k in (4,8,16):
                name=f"{basis}_{k}"
                for rank in (4,8):
                    key=f"learned_{mode}_{name}_r{rank}"
                    lr=learned_transport(pop[name+"_u"],pop[name+"_v"],p,x,y,gs,gt,rank)
                    add(key,lr,"population","ridge",k)
                    info[key].update(basis_key=name,rank=rank,modes=[mode])
    book["parts"]=p
    return book,info,pop,ref


def add_nulls(book,info,pop,ref,choice,train_x,train_y):
    method,mode=choice.rsplit(".",1)
    cfg=info[method]
    learned="basis_key" in cfg
    basis=cfg.get("basis_key",method)
    u,v=pop[basis+"_u"],pop[basis+"_v"]
    k=u.shape[1]
    p=book["parts"];a=ref["a"]
    def transport(uu,vv):
        if learned:
            return learned_transport(uu,vv,p,train_x,train_y,book["source_gain_"+mode],book["target_gain_"+mode],cfg["rank"])
        return roles_operator(uu,vv,p)
    for name in ("matched","random"):
        ls=[];rs=[]
        for j in range(24):
            uu=stratified(u,a.sum(1),700+j*31,name=="matched")
            vv=stratified(v,a.sum(0),1700+j*31,name=="matched")
            l,r=transport(uu,vv)
            ls.append(l);rs.append(r)
        # The average of the two-sided operators is the mean of L X R^T across draws.
        book[name+"_l"],book[name+"_r"]=torch.stack(ls),torch.stack(rs)
        info[name]=dict(group=name,kind="ensemble_ridge" if learned else "ensemble",k=k,modes=[mode] if learned else MODES)
    ix=tensor(sorted(range(64),key=WORDS.__getitem__),torch.long)
    uu,vv,*_=hard(prob(ref["nulls"][0])[ix][:,ix],k,501)
    l,r=transport(uu[ix.argsort()],vv[ix.argsort()])
    book["raked_l"],book["raked_r"]=l,r
    info["raked"]=dict(group="raked",kind="ridge" if learned else "separable",k=k,modes=[mode] if learned else MODES)


def preprocess(x,variant):
    if variant=="demean":
        return x-x.mean(-1,keepdim=True)-x.mean(-2,keepdim=True)+x.mean((-1,-2),keepdim=True)
    if variant=="nonself":
        eye=torch.eye(x.shape[-1],device=GPU,dtype=torch.bool)
        return x.masked_fill(eye,0.)
    return x


def forecast(x,book,info,key,variant="all",draw=None):
    method,mode=key.rsplit(".",1)
    g=book["source_gain_"+mode]
    h=book["target_gain_"+mode]
    source=preprocess(x,variant)/g
    l,r=book[method+"_l"],book[method+"_r"]
    kind=info[method]["kind"]
    if kind=="ridge":
        assert mode in info[method].get("modes",["raw"])
        z=torch.einsum("frpc,pck->frpk",source.flatten(-2),l)
        z=torch.einsum("frpk,pkc->frpc",z,r).reshape_as(source)
    elif kind=="ensemble_ridge":
        def compute(ll,rr):
            xx=torch.einsum("frpc,pck->frpk",source.flatten(-2),ll)
            return torch.einsum("frpk,pkc->frpc",xx,rr).reshape_as(source)
        if draw is None:
            z=sum(compute(ll,rr) for ll,rr in zip(l,r))/len(l)
        else:z=compute(l[draw],r[draw])
    elif kind=="ensemble":
        if draw is None:
            z=torch.zeros_like(source)
            for ll,rr in zip(l,r):
                z+=ll@source@rr.transpose(-1,-2)
            z=z/len(l)
        else:z=l[draw]@source@r[draw].transpose(-1,-2)
    else:z=l@source@r.transpose(-1,-2)
    return preprocess(z*h,variant)


def measures(x,y,selection=slice(0,MAIN_PARTS)):
    x=x[:,:,selection];y=y[:,:,selection]
    v=x.square().mean((-1,-2));w=y.square().mean((-1,-2))
    dot=(x*y).mean((-1,-2))
    cos=dot/(v*w).sqrt().clamp_min(1e-100)
    return dict(cos=cos.mean((1,2)),dot=dot.mean((1,2)),energy=v.mean((1,2)),target=w.mean((1,2)),
                edge_sign=(x.sign()==y.sign()).double().mean((1,2,3,4)))


def direction(v,eps):
    return (v.masked_fill(v.abs()<=eps,0.).sign()+1)/2


def calibrate(p,y,train):
    z=measures(p,y)
    en=z["energy"][train].mean()
    if en<=1e-40:return 0.
    rms=(z["target"][train].mean()/en).sqrt()
    return float((z["dot"][train].mean()/en).clamp(.01*rms,10*rms))


def diagnostics(z,scale,eps,mask):
    vv={k:t[mask] for k,t in z.items()}
    active=vv["energy"]>1e-40 if scale>0 else torch.zeros_like(vv["cos"],dtype=torch.bool)
    cos=torch.where(active,vv["cos"],torch.zeros_like(vv["cos"]))
    ac=direction(cos,eps)
    flags=ac!=.5
    loss=vv["target"]+vv["energy"]*scale**2-2*vv["dot"]*scale
    return dict(n=len(ac),scale=scale,tolerance=eps,energy=float((vv["energy"]*scale**2).mean()),
        ties=int((~flags).sum()),conditional=float(ac[flags].mean()) if flags.any() else None,
        accuracy=float(ac.mean()),cosine=float(cos.mean()),mse=float(loss.mean()),
        edge_sign=float(vv["edge_sign"].mean()) if scale>0 else None)


def amplitude_and_floor(x,y,book,info,key,train,xrepeat,yrepeat):
    p=forecast(x,book,info,key)
    z=measures(p,y)
    scale=calibrate(p,y,train)
    repeat=measures(forecast(xrepeat,book,info,key),yrepeat)["cos"]
    tol=max(1e-10,4*float((repeat-z["cos"][:1]).abs()))
    return z,scale,tol


def choose(table,groups):
    cand=[r for r in table if r["group"] in groups]
    return max(cand,key=lambda r:(r["cosine"],r["accuracy"],-r["dynamic"],r["key"]))["key"]


def fit_model(m):
    _,p,ok,splits=old(m)
    d=contrast(p)
    book,info,pop,ref=build(m,d,splits["train"]&ok)
    pp=book["parts"]
    x,y=split_views(d,pp)
    qa=load_arrays(V6/"precision"/m/"N000.npz")["alternate"]
    xa,ya=split_views(contrast(qa[None]),pp)
    fits={};rows=[];metric={}
    def score(keys):
        for name in keys:
            for mode in info[name].get("modes",("raw",) if info[name]["kind"]=="ridge" else MODES):
                key=name+"."+mode
                z,sc,ep=amplitude_and_floor(x,y,book,info,key,splits["train"]&ok,xa,ya)
                fits[key]=dict(scale=sc,tolerance=ep)
                metric[key]=z
                for split in ("train","validate","test"):
                    tag=info[name]
                    rows.append(dict(model=m,key=key,group=tag["group"],split=split,
                        dynamic=(tag["k"] if tag["kind"]=="ridge" and tag["group"]=="conventional" else tag["k"]**2),
                        **diagnostics(z,sc,ep,ok&splits[split])))
    score(list(info))
    validation=lambda:[v for v in rows if v["split"]=="validate"]
    selected=choose(validation(),["population"])
    baseline=choose(validation(),["conventional"])
    train=splits["train"]&ok
    add_nulls(book,info,pop,ref,selected,x[train],y[train])
    score(["matched","random","raked"])
    null=choose(validation(),["matched"])
    choice=dict(population=selected,conventional=baseline,matched=null)
    checked={}
    for key in choice.values():
        # Poison every cell outside S×S in each wording in each view before extracting the observation.
        poisoned=[]
        for h,(s,t) in enumerate(pp):
            dirty=torch.full_like(d[:1],torch.nan)
            dirty[...,s[:,None],s[None,:]]=d[:1,...,s[:,None],s[None,:]]
            assert torch.equal(dirty[...,s[:,None],s[None,:]],x[:1,:,h])
            assert torch.isnan(dirty[...,t[:,None],t[None,:]]).all()
            poisoned.append(dirty[...,s[:,None],s[None,:]])
        copied=torch.stack(poisoned,2)
        assert torch.equal(forecast(copied,book,info,key),forecast(x[:1],book,info,key))
        checked[key]=len(pp)*2
    for key,z in metric.items():
        for k,v in z.items():
            book["archive_"+key+"_"+k]=v
    book["eligibility"]=ok
    for k,v in splits.items():book["split_"+k]=v
    keep={k.rsplit(".",1)[0] for k in choice.values()}|{"random","raked","uniform","embedding_neighbors","neutral_profiles","zero","co_dc_8","mixed_8","strength_8","embedding_8","lowrank_4","lowrank_8"}
    book={k:v for k,v in book.items() if not k.endswith(("_l","_r")) or k[:-2] in keep}
    checkpoint(OUT/"observers"/(m+".npz"),**book)
    return rows,dict(choices=choice,fits=fits,methods=info,poisoned_views=checked)


def run(args,device):
    allrows=[];models={}
    for m in MODELS:
        rows,models[m]=fit_model(m);allrows+=rows
        print(m,models[m]["choices"],flush=True)
    rows_csv("observer_development.csv",allrows)
    put(OUT/"observers.json",dict(models=models,device=device,primary_views=MAIN_PARTS,
        selection="Maximum independent archival-validation mean cosine, then accuracy, fewer dynamic coordinates and key. Masked subnetwork inputs alone are supplied to forecast. The two final distant views are secondary."))
