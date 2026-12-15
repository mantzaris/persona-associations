"""Exploratory explanatory panels and conditional checks; no primary decision reads these outputs."""
from .secondary import *
from .representations import randomized_labels,pooled_basis
from .alignment import archive_pair
from .networks import wordpair
from phase4.design import original


def self_populations(m,p):
    fs,oldp,ok=archive(m,6);d=contrast(oldp);q=contrast(p);s0,t0=partitions()[0]
    tr,va=panels(m);a=refs(m)["a"][:64,:64];pop=load_arrays(V7/"population"/(m+".npz"))
    u=pop["co_dc_8_u"].argmax(1);v=pop["co_dc_8_v"].argmax(1)
    raw=(8*u[:,None]+v[None,:]).flatten()
    gen=[randomized_labels(a,j,True,(u,v)) for j in range(24)]
    same=torch.ones_like(raw,dtype=torch.double)
    rows=[]
    for sm,tm in (("diag","diag"),("diag","off"),("off","diag"),("off","off"),("all","all")):
        s,t=coordinates(s0,sm),coordinates(t0,tm)
        x,y=matrices(d,s,t);xh,yh=matrices(q,s,t)
        for name,labels in (("semantic",[raw]),("matched_random",gen)):
            seeds=[];ang=[];occupied=[]
            for part in labels:
                bs=pooled_basis(part,same,s,64);bt=pooled_basis(part,same,t,64)
                xs,yt=x@bs,y@bt
                best=None
                for alpha in (.03,.3,3.):
                    rr=fit_ridge(xs[tr],yt[tr],alpha,8)
                    pred=((xs[va]@rr["l"]@rr["r"])@bt.T)
                    value=angle(pred,y[va]).mean().item()
                    if best is None or value>best[0]:best=(value,alpha)
                rr=fit_ridge(xs[ok],yt[ok],best[1],8)
                score=angle((((xh@bs)@rr["l"]@rr["r"])@bt.T),yh)
                seeds.append(orient(score));ang.append(score);occupied.append((bs.abs().sum(0)>0).sum())
            aa=torch.stack(seeds).mean(0);vv=torch.stack(ang).mean(0)
            rows.append(dict(model=m,source=sm,target=tm,representation=name,seeds=len(labels),accuracy=interval(aa,584)["mean"],
                lo=interval(aa,584)["lo"],hi=interval(aa,584)["hi"],cosine=float(vv.mean()),active_groups=float(torch.stack(occupied).double().mean())))
    return rows


def lexical(m,phase):
    pack,g,gl,rr=packed(m);ss,tt=partitions()[0]
    def arrays(z,ids,fs,meta):
        off=~eye(32).bool();x=(z[:,0,0].sqrt()-z[:,0,1].sqrt())[:,off];y=(z[:,1,0].sqrt()-z[:,1,1].sqrt())[:,off]
        size=tensor([[r["rows"][0]["anchor_offset"],r["rows"][2]["anchor_offset"]] for r in meta])
        vocab=tensor([[len(set(" ".join(w for qa in original(f,r) for w in qa).lower().split())) for r in (0,1)] for f in fs])
        lex=tensor([[sum(len(set(" ".join(qa).lower().split())&set(WORDS)) for qa in original(f,r)) for r in (0,1)] for f in fs])
        mask=~eye(32).bool();covered=z[:,:,:,mask].sum(-1).mean(-1)/32
        features=torch.stack((size,vocab,lex,covered),-1)
        return x,y,features
    f,p,ok=archive(m,6);fs0=[w for w,n in zip(f,ok.tolist()) if n];ids0=[w["id"] for w in fs0]
    train=restrict(p[ok],ss,tt);meta=[read(V6/"core"/m/(k+".json")) for k in ids0]
    tx,ty,c=arrays(train,ids0,fs0,meta)
    if phase=="historical":
        f,p,b=archive(m,7);fs=[w for w,n in zip(f,b.tolist()) if n];ids=[w["id"] for w in fs]
        z=restrict(p[b],ss,tt);meta=[read(V7/"core"/m/(k+".json")) for k in ids]
    else:
        ids=read(OUT/"design.json")["assigned"];z,b,meta=observations(m,ids);f={w["id"]:w for w in read(DATA/"families.json")}
        ids=[k for k,n in zip(ids,b.tolist()) if n];fs=[f[k] for k in ids];z=z[b];meta=[r for r,n in zip(meta,b.tolist()) if n]
    xx,yy,h=arrays(z,ids,fs,meta)
    mean=c.mean(0);std=c.std(0).clamp_min(1e-10);c=(c-mean)/std;h=(h-mean)/std
    def orth(v,cc):
        patterns=torch.cat((v.mean(0,keepdim=True),cc.T@v/len(v)))
        _,ev,val=torch.linalg.svd(patterns,full_matrices=False)
        return val[ev>ev[0]*1e-8]
    us,ut=orth(tx,c[:,0]),orth(ty,c[:,1])
    pre=graph_predict(residual(xx,us),g,yy.shape[-1])
    sim=(unit(residual(pre,ut))@unit(residual(yy,ut)).T).abs()
    raw=match_scores(graph_predict(residual(xx,g["mean_x"]),g,yy.shape[-1]),yy,g)
    groups=historical_blocks(fs,torch.ones(len(fs),device=GPU,dtype=torch.bool),4,"fresh" if phase=="fresh" else "schedule")
    results=[];out=[]
    for block in groups:
        mat=sim[block][:,block];obs=raw[block][:,block]
        allowed=torch.cdist(h[block,0],h[block,1]);allowed.fill_diagonal_(torch.inf)
        hard=allowed.argmin(1)
        results.append(torch.stack((retrieval(mat)["top1"].mean(),retrieval(mat)["excess"].mean(),(obs.diagonal()-obs[arange(4),hard]).mean())))
    vals=torch.stack(results)
    return dict(blocks=len(groups),projected_top1=interval(vals[:,0],511),projected_excess=interval(vals[:,1],511),
        nearest_nuisance_wrong_excess=interval(vals[:,2],511),nuisances=["prompt tokens","distinct lexical forms","probe-word overlap","observed off-diagonal named mass"],
        estimator="Source and target nuisance directions fit separately on Phase 6. Projection is odd in the anonymously oriented target. Hardest distractor minimizes separate training-standardized nuisance distance within its matched quartet.")


def alignment_example(phase):
    f,z=archive_pair(6);h,q=archive_pair(7 if phase=="historical" else "fresh");result={}
    for j,(m,t) in enumerate((("qwen","phi"),("phi","qwen"))):
        x,y=z[j],z[1-j];xx,yy=q[j],q[1-j]
        r=fit_ridge(x,y,.3,8);pred=xx@r["l"]@r["r"]
        vals=cos(pred,yy.flip(1)).mean(1)
        raw=cos(xx,yy.flip(1)).mean(1)
        indices=vals.argsort();sel=[int(indices[0]),int(indices[len(h)//2]),int(indices[-1])]
        lt=torch.linalg.qr(r["l"],mode="reduced").R;rt=torch.linalg.qr(r["r"].T,mode="reduced").R
        sv=torch.linalg.svdvals(lt@rt.T)
        si=r["l"].square().sum(1).argsort(descending=True)[:8];ti=r["r"].square().sum(0).argsort(descending=True)[:8]
        b=r["l"][si]@r["r"][:,ti]
        result[m]=dict(source=m,target=t,source_labels=[wordpair(int(i)) for i in si],target_labels=[wordpair(int(i)) for i in ti],
            loadings=b.tolist(),singular_values=sv.tolist(),cases=[dict(family=h[k]["id"],topics=h[k]["topics"],raw=float(raw[k]),paired=float(vals[k])) for k in sel])
    return result


def interventional_nodes(m):
    design=read(OUT/"design.json");ids=design["different"]
    vals=[]
    for key in ids:
        p,b,_=read_measure(m,key,"core");q,c,_=read_measure(m,key,"different")
        if b and c:vals.append((p,q))
    a,b=[torch.stack(v) for v in zip(*vals)];neutral=refs(m)["a"][:64,:64]
    ew=neutral.masked_fill(eye(64).bool(),-1).argmax(1);ids=neutral.diagonal().argsort(descending=True)[:6]
    rows=[]
    for w in ids.tolist():
        for label,laws in (("unrestricted",a),("different",b)):
            for j in range(4):
                rows.append(dict(model=m,word=WORDS[w],external=WORDS[int(ew[w])],prompt=label,cell=j,families=len(laws),
                    self_probability=float(laws[:,j,w,w].mean()),external_probability=float(laws[:,j,w,ew[w]].mean())))
    return rows


def run(args,device):
    phase=args[0];models={};rows=[];ipr=[]
    for m in MODELS:
        if phase=="fresh":
            _,p=full_cohort(m,"core");ipr+=interventional_nodes(m)
        else:
            _,p,b=archive(m,7);p=p[b]
        rows+=self_populations(m,p)
        models[m]=lexical(m,phase)
    table("self_population_refit_"+phase,rows)
    if ipr:table("self_trajectories",ipr)
    put(OUT/("diagnostics_"+phase+".json"),dict(device=device,lexical=models,cross_architecture=alignment_example(phase)))
