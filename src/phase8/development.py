"""Historical selection on Phase 6 followed by external historical scoring on Phase 7."""
import itertools
from .operators import *


def historical_blocks(fs,ok,k=4,match="schedule"):
    groups={}
    for i,(f,eligible) in enumerate(zip(fs,ok.tolist(),strict=True)):
        if not eligible:continue
        key=f.get("block") if match=="fresh" else f["index"]%16
        groups.setdefault(key,[]).append(i)
    return [tensor(v[j:j+k],torch.long) for v in groups.values() for j in range(0,len(v)-k+1,k)]


def match_scores(z,y,g):
    z=residual(z,g["mean_y"]);y=residual(y,g["mean_y"])
    return (unit(z)@unit(y).T).abs()


def retrieval(score,eps=1e-9):
    """Rows are queries, columns are anonymized candidates. Average over numerical ties."""
    k=len(score)
    truth=score.diagonal()[:,None]
    better=(score>truth+eps).sum(1)
    tied=((score-truth).abs()<=eps).sum(1)
    r=arange(k)+1
    weights=((r[None,:]>better[:,None])&(r[None,:]<=better[:,None]+tied[:,None])).double()/tied[:,None]
    diff=(score.diagonal()-(score.sum(1)-score.diagonal())/(k-1))
    return dict(top1=weights[:,0],top2=weights[:,:min(2,k)].sum(1),mrr=(weights/r).sum(1),excess=diff)


def historical_retrieval(x,y,g,blocks):
    score=match_scores(graph_predict(residual(x,g["mean_x"]),g,y.shape[-1]),y,g)
    rows=[retrieval(score[idx][:,idx]) for idx in blocks]
    return {k:torch.stack([r[k].mean() for r in rows]) for k in rows[0]} if rows else {}


def angle(pred,y):
    return cos(pred,y.flip(1)).mean(1)


def source_set(m,mask="off",view=0,tm=None):
    fs,p,ok=archive(m,6)
    s,t=partitions()[view]
    s,t=coordinates(s,mask),coordinates(t,tm or mask)
    x,y=matrices(contrast(p),s,t)
    return x,y,s,t,ok


def tuning(m):
    x,y,s,t,ok=source_set(m)
    tr,va=panels(m)
    a=refs(m)["a"][:64,:64]
    ns,nt=a.flatten()[s],a.flatten()[t]
    graphs=[];globals_=[];ridges=[]
    for k in (16,32,64,128):
        for h in (2,4,8):
            g=fit_graph(x[tr],y[tr],ns,nt,k,h)
            v=angle(graph_predict(x[va],g,len(t)),y[va])
            graphs.append(dict(k=k,layers=h,mean=float(v.mean())))
    for name in ("temperature","marginals","pc1","pc4","pc8"):
        for alpha in (.03,.3,3.):
            g=fit_global(x[tr],y[tr],s,a,name,alpha)
            v=angle(global_predict(x[va],g),y[va])
            globals_.append(dict(name=name,alpha=alpha,mean=float(v.mean())))
    for alpha in (.003,.03,.3,3.):
        for rank in (4,16,None):
            g=fit_ridge(x[tr],y[tr],alpha,rank)
            v=angle(x[va]@g["l"]@g["r"],y[va])
            ridges.append(dict(alpha=alpha,rank=rank,mean=float(v.mean())))
    # Full ridge competes on its own; low-rank is an additional comparator.
    best=lambda rows:max(rows,key=lambda r:r["mean"])
    return dict(graph=best(graphs),global_model=best(globals_),ridge=best([r for r in ridges if r["rank"] is None]),
                reduced=best([r for r in ridges if r["rank"] is not None]),grid=graphs+globals_+ridges)


def fitted(m,cfg,x,y,s,t):
    a=refs(m)["a"][:64,:64];ns,nt=a.flatten()[s],a.flatten()[t]
    v=cfg["graph"];k=min(v["k"],len(s),len(t))
    graph=fit_graph(x,y,ns,nt,k,min(v["layers"],k))
    v=cfg["global_model"];glob=fit_global(x,y,s,a,v["name"],v["alpha"])
    v=cfg["ridge"];ridge=fit_ridge(x,y,v["alpha"])
    v=cfg["reduced"];rr=fit_ridge(x,y,v["alpha"],v["rank"])
    return graph,glob,ridge,rr


def predict_all(x,y,graph,glob,r,rr):
    g=graph_predict(x,graph,y.shape[-1])
    null=torch.stack([angle(graph_predict(x,graph,y.shape[-1],random_routes(graph,j)),y) for j in range(24)])
    return dict(graph=angle(g,y),null=null.mean(0),global_model=angle(global_predict(x,glob),y),
                ridge=angle(x@r["l"]@r["r"],y),reduced=angle(x@rr["l"]@rr["r"],y)),null


def graph_validity(g):
    k=len(g["i"]);a=arange(k);ix=g["indices"];target=a.expand_as(ix)
    def adjacency(route):
        mat=g["sx"].new_zeros(k,k);mat[route,target]=g["weights"][:,None].expand_as(route)
        return mat
    adj=adjacency(ix)
    assert (g["weights"].abs()>1e-12).all() and (adj!=0).sum()==ix.numel()
    diffs=[];moves=[];dist=[]
    desc=g["source_descriptor"]
    for j in range(24):
        route=random_routes(g,j);b=adjacency(route)
        for z in (lambda h:h.clamp_min(0),lambda h:(-h).clamp_min(0),lambda h:(h>0).double(),lambda h:(h<0).double()):
            for axis in (0,1):diffs.append(float((z(adj).sum(axis)-z(b).sum(axis)).abs().max()))
        moves.append(float((b.ne(0)&adj.eq(0)).sum()/adj.ne(0).sum()))
        dist.append(((desc[route]-desc[ix]).abs()/desc.std(0).clamp_min(1e-12)).mean((0,1)))
    assert max(diffs)<1e-11
    return dict(max_node_signed_strength_or_degree_error=max(diffs),new_link_fraction=sum(moves)/len(moves),
                mean_standardized_covariate_distance=torch.stack(dist).mean(0).tolist(),
                weights=g["weights"].tolist(),links=ix.numel(),source_count=k,target_count=k,
                source_cues=len(g["i"].unique()),unique_meaning="source_count is the count of distinct association cells")


def comparison(m,cfg,reverse=False):
    fromphase,tophase=(7,6) if reverse else (6,7)
    _,p,eligible=archive(m,fromphase)
    fs,ev,ok=archive(m,tophase)
    s,t=[coordinates(w,"off") for w in partitions()[0]]
    x,y=matrices(contrast(p[eligible]),s,t);xx,yy=matrices(contrast(ev),s,t)
    graph,glob,r,rr=fitted(m,cfg,x,y,s,t)
    v,null=predict_all(xx,yy,graph,glob,r,rr)
    blocks=historical_blocks(fs,ok)
    matching=historical_retrieval(xx[:,0],yy[:,1],graph,blocks)
    single=graph_predict(xx[:,0],graph,len(t))
    rows=[]
    for idx in blocks:
        z=single[idx];b=yy[idx,1];same=cos(z,b).mean()
        cross=(unit(z)@unit(b).T)
        rows.append([float(same),float((cross.sum()-cross.diagonal().sum())/(len(idx)*(len(idx)-1)))])
    per={k:interval(z[ok],519) for k,z in v.items()}
    if not reverse:
        packed=dict(s=s,t=t)
        for key,val in (("graph",graph),("global",glob),("ridge",r),("rr",rr)):prefixed(packed,key,val)
        # All historical maps are stored as two low-rank ridge factors or compact matchings.
        checkpoint(OUT/"operators"/(m+".npz"),**packed)
        checkpoint(OUT/"historical"/(m+".npz"),**v,null_seeds=null,ok=ok,**{"match_"+k:u for k,u in matching.items()},
                   block_indices=torch.stack(blocks),single_graph=cos(single,yy[:,1]),
                   single_null=torch.stack([cos(graph_predict(xx[:,0],graph,len(t),random_routes(graph,j)),yy[:,1]) for j in range(24)]).mean(0),
                   single_global=cos(global_predict(xx[:,0],glob),yy[:,1]),source_substitution=tensor(rows))
    valid=graph_validity(graph)
    valid["source_cues"]=int((s[graph["i"]]//64).unique().numel())
    valid["target_cues"]=int((t[graph["j"]]//64).unique().numel())
    return dict(n=int(ok.sum()),blocks=len(blocks),scores=per,orientations={k:interval(orient(z[ok]),520) for k,z in v.items()},
                matching={k:interval(z,521) for k,z in matching.items()},replacement=tensor(rows).mean(0).tolist(),null=valid)


def run(args,device):
    res={}
    for m in MODELS:
        cfg=tuning(m)
        res[m]=dict(selection=cfg,forward=comparison(m,cfg),reverse=comparison(m,cfg,True))
        print(m,cfg["graph"],res[m]["forward"]["matching"],flush=True)
    put(OUT/"development.json",dict(device=device,models=res,vocabulary=WORDS,
        definition="Tuning is confined to Phase 6 training and validation. Forward refits eligible Phase 6 and tests Phase 7. Reverse applies the same family-selected specification on the opposite archives and is exploratory. Historical quartets match index modulo 16; fresh quartets address residual topic and author confounding." ))
