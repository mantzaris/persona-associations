"""Fixed-coordinate atlas built directly from the archived full-probability measurements."""
import matplotlib.pyplot as plt
import matplotlib.colors as mc
import torch
from persona_associations.graphs import association,offdiag
from .common import *
from .archive import archive_data,CASES
from .blocks import load_arrays,unit_path,metadata_path
from .materials import ANCHORS
from .network import community,leading_union
from .export import layout,export
from .drawing import graph,triptych,save,spaced_labels,INK,PLUS,MINUS,COLORS

def panel_axes(nodes):
    return [[r["x"],r["y"]] for r in nodes],[r["community"] for r in nodes],[r["incoming"] for r in nodes]
def overview(path,names,nodes,weights,keep,title,caption,labels=None):
    if len(names)>32:
        large_overview(path,names,nodes,weights,keep,caption)
        return
    fig,ax=plt.subplots(figsize=(17,12))
    fig.subplots_adjust(left=.01,right=.99,bottom=.065,top=.945)
    graph(ax,names,*panel_axes(nodes),weights.tolist(),keep.tolist(),labels=labels)
    ax.set_title(title,loc="left",color=INK,fontsize=22,pad=7)
    fig.text(.035,.025,caption,fontsize=12,color=INK)
    save(fig,FIG/path)
def large_overview(path,names,nodes,weights,keep,caption):
    fig=plt.figure(figsize=(14.8,7.4))
    grid=fig.add_gridspec(3,2,width_ratios=[2.05,1],left=.02,right=.97,bottom=.16,
                          top=.91,wspace=.18,hspace=.65)
    atlas=fig.add_subplot(grid[:,0])
    graph(atlas,names,*panel_axes(nodes),weights.tolist(),keep.tolist(),
          spaced_size={64:8.2,128:6.5,256:5.2}[len(names)])
    atlas.set_title("Pooled association network",loc="left",fontsize=15,color=INK)
    for row,cue in enumerate(("foot","chicken","key")):
        ax=fig.add_subplot(grid[row,1])
        ranked=weights[names.index(cue)].topk(3)
        values=(ranked.values*100).tolist()
        ax.barh(range(3),values,color="#477795",height=.38)
        ax.set_yticks(range(3),[names[j] for j in ranked.indices.tolist()],fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0,118)
        ax.set_xticks([0,25,50,75,100],["0","25","50","75","100%"])
        ax.tick_params(axis="both",length=0,labelsize=9)
        ax.grid(axis="x",alpha=.16)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.set_title("Strongest responses to “"+cue+"”",loc="left",fontsize=12,color=INK)
        for i,value in enumerate(values):
            ax.text(value+1.5,i,f"{value:.2f}%",va="center",fontsize=9,color=INK)
    fig.text(.04,.045,caption.split("   All labels")[0],fontsize=10,color=INK)
    save(fig,FIG/path)

def getlogs(fid,ai,m):
    return torch.stack([load_arrays(unit_path("qwen",fid,ai,k))["logp"][:m,:m] for k in ("base1","base2","relation1","relation2")])
def trace(case,names,p,ci,targets):
    return [dict(target=names[j],A1=float(p[0,ci,j]),A2=float(p[1,ci,j]),B1=float(p[2,ci,j]),B2=float(p[3,ci,j]),
                 delta=float((p[2:,ci,j].mean()-p[:2,ci,j].mean()))) for j in targets]
def ego(case,names,p,cue):
    ci=names.index(cue);a,b=p[:2].mean(0),p[2:].mean(0)
    ix=torch.maximum(a[ci],b[ci]).topk(5).indices.tolist();small=[cue]+[names[j] for j in ix]
    fig,axes=plt.subplots(1,2,figsize=(13,3.15));fig.subplots_adjust(left=.13,right=.985,top=.86,bottom=.19,wspace=.50)
    for ax,side,color,title in zip(axes,(a,b),("#336899","#ad6241"),("A","B")):
        y=list(range(5))[::-1];out=side[ci,ix].tolist();incoming=side[ix,ci].tolist()
        ax.hlines(y,0,out,color=color,lw=2);ax.scatter(out,y,color=color,zorder=3,s=33,label=cue+" → word")
        ax.scatter(incoming,y,s=28,facecolors="white",edgecolors=color,zorder=3,label="word → "+cue)
        ax.set_yticks(y,small[1:]);ax.set_xlim(-.025,1.025);ax.set_xticks([0,.25,.5,.75,1],["0","25","50","75","100%"])
        ax.spines[["right","top","left"]].set_visible(False);ax.tick_params(length=0);ax.grid(axis="x",alpha=.17)
        ax.set_title(title+"    "+cue,loc="left",color=INK,fontweight="bold");ax.legend(loc="lower right",fontsize=8)
    save(fig,FIG/("ego_"+case))
def community_figure(names,p):
    a,b=p[:2].mean(0),p[2:].mean(0)
    x,y=community(a),community(b)
    table=torch.nn.functional.one_hot(x).double().T@torch.nn.functional.one_hot(y).double()
    order=table.argmax(0).argsort(stable=True);table=table[:,order]
    fig,ax=plt.subplots(figsize=(9,6));fig.subplots_adjust(left=.25,bottom=.25,right=.97,top=.95)
    ax.imshow(table.tolist(),cmap="Blues",aspect="auto")
    def labels(g,keys):
        return [" / ".join(names[i] for i in torch.where(g==j)[0][:2].tolist()) for j in keys]
    ax.set_yticks(range(table.shape[0]),labels(x,range(table.shape[0])))
    ax.set_xticks(range(table.shape[1]),labels(y,order.tolist()),rotation=34,ha="right")
    for i,row in enumerate(table.tolist()):
        for j,num in enumerate(row):
            if num:ax.text(j,i,str(int(num)),ha="center",va="center",color="white" if num>float(table.max())*.56 else INK)
    ax.set_xlabel("Partner swap • example members");ax.set_ylabel("Initial roster • example members")
    save(fig,FIG/"community_overlap")
def temporal(names):
    import gzip,json
    base=OUT/"time/ordinary04";arr=load_arrays(base/"matrices.npz")
    snap=[4,8,12,16,32];ref=torch.stack([association(arr[key])[1] for key in ("ref0_-1","ref0_1","ref1_-1","ref1_1")]).mean(0)
    ps=[association(arr[f"reversal_{t:02d}"])[1] for t in snap]
    nodes=layout("temporal16",names,ref);keep=torch.zeros_like(ref,dtype=torch.bool)
    for p in ps:keep|=leading_union(p,p,3)
    fig,axes=plt.subplots(1,len(snap),figsize=(20,4.5))
    fig.subplots_adjust(left=.005,right=.995,wspace=.02,top=.9,bottom=.11)
    for ax,t,p in zip(axes,snap,ps):
        graph(ax,names,*panel_axes(nodes),p.tolist(),keep.tolist());ax.set_title(f"Exchange {t}",loc="left",color=INK)
    fig.text(.014,.025,f"Same {int(keep.sum())} links at every checkpoint   •   Four independent endpoint references set the positions and node sizes",color=INK)
    save(fig,FIG/"temporal_networks")
def multilayer(names,nodes,p):
    from matplotlib.patches import ConnectionPatch
    a,b=p[:2].mean(0),p[2:].mean(0);i=names.index("foot")
    chosen=[i,*torch.maximum(a[i],b[i]).topk(6).indices.tolist()]
    local=[names[j] for j in chosen];ns=[nodes[j] for j in chosen]
    xy,groups,sizes=panel_axes(ns)
    # Use the same local zoom on both planes.
    x=torch.tensor(xy,device=GPU);mid=(x.amax(0)+x.amin(0))/2
    xy=((x-mid)/(x-mid).abs().max().clamp_min(.01)).tolist()
    mask=leading_union(a,b,5)[chosen][:,chosen]
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    fig.subplots_adjust(left=.01,right=.99,wspace=.28,top=.91,bottom=.1)
    for ax,weights,title in zip(axes,(a,b),("Initial roster","Changed partnerships")):
        graph(ax,local,xy,groups,sizes,weights[chosen][:,chosen].tolist(),mask.tolist(),focus="foot")
        ax.set_title(title,loc="left",color=INK)
    for j in (0,1,2):
        figure_edge=ConnectionPatch(xy[j],xy[j],"data","data",axesA=axes[0],axesB=axes[1],linestyle=(0,(2,4)),linewidth=.75,color="#b8a5a0",alpha=.67,zorder=-1)
        fig.add_artist(figure_edge)
    fig.text(.025,.022,"Curved arrows show measured cue-to-response shares in the full 32-word panel. Dotted cross-panel lines identify the same concept in both layers.",color=INK)
    save(fig,FIG/"multilayer")
def geometry_figure(fid,ai,names):
    log=getlogs(fid,ai,32);r=association(log)[0];g=torch.stack([load_arrays(unit_path("qwen",fid,ai,k))["geometry"][2] for k in ("base1","base2","relation1","relation2")])
    dg=g[2]-g[0];dr=r[3]-r[1];dr=(dr+dr.T)/2;mask=torch.triu(offdiag(32),1)
    x,y=dg[mask],dr[mask];hidden=g[0].double()
    k=(hidden-hidden.mean(0)-hidden.mean(1,keepdim=True)+hidden.mean())/2
    eig,v=torch.linalg.eigh(k);xy=v[:,-2:]*eig[-2:].clamp_min(0).sqrt()
    frac=float(eig[-2:].sum()/eig.clamp_min(0).sum());cx,cy=xy.T.tolist()
    fig,axes=plt.subplots(1,2,figsize=(13,5));fig.subplots_adjust(left=.08,right=.98,bottom=.16,top=.86,wspace=.32)
    axes[0].scatter(cx,cy,c="#336899",s=22)
    spaced_labels(axes[0],names,list(zip(cx,cy)),7.5)
    axes[0].set_title(f"Layer 21 cue positions  •  {100*frac:.1f}% of centered variance",loc="left")
    axes[0].set_xlabel("Second principal coordinate");axes[0].set_ylabel("First principal coordinate")
    axes[1].scatter(x.tolist(),y.tolist(),s=11,c=PLUS,alpha=.43);axes[1].axhline(0,c="#b7c3cb",lw=.8);axes[1].axvline(0,c="#b7c3cb",lw=.8)
    axes[1].set_title("496 cue pairs  •  opposite rewrites",loc="left")
    axes[1].set_xlabel("Change in normalized negative squared distance");axes[1].set_ylabel("Change in symmetric adjusted log probability")
    for ax in axes:ax.spines[["right","top"]].set_visible(False)
    save(fig,FIG/"geometry_network")
def build():
    families={f["id"]:f for f in json_at(OUT/"materials.json") if f["split"]=="evaluate"}
    anchors=json_at(OUT/"freeze.json")["anchors"];ai=anchors[0];allwords=json_at(OUT/"panel.json")
    rs={};pools={};nodes={};names=allwords[:32]
    for m in (32,64,128,256):
        ids=[fid for fid in families if json_at(metadata_path("qwen",fid,ai))["concepts"]>=m]
        ps=[]
        for fid in ids:
            logs=getlogs(fid,ai,m);r,p,ms=association(logs);ps.append(p.mean(0))
            if m==32:rs[fid]=p
        pools[m]=torch.stack(ps).mean(0);nodes[m]=layout("panel"+str(m),allwords[:m],pools[m])
        keep=offdiag(m) if m==32 else leading_union(pools[m],pools[m],5)
        overview("complete_"+str(m),allwords[:m],nodes[m],pools[m],keep,
            f"{m} concepts in the measured association network",
            f"Mean conditional share across {len(ids)} setting{'s' if len(ids)!=1 else ''}, both rewrites and the two relationship conditions.   {int(keep.sum()):,} displayed of {m*(m-1):,} directed links.   All labels are available at vector zoom.")
    for m in (32,128,256):
        logs=getlogs("E08",ai,m);r,p,_=association(logs)
        export("E08_"+str(m),allwords[:m],nodes[m],p,dict(model="Qwen2.5-7B-Instruct",anchor=ANCHORS[ai][0],answer=ANCHORS[ai][1],topic_A="original partnerships",topic_B="changed partnerships",source="E08 first registered anchor. All six measured histories archived in measurements/qwen."),r,logs)
    # Compare five- and ten-neighbor display choices on the same reference coordinates.
    p=rs["E08"];a,b=p[:2].mean(0),p[2:].mean(0)
    overview("density10",names,nodes[32],a,leading_union(a,b,10),"A denser view of the fossil catalog roster","Union of the ten strongest responses per cue in either context. The primary statistic uses every directed edge.")
    sets=torch.stack(list(rs.values()))
    pooled=sets.mean(1)
    backbone=sets.amin(1).median(0).values
    delta=sets[:,2:].mean(1)-sets[:,:2].mean(1);variability=delta.abs().median(0).values
    fig,axes=plt.subplots(1,2,figsize=(13,6));fig.subplots_adjust(left=.01,right=.99,top=.91,bottom=.08,wspace=.03)
    for ax,w,title in zip(axes,(backbone,variability),("Persistent links","Context-sensitive links")):
        keep=leading_union(w,w,3);graph(ax,names,*panel_axes(nodes[32]),w.tolist(),keep.tolist())
        ax.set_title(title,loc="left",color=INK)
    fig.text(.015,.015,"Left: median family minimum across four wordings/conditions.    Right: median absolute change after a partner swap.    Both panels show three links per cue on the same share scale.",fontsize=9,color=INK)
    save(fig,FIG/"backbone")
    cohort=pooled.mean(0);keep=offdiag(32)
    dump_gz(NET/"backbone_edges.csv.gz",[dict(cue=names[i],target=names[j],median_min=float(backbone[i,j]),median_abs_shift=float(variability[i,j])) for i,j in torch.nonzero(keep).tolist()])
    archive_names,old=archive_data();cases=[];oldinfo={r["pair"]:r for r in json_at(OUT/"reference_cases.json")}
    for cid,p in old.items():
        info=oldinfo[cid];cue=info["cue"];ci=names.index(cue);assert names==archive_names
        cases.append(dict(id=cid,family=cid,cue=cue,selection="Historical illustration selected in Phase 1",figure="reference_"+cid,topics=info["topics"],
            question=info["question"],answer=info["answer"],excerpts=info["excerpts"],edges=trace(cid,names,p,ci,[names.index(w) for w in info["targets"]]),dense_edges=info["dense_edges"]))
        ego(cid,names,p,cue)
    ids=list(rs);strength=delta.abs().mean(-1)
    j=int(strength.argmin());stable_id,ci=divmod(j,32)
    repeated=(sets[:,2]-sets[:,0])*(sets[:,3]-sets[:,1])>0
    flat=delta.abs().masked_fill(~repeated,-1).flatten().argmax().item();idx,edge=divmod(flat,32*32);cueidx,tgt=divmod(edge,32)
    selected=[("E08","foot","E08","Prespecified"),("E09","chicken","E09","Prespecified"),("E10","key","E10","Prespecified"),("E11","chef","E11","Prespecified"),
        (ids[stable_id],names[ci],"stable","Exploratory smallest average absolute row change"),(ids[idx],names[cueidx],"extreme","Exploratory largest directionally repeated edge change")]
    for fid,cue,cid,why in selected:
        p=rs[fid];a,b=p[:2].mean(0),p[2:].mean(0);f=families[fid];ci=names.index(cue)
        kw=leading_union(a,b,5)
        triptych(FIG/("case_"+cid),names,*panel_axes(nodes[32]),a.tolist(),b.tolist(),(b-a).tolist(),kw.tolist(),["Initial roster","Partner swap"],cue)
        j=int((a[ci]+b[ci]).argmax());difference=(b[ci]-a[ci]).abs().clone();difference[[ci,j]]=-1
        targets=[j,int(difference.argmax())]
        if cid=="extreme" and tgt not in targets:targets[-1]=tgt
        cases.append(dict(id=cid,family=fid,cue=cue,selection=why,figure="case_"+cid,topics=[f["setting"],"same setting with changed partners"],
            question=ANCHORS[ai][0],answer=ANCHORS[ai][1],excerpts={k:f["versions"][v][-1]["content"] for k,v in zip(PASSES,("base1","base2","relation1","relation2"))},
            edges=trace(cid,names,p,ci,targets),dense_edges=int(kw.sum())))
        ego(cid,names,p,cue)
    community_figure(names,rs["E08"]);multilayer(names,nodes[32],rs["E08"]);temporal(allwords[:16]);geometry_figure("E08",ai,names)
    atomic_json(OUT/"atlas_cases.json",cases)
    atomic_json(OUT/"backbone_summary.json",dict(heldout_families=len(ids),leader_constant_all_cases=int((sets.argmax(-1)==sets[0,0].argmax(-1)).all((0,1)).sum()),
        median_min_top_share=float(backbone.amax(1).median()),median_abs_link_shift=float(variability[offdiag(32)].median()),largest_repeated_share_change=float(delta[idx,cueidx,tgt])))
