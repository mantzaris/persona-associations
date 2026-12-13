"""Host-only vector rendering and ForceAtlas2 layout."""
from pathlib import Path
import math
import networkx as nx
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch
plt.rcParams.update({"font.family":"DejaVu Sans","svg.fonttype":"none","pdf.fonttype":42,"svg.hashsalt":"persona-713209"})
COLORS=["#336899","#aa5647","#3d806b","#9c7626","#8566a8","#438a9c","#a75478","#6d8050","#8e6959","#686b9a","#477f7b","#a96841"]
INK="#183043"
PLUS="#087f83"
MINUS="#bd5943"
def coordinates(names,p,groups):
    graph=nx.Graph()
    graph.add_nodes_from(range(len(names)))
    for i in range(len(names)):
        for j in range(i):
            graph.add_edge(i,j,weight=(p[i][j]+p[j][i])**.55+.0001)
    pos=nx.forceatlas2_layout(graph,max_iter=180,weight="weight",gravity=.9,scaling_ratio=3,seed=713209)
    x=np.array([pos[i] for i in range(len(names))],dtype=float)
    x-=x.mean(0)
    x/=max(np.ptp(x,axis=0))/2
    for _ in range(150):
        delta=x[:,None]-x[None,:]
        dist=np.sqrt((delta**2).sum(-1)).clip(1.e-8)
        radius=.25 if len(names)<=32 else .145 if len(names)<=64 else .102
        x+=.18*(delta/dist[:,:,None]*np.maximum(0,radius-dist)[:,:,None]).sum(1)
    x-=.5*(x.max(0)+x.min(0))
    x/=max(np.abs(x).max(),1.e-10)
    return x.tolist()
def spaced_labels(ax, names, xy, fontsize):
    """Place text around the measured positions in display space."""
    from matplotlib.transforms import Bbox
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    extent = ax.get_window_extent(renderer)
    points = ax.transData.transform(xy)
    occupied = [Bbox.from_bounds(x-2.5,y-2.5,5,5) for x,y in points]
    candidates = [(0,5,"center","bottom"),(4,1,"left","bottom"),(-4,1,"right","bottom"),
                  (0,-4,"center","top"),(5,-2,"left","top"),(-5,-2,"right","top"),
                  (0,10,"center","bottom"),(0,-10,"center","top")]
    for name, pos in zip(names, xy):
        label = ax.annotate(name,pos,textcoords="offset points",xytext=(0,5),
                            fontsize=fontsize,color=INK,zorder=5,
                            path_effects=[pe.withStroke(linewidth=1.7,foreground="white",alpha=.95)])
        best = None
        for rank,(dx,dy,ha,va) in enumerate(candidates):
            label.set(position=(dx,dy),ha=ha,va=va)
            box = label.get_window_extent(renderer).expanded(1.05,1.08)
            overlaps = sum(box.overlaps(other) for other in occupied)
            fits = extent.contains(*box.min) and extent.contains(*box.max)
            score = (not fits, overlaps, rank)
            if best is None or score < best[0]:
                best = (score,dx,dy,ha,va,box)
            if fits and overlaps == 0:
                break
        _,dx,dy,ha,va,box = best
        label.set(position=(dx,dy),ha=ha,va=va)
        occupied.append(box)
        if abs(dy) >= 10:
            ax.annotate("",pos,xytext=(dx,dy),textcoords="offset points",zorder=4,
                        arrowprops=dict(arrowstyle="-",lw=.4,color="#6e8290",shrinkA=0,shrinkB=2))

def graph(ax,names,xy,groups,sizes,weights,keep,difference=False,focus=None,labels=None,spaced_size=None):
    ax.set_aspect("equal")
    ax.set_xlim(-1.23,1.23);ax.set_ylim(-1.17,1.17);ax.axis("off")
    pos=np.asarray(xy);n=len(names)
    fs=8 if n<=32 else 6.3 if n<=64 else 4.8
    area=[(14 if n>64 else 26)+16*min(3,math.sqrt(max(0,s))) for s in sizes]
    edges=sorted((abs(weights[i][j]),i,j) for i in range(n) for j in range(n) if keep[i][j] and i!=j)
    for mag,i,j in edges:
        v=weights[i][j];intensity=min(1,math.sqrt(mag))
        color=(PLUS if v>=0 else MINUS) if difference else "#365875"
        ax.add_patch(FancyArrowPatch(pos[i],pos[j],arrowstyle="-|>",connectionstyle="arc3,rad=.13",
            linewidth=.16+1.6*intensity,mutation_scale=3+5.2*intensity,color=color,
            alpha=.055+.83*intensity,shrinkA=2.8,shrinkB=3,zorder=1))
    ax.scatter(pos[:,0],pos[:,1],s=area,c=[COLORS[g%len(COLORS)] for g in groups],edgecolors="white",linewidths=.8,zorder=2)
    if spaced_size is not None:
        ax.set_xlim(-1.12,1.12)
        ax.set_ylim(-1.10,1.10)
        spaced_labels(ax,names,pos,spaced_size)
        return
    for i,name in enumerate(names):
        if labels is not None and name not in labels:continue
        ax.annotate(name,pos[i],xytext=(0,4),textcoords="offset points",ha="center",va="bottom",
            color=INK,fontsize=fs,fontweight="bold" if name==focus else "normal",zorder=3,
            path_effects=[pe.withStroke(linewidth=2.5,foreground="white",alpha=.92)])
def save(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"),bbox_inches="tight",pad_inches=.10,metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(path.with_suffix(".svg"),bbox_inches="tight",pad_inches=.10,metadata={"Date":None})
    plt.close(fig)
def triptych(path,names,layout,groups,centrality,a,b,delta,keep,topics,focus=None):
    fig,axes=plt.subplots(1,3,figsize=(17.5,6))
    fig.subplots_adjust(left=.005,right=.995,top=.91,bottom=.11,wspace=.055)
    for ax,title,weights,diff in zip(axes,[*topics,"Change in candidate share"],[a,b,delta],[False,False,True]):
        graph(ax,names,layout,groups,centrality,weights,keep,diff,focus)
        ax.set_title(title[0].upper()+title[1:],fontsize=14,color=INK,loc="left",pad=3)
    count=sum(map(sum,keep))
    fig.text(.009,.028,f"Cue → response    ·    {count:,} displayed of {len(names)*(len(names)-1):,} directed links    ·    Fixed pooled coordinates and communities",fontsize=10,color=INK)
    fig.text(.66,.028,"B − A     teal gain     •     rust loss",fontsize=10,color=INK)
    save(fig,path)
