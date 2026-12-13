"""Offline figure renderer. All inferential numbers are read from released tables."""
import csv
import gzip
import json
import math
import os
from pathlib import Path
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import FancyArrowPatch
from .io import ROOT,read_rows,write_rows,atomic_json

BLUE="#176b86"; ORANGE="#c56c33"; DARK="#23323c"; LIGHT="#c7d6dc"; PURPLE="#6e598c"
FIG=ROOT/"figures"


def filtered(rows,**where):
    return [r for r in rows if all(str(r[k])==str(v) for k,v in where.items())]


def gzrows(path):
    with gzip.open(path,"rt",newline="") as f:return list(csv.DictReader(f))


def save(fig,name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/name,metadata={"Creator":"Persona Associations","CreationDate":None,"ModDate":None},bbox_inches="tight",pad_inches=.09)
    plt.close(fig)


def label(ax,text):
    ax.set_title(text,loc="left",weight="bold",fontsize=9,pad=8,color=DARK)


def setup():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,
        "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#a3b4ba","axes.labelcolor":DARK,"text.color":DARK,
        "xtick.color":DARK,"ytick.color":DARK,"pdf.fonttype":42,"axes.titlecolor":DARK,"legend.frameon":False,"lines.linewidth":1.4})


def examples(out):
    material=read_rows(out/"anchor_examples.csv")
    lock=json.loads((out/"protocol.json").read_text())
    ret=read_rows(out/"retention.csv")
    for eid in lock["figure_order"]:
        chosen=filtered(ret,stage="evaluate",model="7B",pair=eid,anchor=0,arm="ordinary",reason="matched")
        if chosen:return eid,filtered(material,pair=eid)
    return None,[]


def matched(out):
    eid,rows=examples(out)
    if not rows:return
    p=filtered(read_rows(out/"anchor_steps.csv"),pair=eid)
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.65),gridspec_kw={"width_ratios":[1.15,1]},layout="constrained")
    ax=axs[0];ax.set_axis_off()
    label(ax,"Two histories, one answer")
    for y,h,c in ((.87,"A1",BLUE),(.64,"B1",ORANGE)):
        r=next(i for i in rows if i["history"]==h)
        ax.text(.01,y,r["topic"].capitalize(),transform=ax.transAxes,size=9,color=c,weight="bold")
        ax.text(.01,y-.095,"First detail: "+r["first_detail"],transform=ax.transAxes,size=8)
    ax.text(.01,.38,"\n".join(textwrap.wrap(rows[0]["question"],48)),transform=ax.transAxes,size=8)
    ax.text(.01,.10,"Exact generated answer   “"+rows[0]["text"]+"”",transform=ax.transAxes,weight="bold",size=10)
    ax=axs[1];label(ax,"Uncertainty at each answer step")
    for k,(c,mark) in enumerate(((BLUE,"o"),(ORANGE,"s"))):
        name=("A1","B1")[k];rs=filtered(p,history=name);x=np.arange(len(rs))
        ax.plot(x+(k-.5)*.045,[max(1e-12,1-float(r["p"])) for r in rs],color=c,marker=mark,label=name)
    ax.set_yscale("log");ax.set_ylabel("Probability on other tokens");ax.set_xticks(x,["Answer" if j==0 else "Turn end" if j==len(x)-1 else f"Token {j+1}" for j in x]);ax.grid(axis="y",alpha=.18);ax.legend(ncol=2)
    all_rows=filtered(read_rows(out/"retention.csv"),stage="evaluate",arm="ordinary",model="7B")
    counts={}
    for row in all_rows:counts.setdefault(row["pair"],[]).append(row["reason"]=="matched")
    number=sum(row["reason"]=="matched" for row in all_rows)
    complete=sum(len(values)==2 and all(values) for values in counts.values())
    fig.suptitle(f"{len(all_rows)} attempted anchor blocks  ·  {number} exact matches  ·  {complete} complete topic pairs",fontsize=9,ha="left",x=.01)
    save(fig,"01_matched_answers.pdf")


def theory(out):
    t=json.loads((out/"theory_checks.json").read_text());fig,axs=plt.subplots(2,2,figsize=(7.15,4.2),layout="constrained")
    mats=[np.array(t[k]) for k in ("adjusted_additive","adjusted_edge")];v=np.max(np.abs(mats[1]))
    for ax,m,title in zip(axs[0],mats,("A   Generic word boost","B   One altered association")):
        im=ax.imshow(m,cmap="RdBu_r",vmin=-v,vmax=v,aspect="auto");ax.set_xticks([]);ax.set_yticks([]);label(ax,title)
    fig.colorbar(im,ax=axs[0].tolist(),shrink=.72,label="Change in adjusted log probability")
    ax=axs[1,0];label(ax,"C   Moving a concept cloud")
    for key,c,mark in (("cloud",BLUE,"o"),("translated",ORANGE,"+"),("deformed",PURPLE,"x")):
        x=np.array(t[key]);ax.scatter(*x.T,color=c,marker=mark,s=20,label=key.capitalize())
    ax.set_aspect("equal",adjustable="datalim");ax.set_xticks([]);ax.set_yticks([]);ax.legend(fontsize=7)
    ax=axs[1,1];label(ax,"D   Identical averages")
    for tr in t["jump"]:ax.step(range(len(tr)),tr,where="post",color=LIGHT,alpha=.8,linewidth=.8)
    ax.plot(t["smooth"],color=BLUE,marker="o",ms=3,label="Mean and gradual path")
    ax.set_xlabel("Exchange");ax.set_ylabel("Constructed response");ax.legend(fontsize=7)
    fig.suptitle("Constructed illustration",fontsize=10,weight="bold",x=.01,ha="left")
    save(fig,"02_theory_checks.pdf")


def network(out):
    eid,histories=examples(out)
    if not eid:return
    rows=filtered(gzrows(out/"network_edges.csv.gz"),pair=eid)
    nodes=read_rows(out/"nodes.csv");n=len(nodes)
    mats={k:np.zeros((n,n)) for k in ("P_A1","P_B1","R_A1","R_B1")}
    for r in rows:
        for k in mats:mats[k][int(r["i"]),int(r["j"])]=float(r[k])
    xy={int(r["i"]):(float(r["display_x"]),float(r["display_y"])) for r in nodes if r["display_x"]}
    ids=list(sorted(xy));a,b=[mats[k] for k in ("P_A1","P_B1")];diff=mats["R_A1"]-mats["R_B1"]
    for density,name in ((2,"03_association_networks.pdf"),(1,"03b_network_density.pdf")):
        fig=plt.figure(figsize=(7.15,5.4),layout="constrained");gs=fig.add_gridspec(2,3,height_ratios=[1,1.55])
        topics={r["history"]:r["topic"] for r in histories}
        fig.suptitle(f"{eid}  ·  {topics['A1'].capitalize()} (A) and {topics['B1']} (B)",
                     fontsize=10,weight="bold",x=.015,ha="left")
        edges=set()
        for i in ids:
            for p in (a,b):edges.update((i,int(j)) for j in sorted((j for j in ids if i!=j),key=lambda j:-p[i,j])[:density])
        scale=max(a[i,j] for i,j in edges);scale=max(scale,max(b[i,j] for i,j in edges),1e-12)
        delta=max((abs(diff[i,j]) for i,j in edges),default=1)
        for col,(title,mat) in enumerate((("A   History A",a),("B   History B",b),("C   Adjusted A − B",diff))):
            ax=fig.add_subplot(gs[0,col]);label(ax,title);ax.set_xlim(-.34,1.34);ax.set_ylim(-.25,1.25);ax.set_axis_off()
            for i,j in sorted(edges):
                v=mat[i,j];c=BLUE if col<2 or v>=0 else ORANGE
                width=.35+2.65*(math.sqrt(v/scale) if col<2 else abs(v)/max(delta,1e-12))
                arrow=FancyArrowPatch(xy[i],xy[j],arrowstyle="-|>",mutation_scale=7,connectionstyle="arc3,rad=.14",shrinkA=15,shrinkB=16,linewidth=width,color=c,linestyle="--" if col==2 and v<0 else "-",alpha=.82)
                ax.add_patch(arrow)
            for i,(x,y) in xy.items():ax.text(x,y,nodes[i]["node"],ha="center",va="center",size=8,bbox=dict(facecolor="white",edgecolor=LIGHT,boxstyle="round,pad=.21"))
        ax=fig.add_subplot(gs[1,:2]);d=np.ma.masked_array(diff,mask=np.eye(n,dtype=bool));mx=max(float(np.abs(d).max()),1e-12)
        cmap=colors.LinearSegmentedColormap.from_list("association change",[ORANGE,"#f7f8f7",BLUE]);cmap.set_bad("#b9b9b9")
        im=ax.imshow(d,cmap=cmap,vmin=-mx,vmax=mx,interpolation="nearest");label(ax,"D   All 992 directed associations")
        ax.set_xlabel("Response index");ax.set_ylabel("Cue index");ax.set_xticks([0,7,15,23,31],[1,8,16,24,32]);ax.set_yticks([0,7,15,23,31],[1,8,16,24,32])
        fig.colorbar(im,ax=ax,fraction=.055,pad=.06,label="Adjusted log-probability change")
        ax=fig.add_subplot(gs[1,2]);label(ax,"E   Across topic pairs")
        r=filtered(read_rows(out/"pair_effects.csv"),stage="evaluate",arm="ordinary",population="natural")
        groups={}
        for row in r:groups.setdefault(row["pair"],[]).append(float(row["T"]))
        values=sorted(np.mean(v) for v in groups.values() if len(v)==2)
        ax.axvline(0,color=DARK,lw=.7);ax.axvline(.0025,color=ORANGE,lw=1,ls="--")
        ax.scatter(values,np.arange(len(values))+1,s=9,color=BLUE);ax.set_xlabel("Cross-pass T (log²)");ax.set_ylabel("Ordered pairs");ax.grid(axis="x",alpha=.15)
        save(fig,name)


def geometry(out):
    rows=filtered(read_rows(out/"layer_bands.csv"),stage="evaluate",model="7B",panel="primary",population="natural",stratum="all")
    fig,axs=plt.subplots(1,3,figsize=(7.2,2.45),layout="constrained")
    for ax,metrics,title,yl in zip(axs,[["centroid_rms"],["within","across"],["rho"]],["A   Centroid shift","B   Relative geometry","C   Output correspondence"],["RMS per coordinate","Mean squared distance","Cross-pass Spearman ρ"]):
        label(ax,title)
        for m,c in zip(metrics,[BLUE,ORANGE]):
            rr=sorted(filtered(rows,metric=m),key=lambda v:int(v["layer"]));x=[int(v["layer"]) for v in rr]
            if not x:continue
            ax.plot(x,[float(v["estimate"]) for v in rr],color=c,marker="o",ms=3,label=m.capitalize())
            ax.fill_between(x,[float(v["low"]) for v in rr],[float(v["high"]) for v in rr],color=c,alpha=.16)
        ax.axvline(21,ls=":",color=PURPLE,lw=.9);ax.set_xticks([0,7,14,21,28]);ax.set_xlabel("Transformer block");ax.set_ylabel(yl);ax.grid(axis="y",alpha=.15)
        if len(metrics)>1:ax.legend(fontsize=7)
    save(fig,"04_geometry_by_layer.pdf")


def behavior(out):
    rows=filtered(read_rows(out/"forecasts.csv"),stage="evaluate",model="7B",panel="primary",population="natural")
    eligible=filtered(read_rows(out/"retention.csv"),stage="evaluate",arm="ordinary",model="7B",screen=True,reason="matched")
    anchors={}
    for row in eligible:anchors.setdefault(row["pair"],set()).add(row["anchor"])
    matched={k for k,v in anchors.items() if len(v)==2}
    rows=[r for r in rows if r["pair"] in matched]
    if not rows:return
    fig,axs=plt.subplots(1,3,figsize=(7.25,2.55),layout="constrained",gridspec_kw={"width_ratios":[1,1.15,.8]})
    ax=axs[0];label(ax,"A   Unseen decisions")
    rr=filtered(rows,predictor="graph");x=np.array([float(r["prediction"]) for r in rr]);y=np.array([float(r["observed"]) for r in rr])
    lim=max(max(abs(x)),max(abs(y)),.1)*1.08;ax.plot([-lim,lim],[-lim,lim],color=LIGHT);ax.axvline(0,color=LIGHT,ls=":");ax.axhline(0,color=LIGHT,ls=":")
    ax.scatter(x,y,s=12,alpha=.55,color=BLUE);ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.set_xlabel("Predicted change in choice score");ax.set_ylabel("Observed change on other pass")
    ax=axs[1];label(ax,"B   Forecast error by model")
    scores=filtered(read_rows(out/"estimates.csv"),stage="evaluate",model="7B",population="natural",stratum="all")
    for i,(k,l) in enumerate([("zero","Zero"),("answer","Answer axis"),("simple","Simple"),("graph","Simple + Q"),("extended","Extended")]):
        row=next((r for r in scores if r["metric"]=="mse_"+k),None)
        if row:
            val=float(row["estimate"]);lo=float(row["low"] or val);hi=float(row["high"] or val)
            ax.errorbar(val,i,xerr=[[max(0,val-lo)],[max(0,hi-val)]],color=ORANGE if k=="graph" else BLUE,marker="o",capsize=2)
    simple=next((float(r["estimate"]) for r in scores if r["metric"]=="mse_simple"),None)
    if simple:ax.axvline(.95*simple,color=ORANGE,ls=":",lw=1,label="5% below simple");ax.legend(fontsize=7)
    ax.set_yticks(range(5),["Zero","Answer axis","Simple","Simple + Q","Extended"]);ax.invert_yaxis();ax.set_xlabel("Mean squared forecast error")
    ax=axs[2];label(ax,"C   Paired gain")
    pair_rows=filtered(read_rows(out/"pair_effects.csv"),stage="evaluate",arm="ordinary",population="natural")
    by={}
    for r in pair_rows:
        if r["pair"] in matched and r["B"]:by.setdefault(r["pair"],[]).append(float(r["B"]))
    gains=sorted(np.mean(v) for v in by.values())
    ax.axvline(0,color=DARK,lw=.8);ax.scatter(np.asarray(gains)*1000,range(1,len(gains)+1),s=8,color=BLUE)
    if simple:ax.axvline(1000*.05*simple,ls=":",color=ORANGE,lw=1)
    ax.set_xlabel("MSE reduction (× 10⁻³)");ax.set_ylabel("Ordered topic pairs")
    save(fig,"05_behavioral_transfer.pdf")


def dynamics(out):
    if not (out/"trajectories.csv").exists():return
    rows=filtered(read_rows(out/"trajectories.csv"),split="evaluate");er=filtered(read_rows(out/"dynamics_errors.csv"),population="supplied",outcome="Q",horizon="whole")
    fig,axs=plt.subplots(1,3,figsize=(7.3,2.8),layout="constrained",gridspec_kw={"width_ratios":[1,1,1.2]})
    for ax,seq,c,title in zip(axs[:2],("KKKKEEEE","EEEEKKKK"),(BLUE,ORANGE),("A   Kind → event","B   Event → kind")):
        label(ax,title);group=filtered(rows,schedule=seq);curves=[]
        for fam in sorted({r["scenario"] for r in group}):
            s=sorted(filtered(group,scenario=fam),key=lambda r:int(r["turn"]));curves.append([float(r["Q"]) for r in s])
        for curve in curves:ax.plot(curve,color=c,alpha=.18,lw=.75)
        ax.plot(np.mean(curves,0),color=c,lw=2);ax.axvline(4.5,color=DARK,ls=":",lw=.8);ax.set_xticks([0,2,4,6,8]);ax.set_xlabel("Exchange");ax.set_ylabel("Complete-word Q")
    yl=(min(ax.get_ylim()[0] for ax in axs[:2]),max(ax.get_ylim()[1] for ax in axs[:2]));[ax.set_ylim(*yl) for ax in axs[:2]]
    ax=axs[2];label(ax,"C   Held-out forecasts")
    er=sorted(er,key=lambda r:float(r["mse"]));labels={"last_nonneutral":"Last nonneutral","change_point":"One switch","token_decay":"Token decay","two_state":"Two-state","switch_hmm":"Switching","last_two":"Last two"}
    ax.barh(range(len(er)),[float(r["mse"]) for r in er],color=[ORANGE if r["model"]=="gradual" else BLUE for r in er],height=.55)
    ax.set_yticks(range(len(er)),[labels.get(r["model"],r["model"].capitalize()) for r in er],fontsize=6.5);ax.invert_yaxis();ax.set_xlabel("Whole-schedule MSE")
    save(fig,"06_history_dynamics.pdf")
    ordinary=read_rows(out/"ordinary_trajectories.csv")
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.55),layout="constrained")
    for ax,seq,title in zip(axs,("KKKEEE","EEEKKK"),("A   A then B","B   B then A")):
        label(ax,title)
        for fam in sorted({r["pair"] for r in ordinary}):
            rs=sorted(filtered(ordinary,pair=fam,schedule=seq),key=lambda r:int(r["turn"]))
            if rs and rs[0]["projection"]:ax.plot([int(r["turn"]) for r in rs],[float(r["projection"]) for r in rs],alpha=.65,color=BLUE,lw=1)
        ax.axhline(0,color=DARK,lw=.65,ls=":");ax.axhline(1,color=DARK,lw=.65,ls=":");ax.axvline(3.5,color=ORANGE,ls="--",lw=.8)
        ax.set_xlabel("Exchange");ax.set_ylabel("Position on B-to-A reference line")
    save(fig,"06b_ordinary_dynamics.pdf")


def concept_space(out):
    eid,_=examples(out)
    if not eid:return
    raw=filtered(read_rows(out/"geometry_coordinates.csv"),pair=eid)
    distances=filtered(gzrows(out/"geometry_examples.csv.gz"),pair=eid)
    first,second=[sorted(filtered(raw,history=k),key=lambda r:int(r["i"])) for k in ("A1","B1")]
    positions=[np.array([[float(p["x"]),float(p["y"])] for p in group]) for group in (first,second)]
    fig,(ax,heat)=plt.subplots(1,2,figsize=(7.1,3.2),layout="constrained")
    label(ax,"A   Aligned concept positions")
    a,b=positions
    for row,pa,pb in zip(first,a,b):
        ax.plot([pa[0],pb[0]],[pa[1],pb[1]],color=LIGHT,lw=.8,zorder=1)
        if int(row["i"])<4:ax.annotate(row["node"],pa,xytext=(3,4),textcoords="offset points",size=7)
    ax.scatter(*a.T,c=BLUE,s=12,label="A1",zorder=2);ax.scatter(*b.T,s=14,facecolors="none",edgecolors=ORANGE,label="B1",zorder=2)
    ax.set_aspect("equal",adjustable="datalim");ax.set_xlabel("First aligned coordinate");ax.set_ylabel("Second aligned coordinate");ax.legend(ncol=2)
    n=len(a);mats={k:np.zeros((n,n)) for k in ("A1","B1")}
    for r in distances:
        if r["history"] not in mats:continue
        i,j=int(r["i"]),int(r["j"]);mats[r["history"]][i,j]=mats[r["history"]][j,i]=float(r["normalized_squared_distance"])
    change=mats["A1"]-mats["B1"];limit=max(1e-12,np.abs(change).max())
    m=heat.imshow(change,cmap="RdBu_r",vmin=-limit,vmax=limit,interpolation="nearest")
    label(heat,"B   Change in every pairwise distance");heat.set_xlabel("Concept index");heat.set_ylabel("Concept index")
    for f in (heat.set_xticks,heat.set_yticks):f([0,7,15,23,31],[1,8,16,24,32])
    fig.colorbar(m,ax=heat,shrink=.82,label="Normalized distance change, A1 − B1")
    save(fig,"04b_concept_geometry.pdf")


def audit_plot(out):
    audit=filtered(read_rows(out/'word_audit.csv'),model='7B');pairs=filtered(read_rows(out/'pair_effects.csv'),model='7B',stage='evaluate',arm='ordinary',population='natural',panel='primary')
    fig,axs=plt.subplots(1,2,figsize=(7,2.55),layout='constrained')
    ax=axs[0];label(ax,'A   Development word audit');ax.hist([float(r['rank']) for r in audit],bins=np.linspace(-1,1,18),color=BLUE);ax.set_xlabel('Start vs complete-word rank correlation');ax.set_ylabel('Audited cue–history cells')
    ax=axs[1];label(ax,'B   Held-out network estimates');pts={}
    for r in pairs:pts.setdefault(r['pair'],[]).append((float(r['token_T']),float(r['T'])))
    points=np.array([np.mean(v,0) for v in pts.values() if len(v)==2])
    if not len(points):
        ax.text(.5,.5,"No pair matched both anchors",ha="center",transform=ax.transAxes);ax.set_axis_off()
        save(fig,'08_word_scoring.pdf');return
    x,y=points.T
    lim=[min(x.min(),y.min(),0),max(x.max(),y.max(),.0025)];ax.plot(lim,lim,color=LIGHT);ax.scatter(x,y,color=BLUE,s=13,alpha=.75);ax.set_xlabel('Token-start T (log²)');ax.set_ylabel('Complete-word T (log²)')
    save(fig,'08_word_scoring.pdf')


def plot(out):
    setup();matched(out);theory(out);network(out);geometry(out);concept_space(out);behavior(out);dynamics(out);audit_plot(out)
    from .supplement import schedule_figures,robustness_figure,causal_figure,trajectory_detail_figures
    schedule_figures(out);robustness_figure(out);causal_figure(out);trajectory_detail_figures(out)
    maps={'01_matched_answers':'anchor_examples.csv, anchor_steps.csv, retention.csv','02_theory_checks':'theory_checks.json','03_association_networks':'nodes.csv, network_edges.csv.gz, pair_effects.csv','03b_network_density':'nodes.csv, network_edges.csv.gz, pair_effects.csv','04_geometry_by_layer':'layer_bands.csv','04b_concept_geometry':'geometry_coordinates.csv, geometry_examples.csv.gz','05_behavioral_transfer':'estimates.csv, forecasts.csv, pair_effects.csv, retention.csv','06_history_dynamics':'trajectories.csv, dynamics_errors.csv','06b_ordinary_dynamics':'ordinary_trajectories.csv','06c_forecast_traces':'trajectories.csv, dynamics_forecasts.csv.gz','06d_schedule_atlas':'trajectories.csv','06e_individual_transitions':'dynamics_resolution.csv','06f_ordinary_distances':'ordinary_trajectories.csv','07_causal_controls':'causal_contrasts.csv','08_word_scoring':'word_audit.csv, pair_effects.csv','09_robustness':'robustness_blocks.csv, estimates.csv'}
    write_rows(out/'figure_sources.csv',[dict(figure='figures/'+k+'.pdf',data=v,renderer=('src/persona_associations/supplement.py' if k in ('06c_forecast_traces','06d_schedule_atlas','06e_individual_transitions','06f_ordinary_distances','09_robustness','07_causal_controls') else 'src/persona_associations/render.py'),source_population=('constructed' if k.startswith('02') else 'See panel labels and report caption')) for k,v in maps.items() if (FIG/(k+'.pdf')).exists()])


def esc(s):
    return str(s).translate(str.maketrans({'&':r'\&','%':r'\%','_':r'\_','#':r'\#','$':r'\$','{':r'\{','}':r'\}'}))


def num(x,places=4):
    if x is None or x=='':return 'unavailable'
    a=float(x)
    if abs(a)<1e-12:return f"{0:.{places}f}"
    if abs(a)<10**(-places):return f'{a:.2g}'
    return f'{a:.{places}f}'


def report_values(out):
    est=read_rows(out/'estimates.csv');ret=read_rows(out/'retention.csv');protocol=json.loads((out/'protocol.json').read_text());cal=json.loads((out/'calibration_words.json').read_text());gate=json.loads((out/'intervention_gate.json').read_text())
    def find(metric,stage='evaluate',pop='natural',stratum='screened'):
        r=filtered(est,stage=stage,arm='ordinary',metric=metric,population=pop,stratum=stratum)
        return r[0] if r else {}
    def interval(r,p=4):
        if not r:return 'unavailable'
        return num(r['estimate'],p)+' ['+num(r['low'],p)+', '+num(r['high'],p)+']'
    def positive(r):return bool(r and r.get('low') and float(r['low'])>0)
    h1,h2,hg,base,zero=[find(k) for k in ('T','B','geometry_rho','mse_simple','B_zero')]
    perm=filtered(read_rows(out/'label_null.csv'),model='7B',stratum='screened') if (out/'label_null.csv').exists() else []
    instrument=all(protocol['primary_eligible'].values());pass1=instrument and positive(h1);pass2=pass1 and positive(h2) and positive(zero);passg=pass2 and positive(hg) and bool(perm) and float(perm[0]['permutation_p'])<.05
    retention={}
    for name,model,stage in [('main','7B','evaluate'),('small','1.5B','replicate')]:
        rr=filtered(ret,stage=stage,arm='ordinary',model=model,panel='primary');group={}
        for r in rr: group.setdefault(r['pair'],[]).append(r['reason']=='matched')
        retention[name]=dict(attempted=len(rr),matched=sum(r['reason']=='matched' for r in rr),complete=sum(len(v)==2 and all(v) for v in group.values()),pairs=len(group))
    audit=read_rows(out/'parser_audit.csv') if (out/'parser_audit.csv').exists() else []
    total=sum(int(r['occurrences']) for r in audit);agree=sum(int(r['occurrences']) for r in audit if r['agreement']=='True')
    reg=json.loads((out/'selection.json').read_text());arows=filtered(read_rows(out/'controlled_contrasts.csv'),population='natural')
    comparisons=read_rows(out/'dynamics_comparisons.csv') if (out/'dynamics_comparisons.csv').exists() else []
    d=next((r for r in comparisons if r['outcome']=='Q' and r['horizon']=='whole' and r['population']=='supplied' and r['competitor']!='two_state'),{})
    trajectory_status="Awaiting held-out forecasts"
    if d:
        if float(d["high"])<0:
            trajectory_status="Selected rival forecast better"
        elif float(d["low"])>0:
            trajectory_status="Gradual forecast improved on selected rival"
        else:
            trajectory_status="No resolved gradual forecast gain"
    sizes=[]
    patterns=['session_*.json','review_receipt_*.json','review_verbal_receipt.json','material_*.json','alternates_*.json','word_receipt_*.json','dynamics_receipt.json','trajectory_diagnostics_receipt.json','analysis_receipt.json','robustness_receipt.json','source_sensitivity_receipt.json','domain_receipt.json','parser_audit_receipt.json','intervention_receipt.json']
    for pat in patterns:
        for f in sorted(out.glob(pat)):
            ob=json.loads(f.read_text());secs=sum(v['seconds'] for v in ob['sessions']) if 'sessions' in ob else ob.get('total_seconds',ob.get('seconds',0))
            sizes.append(dict(stage=f.stem,seconds=secs,peak_mib=ob.get('peak_mib','')))
    measured=read_rows(out/'resources.csv');mib=max([float(r['allocated_mib']) for r in measured]+[float(r['peak_mib']) for r in sizes if r['peak_mib']]);hours=sum(v['seconds'] for v in sizes)/3600
    write_rows(out/'resource_totals.csv',sizes)
    base_tokens=sum(int(r["forward_tokens"]) for r in measured if not r["stage"].startswith("word_"))
    word_sessions=[session for path in out.glob("word_receipt_*.json")
                   for session in json.loads(path.read_text())["sessions"]]
    word_tokens=sum(session["forward_tokens"] for session in word_sessions)
    extra_tokens=sum(json.loads(path.read_text()).get("forward_tokens",0)
                     for path in (out/"robustness_receipt.json",out/"dynamics_receipt.json") if path.is_file())

    exid,erows=examples(out);qrows=filtered(gzrows(out/'quartet_scores.csv.gz'),stage='evaluate',population='natural',pair=exid,anchor=0,quartet=0)
    qs={r['history']:float(r['q']) for r in qrows};einfo={}
    if erows:
        ch=filtered(gzrows(out/'choice_scores.csv.gz'),stage='evaluate',population='natural',pair=exid,anchor=0)
        cue=ch[0]['cue'];one=filtered(ch,cue=cue)
        einfo=dict(pair=exid,topic_a=erows[0]['topic'],topic_b=next(r for r in erows if r['history']=='B1')['topic'],answer=erows[0]['text'],dq=qs['A1']-qs['B1'],ratio=math.exp(qs['A1']-qs['B1']),cue=cue,
             choice_a=[r['score'] for r in one if r['history']=='A1'],choice_b=[r['score'] for r in one if r['history']=='B1'])
    values=dict(hypotheses={'H1':'supported' if pass1 else 'unsupported by the primary test','H2':'supported' if pass2 else ('no demonstrated forecast gain' if pass1 else 'descriptive after H1'), 'H1g':'supported' if passg else ('descriptive after H2' if not pass2 else 'unsupported by the geometry test'), 'H3':trajectory_status, 'H4':gate['stage']},
        primary={k:find(k) for k in ('T','token_T','weighted_T','rank_T','dispersion_T','retrieval','geometry_rho','B','B_zero','mse_simple','mse_graph','mse_zero','mse_answer','mse_extended','mse_answer_components','choice_valid','reversal','factual','mass','between_JS','within_JS','within','across')},
        supplied={k:find(k,pop='supplied') for k in ('T','B','geometry_rho')},small={k:find(k,stage='replicate') for k in ('T','B','geometry_rho')},second={k:find(k,stage='second',stratum='all') for k in ('T','B','geometry_rho')},
        counted_forward_tokens=base_tokens+word_tokens+extra_tokens,natural=retention,example=einfo,geometry_null=perm[0] if perm else {},dynamics=d,gate=gate,resources_hours=hours,peak_mib=mib,selection=reg,
        relative_gain=(float(h2['estimate'])/float(base['estimate']) if h2 and base and float(base['estimate'])>1e-10 else None),
        parsed_agreement=(agree/total if total else None),parser_occurrences=total)
    atomic_json(out/'claims.json',values)
    return values,interval


def tex_tables(out):
    s,iv=report_values(out);p=s['primary'];e=s['example'];ret=s['natural'];reg=s['selection'];hyp=s['hypotheses'];cal=json.loads((out/'calibration_words.json').read_text());g=s['gate'];des=s['dynamics'];source=ROOT/'report/generated';source.mkdir(parents=True,exist_ok=True)
    small=lambda k:iv(s['small'].get(k,{}));sec=lambda k:iv(s['second'].get(k,{}));norm=lambda k:iv(p.get(k,{}));sup=lambda k:iv(s['supplied'].get(k,{}))
    macro={'AttemptPairs':ret['main']['pairs'],'AttemptBlocks':ret['main']['attempted'],'MatchedBlocks':ret['main']['matched'],'CompletePairs':ret['main']['complete'],
        'SmallPairs':ret['small']['complete'],'SmallBlocks':ret['small']['matched'],'Tmain':norm('T'),'Bmain':norm('B'),'Rmain':norm('geometry_rho'),'Hone':hyp['H1'],'Htwo':hyp['H2'],'Hgeom':hyp['H1g'],
        'Tsup':sup('T'),'Bsup':sup('B'),'Rsup':sup('geometry_rho'),'Tsmall':small('T'),'Tsecond':sec('T'),'Mass':num(float(p['mass']['estimate'])*100,2),'Retrieve':num(float(p['retrieval']['estimate'])*100,1),
        'NearJS':norm('between_JS'),'WithinJS':norm('within_JS'),'MeanLoss':num(p['mse_simple']['estimate']),'GraphLoss':num(p['mse_graph']['estimate']),'ZeroLoss':num(p['mse_zero']['estimate']),
        'RelGain':num(100*s['relative_gain'],2) if s['relative_gain'] is not None else 'unavailable','ChoiceRate':num(100*float(p['choice_valid']['estimate']),1),'Reversal':num(100*float(p['reversal']['estimate']),1),
        'AgentAgreement':num(100*s['parsed_agreement'],2) if s['parsed_agreement'] is not None else 'unavailable','AuditCount':s['parser_occurrences'],'Mib':num(s['peak_mib']/1024,2),'WorkerHours':num(s['resources_hours'],2),
        'NewTopics':reg['eligible_new'],'ValidWriters':reg['valid_writers'],'ScreenItems':len(reg['eligible_items']),'Offered':reg['offered_new'],'PowerPairs':cal['development']['required_T'],
        'PowerDetect':num(2.8*cal['development']['sd_T']/math.sqrt(max(1,ret['main']['complete'])),4),'RetrievalGap':norm('retrieval'),'TokenT':norm('token_T'),'WeightedT':norm('weighted_T'),'RankT':norm('rank_T'),
        'DispT':norm('dispersion_T'),'GnullP':num(s['geometry_null'].get('permutation_p'),4),'ExamplePair':e.get('pair','unavailable'),'ExampleAnswer':e.get('answer','unavailable'),
        'TopicA':e.get('topic_a','unavailable'),'TopicB':e.get('topic_b','unavailable'),'ExampleDQ':num(e.get('dq')),'ExampleRatio':num(e.get('ratio'),3),'SampleCue':e.get('cue','unavailable'),
        'ScoreA':', '.join(e.get('choice_a',[])),'ScoreB':', '.join(e.get('choice_b',[])),'CompName':des.get('competitor','unavailable').replace('_',' '),'CompAdv':num(des.get('advantage')),
        'CompLo':num(des.get('low')),'CompHi':num(des.get('high')),'Hthree':hyp['H3'],'Hfour':g['stage']}
    from .reporting import diagnostics,example_table,temporal_table,resource_table
    macro.update(diagnostics(out,s,iv))
    macro['CountedTokens']=num(s['counted_forward_tokens']/1e6,1)
    example_table(out,source)
    temporal_table(out,source)
    resource_table(out,source)
    (source/'values.tex').write_text(''.join('\\newcommand{\\'+k+'}{'+esc(v).replace(' [',r'\,[')+'}\n' for k,v in macro.items()))
    contrasts=read_rows(out/'controlled_contrasts.csv');rr=[]
    for pop in ('natural','supplied'):
        for c,label0 in [('controlled','Kind versus event'),('controlled_minus_order','Above order control')]:
            a=next(x for x in contrasts if x['population']==pop and x['contrast']==c and x['metric']=='Q_AminusB');b=next(x for x in contrasts if x['population']==pop and x['contrast']==c and x['metric']=='Y_AminusB')
            rr.append(' & '.join([pop.capitalize(),label0,a['n'],iv(a,3),iv(b,3)])+r' \\')
    (source/'controlled.tex').write_text('\n'.join(rr)+'\n')
    return s
