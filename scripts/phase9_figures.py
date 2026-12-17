"""Vector scientific plates from committed GPU summaries. CPU operations here concern drawing."""
import csv
import gzip
import json
import os
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,PercentFormatter
from matplotlib.patches import Arc,FancyArrowPatch

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/ada_associations_v9";FIG=ROOT/"figures/phase9"
FIG.mkdir(parents=True,exist_ok=True);os.environ.setdefault("SOURCE_DATE_EPOCH","1797379200")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":11,"axes.labelsize":9,"axes.spines.top":False,
    "axes.spines.right":False,"axes.edgecolor":"#9eafb0","axes.labelcolor":"#283d44","text.color":"#213840","xtick.color":"#4b6269",
    "ytick.color":"#4b6269","legend.frameon":False,"svg.fonttype":"none","svg.hashsalt":"phase9-v1","pdf.fonttype":42,
    "axes.prop_cycle":plt.cycler(color=["#14778a","#bf633b","#6c5ba4","#5c8161","#a6415e","#5276ab"])})
C={"qwen":"#197a8d","phi":"#ba603b"};NAME={"phi":"Phi","qwen":"Qwen"};MOD=("qwen","phi")
PAL=["#6281a5","#319497","#d18855","#888a52","#9c708c","#56896c","#9678b1","#ad9365"]
POS="#20798e";NEG="#ba593c";GRAY="#677c80"
def read(k):return json.loads((OUT/(k+".json")).read_text())
def tab(k):
    with (OUT/"tables"/(k+".csv")).open() as f:return list(csv.DictReader(f))
def gz(n):
    with gzip.open(OUT/"networks"/(n+".csv.gz"),"rt") as f:return list(csv.DictReader(f))
def save(fig,n):
    fig.savefig(FIG/(n+".pdf"),bbox_inches="tight",metadata={"Creator":"Persona Associations","CreationDate":None,"ModDate":None})
    fig.savefig(FIG/(n+".svg"),bbox_inches="tight",metadata={"Date":None,"Creator":"Persona Associations"})
    svg=FIG/(n+".svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
    plt.close(fig)
def form(n=2,height=3.1):
    fig,ax=plt.subplots(1,n,figsize=(8.4,height),layout="constrained",squeeze=False)
    for a in ax[0]:a.grid(axis="y",alpha=.15)
    return fig,ax[0]
def err(a,x,v,c,mult=1,identifier=None):
    y=v["mean"]*mult
    points,_,bars=a.errorbar(x,y,[[max(0,y-v["lo"]*mult)],[max(0,v["hi"]*mult-y)]],color=c,fmt="o",ms=5,capsize=3,zorder=3)
    if identifier:
        points.set_gid(identifier+"-point")
        bars[0].set_gid(identifier+"-interval")
def common_limits(axes,dimension):
    bounds=[getattr(axis,"get_"+dimension+"lim")() for axis in axes]
    low=min(v[0] for v in bounds)
    high=max(v[1] for v in bounds)
    for axis in axes:
        getattr(axis,"set_"+dimension+"lim")(low,high)

def group_legend():
    return [Line2D([],[],color=C[m],marker="o",label=NAME[m]) for m in MOD]

def primary():
    phases=(7,8,9);obs=[read(f"predictions_{p}") for p in phases]
    fig,ax=form()
    for m in MOD:
        for j,o in enumerate(obs):
            q=o["models"][m]["observers"]["sparse"];x=j+(-.075 if m=="qwen" else .075)
            for a,k,mult in zip(ax,("order_delta","cosine_delta"),(100,1)):err(a,x,q[k],C[m],mult,f"{m}-{phases[j]}-{k}")
    for a,title,yl in zip(ax,("Order recovery","Continuous prediction"),("Correct minus wrong (percentage points)","Correct minus wrong (cosine)")):
        a.axhline(0,color=GRAY,lw=.8);a.set_xticks(range(3),["Historical 7","Historical 8","Independent 9"]);a.set_title(title,loc="left");a.set_ylabel(yl)
    ax[0].legend(handles=group_legend(),loc="best");save(fig,"replication")
    fig,ax=form()
    for j,m in enumerate(MOD):
        for t,(k,co) in enumerate((("order_correct",POS),("order_incorrect",NEG))):
            for i,o in enumerate(obs):err(ax[j],i+(t-.5)*.12,o["models"][m]["observers"]["sparse"][k],co,100,f"{m}-{phases[i]}-{k}")
        ax[j].set(xticks=range(3),xticklabels=["Historical 7","Historical 8","Independent 9"],ylabel="Recovered order (%)");ax[j].set_title(NAME[m],loc="left");ax[j].axhline(50,color=GRAY,ls=":",lw=.8)
    ax[0].legend(handles=[Line2D([],[],color=c,marker="o",label=s) for s,c in (("Correct source",POS),("Matched wrong source",NEG))],fontsize=8)
    common_limits(ax,"y")
    save(fig,"source_pairs")
    independent=obs[-1]
    fig,ax=form(n=3,height=3.4)
    tests=(("phi",independent["models"]["phi"]["observers"]["sparse"]["order_delta"]),
           ("paired",independent["interaction"]["estimate"]))
    for i,(name,estimate) in enumerate(tests):
        err(ax[0],i,estimate,(C["phi"],"#78678c")[i],100,name)
    ax[0].set(xticks=[0,1],xticklabels=["Phi", "Phi − Qwen"],ylabel="Order advantage (points)")
    ax[0].set_title("Source substitution",loc="left")
    for i,phase in enumerate(phases):
        estimate=read(f"templates_{phase}")["models"]["phi"]["joint"]["estimate"]
        err(ax[1],i,estimate,C["phi"] if phase==9 else GRAY,identifier=f"four-word-{phase}")
    ax[1].set(xticks=[0,1,2],xticklabels=["7","8","9"],xlabel="Cohort",ylabel="Adjusted template score")
    ax[1].set_title("Four distinct words",loc="left")
    for i,key in enumerate(("global_low","ridge","rewired")):
        err(ax[2],i,independent["models"]["phi"]["residual"][key]["gain"],C["phi"],identifier="residual-"+key)
    ax[2].set(xticks=[0,1,2],xticklabels=["M5","Ridge","Rewired"],ylabel="M6 gain (signed cosine)")
    ax[2].set_title("Residual topology",loc="left")
    for axis in ax:
        axis.axhline(0,color=GRAY,lw=.8)
        axis.margins(x=.18)
    save(fig,"registered_decisions")
    ctrl=read("controls_9")["models"];fig,ax=form()
    for j,m in enumerate(MOD):
        d=ctrl[m];r=d["thresholds"];ax[j].plot([v["t"] for v in r],[100*v["delta"] for v in r],c=C[m]);ax[j].axvline(0,color=GRAY,ls=":");ax[j].axhline(0,c=GRAY,lw=.7)
        ax[j].set(xlabel="Signed cosine threshold",ylabel="Correct minus wrong (points)");ax[j].set_title(NAME[m],loc="left")
    common_limits(ax,"y")
    save(fig,"threshold_response")
    fig,ax=form()
    for j,m in enumerate(MOD):
        for lab,col in (("correct",POS),("wrong",NEG)):
            h=np.array(ctrl[m]["distributions"][lab]["histogram"],float);e=np.linspace(-1,1,len(h)+1)
            ax[j].stairs(h/h.sum()*100,e,color=col,lw=1.6,label=lab.capitalize())
        ax[j].axvline(0,color=GRAY,ls=":",lw=.8);ax[j].set(xlabel="Signed cosine",ylabel="Pairings per 0.025-wide bin (%)");ax[j].set_title(NAME[m],loc="left")
    common_limits(ax,"y")
    ax[0].legend();save(fig,"score_distribution")
    fig,ax=form(height=3.4)
    labs=["Own − common","Common − wrong","Own − wrong"]
    for j,m in enumerate(MOD):
        for t,model in enumerate(("frozen_training_mean","matched_source_mean")):
            z=ctrl[m]["source_attribution"][model]["order"]
            for i,k in enumerate(("correct_minus_common","common_minus_wrong","delta")):
                err(ax[j],i+(t-.5)*.12,z[k],(POS,NEG)[t],100)
        ax[j].axhline(0,c=GRAY,lw=.7);ax[j].set_xticks(range(3),labs,rotation=15,ha="right")
        ax[j].set_ylabel("Change in order recovery (points)");ax[j].set_title(NAME[m],loc="left")
    ax[0].legend(handles=[Line2D([],[],color=co,marker="o",ls="none",label=s) for s,co in (("Training mean",POS),("Quartet mean",NEG))],fontsize=7)
    common_limits(ax,"y")
    save(fig,"source_attribution")
    fig,ax=form(height=3.5)
    factors=("source_measurement","sparse_operator","target_measurement")
    colors=("#64809c","#94768f",POS)
    for j,phase in enumerate((7,8,9)):
        crossed=read(f"interpretation_{phase}")["checkpoint_factorial"]["attribution"]
        for axis,(metric,mult) in enumerate((("order",100),("cosine",1))):
            for i,key in enumerate(factors):err(ax[axis],i+.15*(j-1),crossed[metric]["components"][key],colors[j],mult)
    for a,unit_ in zip(ax,("Order recovery (points)","Continuous cosine")):
        a.axhline(0,c=GRAY,lw=.7);a.set_xticks(range(3),["Source laws","Sparse operator","Target laws"]);a.set_title(unit_,loc="left")
    ax[0].set_ylabel("Contribution to Phi minus Qwen")
    ax[0].legend(handles=[Line2D([],[],marker="o",ls="none",c=col,label=tag) for col,tag in zip(colors,("Phase 7","Phase 8","Phase 9"))],fontsize=7)
    save(fig,"checkpoint_factors")
    for name,gridlist in (("sensitivity",["frozen_off_diagonal","generic_source_and_target_removed","source_global_basis_removed","target_subspace_removed_8","history_and_output_covariates","direct_lexical","topic_related","other_checkpoint_operator"]),
                          ("decomposition",None)):
        fig,ax=form(height=3.7)
        if gridlist:labels=["Original","Remove generic","Remove source marginals","Remove 8 target axes","Adjust behavioral covariates","Mask direct mentions","Mask related topics","Swap checkpoint operator"]
        else:labels=["Broad directions","Predictive 1–4","Predictive 5–8","Predictive 9–16","Orthogonal remainder"]
        for j,m in enumerate(MOD):
            if gridlist:s={v["control"]:v["order"] for v in ctrl[m]["controls"]};vals=[s[a] for a in gridlist];mult=100
            else:vals=ctrl[m]["additive"];mult=1
            for k,v in enumerate(vals):ax[j].errorbar(v["mean"]*mult,k,xerr=[[(v["mean"]-v["lo"])*mult],[(v["hi"]-v["mean"])*mult]],fmt="o",c=C[m],capsize=2)
            ax[j].axvline(0,c=GRAY,lw=.8);ax[j].invert_yaxis();ax[j].set_yticks(range(len(labels)),labels if j==0 else []);ax[j].set_xlabel("Order advantage (points)" if gridlist else "Additive cosine contribution");ax[j].set_title(NAME[m],loc="left")
        common_limits(ax,"x")
        save(fig,name)

def collective():
    fit=read("mode_training")["models"];hold=read("mode_evaluation_9")["models"]
    for field,null,label,key in (("variance","cue_exchange_variance","Variance eigenvalue","variance_scree"),("cross","permuted_cross","Signed cross-wording eigenvalue","repeatability_scree")):
        fig,ax=form()
        for j,m in enumerate(MOD):
            y=fit[m]["scree"][field];l,mid,u=fit[m]["nulls"][null];x=range(1,len(y)+1)
            ax[j].fill_between(x,l,u,color="#bfc7bd",alpha=.7,label="95% randomization envelope");ax[j].plot(x,mid,c=GRAY,ls=":",label="Null median");ax[j].plot(x,y,c=C[m],marker=".",label="Observed")
            ax[j].set(xlabel="Training direction",ylabel=label);ax[j].set_title(NAME[m],loc="left");ax[j].xaxis.set_major_locator(MaxNLocator(5,integer=True))
        ax[0].legend(fontsize=7);save(fig,key)
    fig,ax=form()
    for j,m in enumerate(MOD):
        h=hold[m]["methods"]
        for method,l in (("pc","Variance"),("repro","Cross-wording"),("ratio","Generalized"),("svd","Left/right SVD")):
            r=h[method]["repeatability"];ax[j].plot(range(1,len(r)+1),r,lw=1.3,label=l)
        ax[j].axhline(0,c=GRAY,lw=.6);ax[j].set(xlabel="Training direction",ylabel="Held within-group rewrite correlation");ax[j].set_title(NAME[m],loc="left")
    ax[0].legend(fontsize=7);save(fig,"mode_generalization")
    fig,ax=form()
    for j,m in enumerate(MOD):
        for method,label in (("centered_PC","Centered PC"),("uncentered_PC","Uncentered PC"),("reproducible","Cross-wording")):
            rows=[v for v in hold[m]["ablation"] if v["method"]==method];ax[j].plot([v["removed"] for v in rows],[v["profile_correlation"] for v in rows],marker="o",ms=3,label=label)
        ax[j].axhline(0,c=GRAY,lw=.6);ax[j].set(xlabel="Training directions removed",ylabel="Held link-pattern correlation");ax[j].set_title(NAME[m],loc="left")
    common_limits(ax,"y")
    ax[0].legend(fontsize=7);save(fig,"mode_ablation")
    fig,ax=form()
    for j,m in enumerate(MOD):
        for method,key,marker in (("pc","pc","o"),("repro","repro","s"),("ratio","ratio","^")):
            rows=[v for v in fit[m]["interpretation"] if v["method"]==method];y=hold[m]["methods"][key]["repeatability"]
            ax[j].scatter([v["participating_cells"] for v in rows],y[:len(rows)],s=29,marker=marker,label=method)
        ax[j].set_xscale("log");ax[j].set(xlabel="Effective cells (reciprocal IPR)",ylabel="Held rewrite correlation");ax[j].set_title(NAME[m],loc="left");ax[j].axhline(0,c=GRAY,lw=.7)
    ax[0].legend(fontsize=7);save(fig,"localization")
    fig,ax=form()
    for j,m in enumerate(MOD):
        for phase in (7,8,9):
            w=read(f"mode_evaluation_{phase}")["models"][m]["methods"]["repro"]["angles"]
            ax[j].plot(list(w),[a["mean_squared_overlap"] for a in w.values()],marker="o",label=f"Phase {phase}")
        ax[j].set(xlabel="Leading subspace dimension",ylabel="Mean squared overlap",ylim=(0,1.03));ax[j].set_title(NAME[m],loc="left")
    ax[0].legend(fontsize=7);save(fig,"subspace_stability")

def signed_loadings():
    fit=read("mode_training")["models"]
    vocab=json.loads((ROOT/"results/ada_associations_v6/instrument.json").read_text())["cues"]
    for m in MOD:
        book=np.load(OUT/"modes"/(m+".npz"));fig,axes=form(height=4.3)
        for k,ax in enumerate(axes):
            info=next(v for v in fit[m]["interpretation"] if v["method"]=="repro" and v["mode"]==k+1)
            ids=info["negative"][:4]+info["positive"][:4][::-1];values=[book["repro"][k,i] for i in ids]
            names=[vocab[i//64]+" → "+vocab[i%64] for i in ids];positions=np.arange(len(names))
            ax.barh(positions,values,color=[POS if v>=0 else NEG for v in values]);ax.set_yticks(positions,names,fontsize=7.5)
            ax.axvline(0,c=GRAY,lw=.7);ax.set_xlabel("Signed unit-vector loading");ax.set_title("Direction "+str(k+1),loc="left")
        save(fig,"signed_loadings_"+m)

def predictors():
    results=read("predictions_9")["models"];keys=["zero","generic","global_marginal","low_rank","sparse","global_low","full_residual","ridge"]
    titles=["Zero","Generic","Global","Low-rank","Sparse","Global + low-rank","With residual graph","Full ridge"]
    fig,ax=form(height=3.4)
    for j,m in enumerate(MOD):
        arr=results[m]["observers"]
        for i,k in enumerate(keys):err(ax[j],i,arr[k]["cosine_correct"],C[m])
        ax[j].set_xticks(range(len(keys)),titles,rotation=38,ha="right",fontsize=7.5);ax[j].set_ylabel("Correct-source signed cosine");ax[j].set_title(NAME[m],loc="left")
    save(fig,"observer_hierarchy")
    fig,ax=form(height=3.4);labels=["Global + low-rank","Full ridge","Rewired residual","Equal cells","Four parameters","Equal rank","Random projection"]
    for j,m in enumerate(MOD):
        rows=results[m]["residual"]
        for k,(n,v) in enumerate(rows.items()):
            a=v["gain"];ax[j].errorbar(a["mean"],k,xerr=[[a["mean"]-a["lo"]],[a["hi"]-a["mean"]]],fmt="o",c=C[m],capsize=2)
        ax[j].axvspan(-.01,.01,color="#dce5dc",alpha=.6);ax[j].axvline(0,c=GRAY,lw=.7);ax[j].set_yticks(range(len(labels)),labels if j==0 else []);ax[j].invert_yaxis()
        ax[j].set_xlabel("Incremental signed cosine");ax[j].set_title(NAME[m],loc="left")
    common_limits(ax,"x")
    save(fig,"residual_benchmarks")
    fig,ax=form()
    for j,m in enumerate(MOD):
        d=read("identification_9")["models"][m]["tasks"]
        for n,l in (("signed_cosine","Signed"),("absolute_cosine","Hidden sign"),("learned_ridge","Ridge, hidden"),("anonymous_one_history","One history")):
            vv=[r for r in d if r["method"]==n];ax[j].plot([r["k"] for r in vv],[100*r["top1"]["mean"] for r in vv],marker="o",ms=3,label=l)
        ax[j].plot([2,4,8,16],[50,25,12.5,6.25],c="#4e5961",ls="--",label="Chance")
        ax[j].set_xscale("log",base=2);ax[j].set_xticks([2,4,8,16],[2,4,8,16]);ax[j].set(xlabel="Number of candidate families",ylabel="Top-one accuracy (%)");ax[j].set_title(NAME[m],loc="left")
    common_limits(ax,"y")
    ax[0].legend(fontsize=7);save(fig,"identification")

def maps():
    index=read("networks/index")
    for m in MOD:
        for layer in ("ordinary","perturbation","within_covariance","cross_wording","global_adjusted","collective_residual","four_words","partial","mode_1","mode_2"):
            name=m+"_"+layer;ns=gz(name+"_nodes");links=gz(name+"_edges");nodes={str(a["id"]):a for a in ns}
            X={k:np.array([float(v["x"]),float(v["y"])]) for k,v in nodes.items()}
            word=layer in ("ordinary","perturbation","mode_1","mode_2");metric="signed_value" if word else "held_value"
            links=sorted(links,key=lambda q:abs(float(q[metric])),reverse=True)
            fig=plt.figure(figsize=(8.6,5.4),layout="constrained");gs=fig.add_gridspec(1,2,width_ratios=[3.15,1.23]);ax=fig.add_subplot(gs[0]);side=fig.add_subplot(gs[1]);ax.set_aspect("equal");ax.axis("off");side.axis("off")
            comparable=layer in ("cross_wording","global_adjusted","collective_residual")
            reference=gz(m+"_cross_wording_edges") if comparable else links
            scale=max(abs(float(v[metric])) for v in reference) or 1
            seg=[];colors=[];width=[]
            radius=.012*np.ptp(np.array(list(X.values())),axis=0).max()
            for edge in reversed(links):
                a,b=edge["source"],edge["target"];v=float(edge[metric]);mag=min(1,abs(v)/scale)
                col=matplotlib.colors.to_rgba(POS if v>=0 else NEG,alpha=.035+.60*mag**.6)
                if a==b:
                    x0,y0=X[a];ax.add_patch(Arc((x0+.50*radius,y0+.60*radius),2*radius,1.8*radius,angle=18,theta1=235,theta2=555,color=col,lw=.26+1.7*mag**.75,zorder=1))
                    continue
                seg.append([X[a],X[b]]);colors.append(col);width.append(.16+2.25*mag**.75)
            ax.add_collection(LineCollection(seg,colors=colors,linewidths=width,zorder=1))
            if word:
                for edge in links[:38]:
                    a,b=edge["source"],edge["target"]
                    if a!=b:ax.add_patch(FancyArrowPatch(X[a],X[b],arrowstyle="-|>",mutation_scale=6,color=POS if float(edge[metric])>=0 else NEG,lw=.5,shrinkA=4,shrinkB=5,alpha=.7))
            for a,v in nodes.items():
                x,y=X[a];ax.scatter(x,y,s=float(v["size"])**1.47,color=PAL[int(v["community"])%8],edgecolor="white",lw=.35,zorder=2)
            if word:
                important={"banana","fruit","piano","music","river","water","chef","kitchen","key","lock","memory","recall","tree","seed"}
                names=[v for v in ns if v["label"] in important]
            else:names=[v for v in ns if int(v["visible_label"])]
            for v in names:
                x,y=X[v["id"]];ax.annotate(v["label"],(x,y),xytext=(2,3),textcoords="offset points",fontsize=6,color="#172f36",
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.77,pad=.4),zorder=4)
            ax.autoscale();ax.margins(.065);side.text(0,.96,"Prominent measured links" if not layer.startswith("mode") else "Largest trained loadings",weight="bold",fontsize=9,transform=side.transAxes)
            side.text(0,.91,"Magnitude and sign",fontsize=7,color=GRAY,transform=side.transAxes)
            for k,edge in enumerate(links[:7]):
                a,b=nodes[edge["source"]]["label"],nodes[edge["target"]]["label"];value=float(edge[metric]);y=.83-k*.111
                side.text(0,y,a+("  →  " if word else "  ↔  ")+b,fontsize=7.2,transform=side.transAxes)
                side.text(0,y-.045,f"{value:+.4g}",fontsize=8,color=POS if value>=0 else NEG,transform=side.transAxes)
            side.text(0,.035,f"{len(ns)} nodes  ·  {len(links)} displayed links",fontsize=7,color=GRAY,transform=side.transAxes)
            save(fig,"map_"+name)

def extras():
    ext=read("extensions")["models"];fig,ax=form()
    for j,m in enumerate(MOD):
        curves=read("response_curves")["models"][m]
        for a,b in (("banana","fruit"),("piano","music"),("river","water"),("memory","recall")):
            vals=curves[a+" → "+b];ax[j].plot([0,4,8,16],[x["mean"] for x in vals],marker="o",ms=3,label=a+" → "+b,gid=m+"-"+a+"-"+b)
        ax[j].axhline(0,color=GRAY,lw=.6);ax[j].set_xticks([0,4,8,16]);ax[j].set(xlabel="Intervening neutral turns",ylabel="Mean signed square-root change");ax[j].set_title(NAME[m],loc="left")
    common_limits(ax,"y")
    ax[0].legend(fontsize=7);save(fig,"response_curves")
    fig,ax=form()
    for j,m in enumerate(MOD):
        d=read("networks_9")["models"][m]["layers"];rows=["within_covariance","cross_wording","global_adjusted","collective_residual","partial"];xs=np.arange(len(rows))
        ax[j].bar(xs-.17,[d[v]["disjoint_r"] for v in rows],.34,color=C[m],label="Four distinct words")
        ax[j].bar(xs+.17,[d[v]["shared_endpoint_r"] for v in rows],.34,color="#aab3a9",label="Shared endpoint")
        ax[j].set_xticks(xs,["Within","Cross","Adjusted","Residual","Partial"],rotation=25,ha="right");ax[j].axhline(0,c=GRAY,lw=.8);ax[j].set_ylabel("Training–held profile correlation");ax[j].set_title(NAME[m],loc="left")
    ax[0].legend(fontsize=7);save(fig,"network_stability")
    fig,ax=form()
    for j,m in enumerate(MOD):
        v=ext[m]["alternative"]["methods"];labels=["Frozen semantic","Frozen modes","Supervised"];keys=list(v)
        for i,k in enumerate(keys):err(ax[j],i,v[k]["paired_cosine"],C[m])
        ax[j].axhline(0,c=GRAY,lw=.7);ax[j].set_xticks(range(3),labels,rotation=17,ha="right");ax[j].set_ylabel("Independent-panel signed cosine");ax[j].set_title(NAME[m],loc="left")
    common_limits(ax,"y")
    save(fig,"vocabulary_transfer")
    fig,ax=form(height=3.8)
    contrasts=("lag_0_4","lag_4_8","lag_8_16","exposure_1_2","exposure_2_4","repeat_effect_lag0")
    ticks=("Lag 0–4","Lag 4–8","Lag 8–16","Exposure 1–2","Exposure 2–4","Repeat, lag 0")
    for j,m in enumerate(MOD):
        data=ext[m]["perturbations"]["independent_slope_forecasts"]
        for i,key in enumerate(contrasts):
            if data[key]["estimable"]:
                for dx,method,col in [(-.09,"one_coefficient",GRAY),(.09,"eight_modes",C[m])]:
                    err(ax[j],i+dx,data[key]["methods"][method]["mse_gain_over_zero"],col)
        ax[j].axhline(0,c=GRAY,lw=.7);ax[j].set_xticks(range(len(ticks)),ticks,rotation=35,ha="right")
        ax[j].set_ylabel("Held squared-error gain over zero");ax[j].set_title(NAME[m],loc="left")
    ax[0].legend(handles=[Line2D([],[],marker="o",ls="none",c=co,label=nm) for nm,co in (("One coefficient",GRAY),("Eight modes",C["qwen"]))],fontsize=7)
    common_limits(ax,"y")
    save(fig,"slope_forecasts")
    ex=read("examples")["models"];fig,ax=form(height=3.3)
    for j,m in enumerate(MOD):
        for k,r in enumerate(ex[m]):
            ax[j].plot([k-.13,k+.13],[r["predicted"],r["observed"]],color="#a7aeab",lw=1)
            ax[j].scatter(k-.13,r["predicted"],c=POS,marker="s",s=30);ax[j].scatter(k+.13,r["observed"],c=NEG,marker="o",s=30)
        ax[j].axhline(0,c=GRAY,lw=.7);ax[j].set_xticks(range(3),["Preselected","Best cosine","Worst cosine"]);ax[j].set_ylabel("Signed target square-root change");ax[j].set_title(NAME[m],loc="left")
    ax[0].legend(handles=[Line2D([],[],marker=mk,c=col,ls="none",label=s) for s,mk,col in (("Forecast","s",POS),("Observed","o",NEG))],fontsize=7)
    common_limits(ax,"y")
    save(fig,"case_predictions")

if __name__=="__main__":
    functions={"primary":primary,"collective":collective,"signed_loadings":signed_loadings,"predictors":predictors,"maps":maps,"extras":extras}
    for name in sys.argv[1:] or list(functions):functions[name]()
