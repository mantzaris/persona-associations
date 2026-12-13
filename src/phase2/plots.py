"""Static scientific figures from released GPU summaries."""
import matplotlib.pyplot as plt
from .common import *
from .drawing import save,INK,PLUS,MINUS
def build():
    f=json_at(OUT/"findings.json");fr=read_rows(OUT/"family_estimates.csv")
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),sharey=True);fig.subplots_adjust(left=.12,right=.98,bottom=.19,top=.88,wspace=.30)
    for ax,m in zip(axes,("qwen","phi")):
        sub=[r for r in fr if r["model"]==m and r["natural"]=="True"]
        if sub:
            for j,r in enumerate(sub):ax.plot([0,1],[float(r["order"]),float(r["relation"])],lw=.75,alpha=.37,c="#7492a1")
            for j,key in enumerate(("order","relation")):
                e=f["models"][m]["estimates"]["natural"][key]
                ax.errorbar(j,e["mean"],yerr=[[e["mean"]-e["lo"]],[e["hi"]-e["mean"]]],fmt="o",ms=8,color=PLUS,capsize=6,lw=2)
        ax.axhline(0,linewidth=.8,color=INK,alpha=.45);ax.set_xlim(-.28,1.28)
        ax.set_xticks([0,1],["Order edit","Partner swap"]);ax.spines[["right","top"]].set_visible(False)
        ax.set_title("Qwen2.5-7B" if m=="qwen" else "Phi-4-mini",loc="left",fontweight="bold",color=INK)
        ax.set_ylabel("Cross-rewrite product  ·  squared log units")
    save(fig,FIG/"paired_effects")
    fig,axes=plt.subplots(1,2,figsize=(12,4.1));fig.subplots_adjust(left=.09,right=.98,top=.86,bottom=.26,wspace=.38)
    rows=read_rows(OUT/"layer_comparisons.csv")
    for m,color,mark in (("qwen",PLUS,"o"),("phi",MINUS,"s")):
        sub=[r for r in rows if r["model"]==m];x=[int(r["layer"]) for r in sub];y=[float(r["rho"]) for r in sub]
        axes[0].errorbar(x,y,yerr=[[t-float(r["simul_lo"]) for t,r in zip(y,sub)],[float(r["simul_hi"])-t for t,r in zip(y,sub)]],label=m,fmt=mark+"-",color=color,capsize=3)
    ax=axes[0];ax.axhline(0,lw=.7,color=INK);ax.legend(frameon=False);ax.set_ylabel("Cross-rewrite rank correlation");ax.set_xlabel("Transformer layer");ax.set_title("Representation shape and network change",loc="left",fontsize=11)
    b=read_rows(OUT/"behavior_comparisons.csv")
    for i,m in enumerate(("qwen","phi")):
        sub=[r for r in b if r["model"]==m and r["predictor"]=="network" and r["baseline"]=="zero" and r["outcome"]=="closed" and r["mean"]]
        if sub:
            r=sub[0];v=float(r["mean"]);axes[1].errorbar(v,i,xerr=[[v-float(r["lo"])],[float(r["hi"])-v]],fmt="o",color=(PLUS,MINUS)[i],capsize=4)
    ax=axes[1];ax.axvline(0,c=INK,lw=.8);ax.set_yticks([0,1],["Qwen","Phi"]);ax.set_ylim(-.6,1.6);ax.set_title("Behavioral transfer on balanced choices",loc="left",fontsize=11);ax.set_xlabel("Squared loss improvement over zero");ax.ticklabel_format(style="sci",axis="x",scilimits=(-2,2))
    for ax in axes:ax.spines[["right","top"]].set_visible(False)
    save(fig,FIG/"transfer_layers")
    import gzip,csv
    with gzip.open(OUT/"temporal_forecasts.csv.gz","rt") as stream:time=list(csv.DictReader(stream))
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),sharex=True,sharey=True);fig.subplots_adjust(left=.08,right=.98,bottom=.2,top=.87,wspace=.28)
    for ax,kind in zip(axes,("ordinary","controlled")):
        sub=[r for r in time if r["kind"]==kind and r["schedule"]=="reversal" and r["mode"]=="schedule"]
        for fam in sorted({r["family"] for r in sub}):
            obs=[r for r in sub if r["family"]==fam and r["forecast"]=="equal"];x=[int(r["turn"]) for r in obs]
            ax.plot(x,[float(r["target"]) for r in obs],c="#758b9e",alpha=.5,lw=.9,marker=".",ms=3)
        for name,color in (("equal",PLUS),("switch",MINUS)):
            obs=[r for r in sub if r["family"]==sorted({r["family"] for r in sub})[0] and r["forecast"]==name]
            ax.plot([int(r["turn"]) for r in obs],[float(r["prediction"]) for r in obs],c=color,lw=2,label=name)
        ax.set_title("Ordinary topics" if kind=="ordinary" else "Matched partnerships",loc="left",color=INK,fontweight="bold")
        ax.set_xlabel("Exchange");ax.set_ylabel("Projection on reference difference");ax.spines[["right","top"]].set_visible(False);ax.legend(frameon=False,ncol=2)
    save(fig,FIG/"trajectory_forecasts")
