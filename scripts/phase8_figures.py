"""Vector plates for the internal network atlas. All numerical inputs were produced on the Ada."""
import csv
import gzip
import json
import os
import sys
import textwrap
from pathlib import Path
os.environ.setdefault("SOURCE_DATE_EPOCH","1797292800")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from matplotlib import colors
from matplotlib.patches import FancyArrowPatch
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/ada_associations_v8";FIG=ROOT/"figures/phase8"
FIG.mkdir(parents=True,exist_ok=True)
read=lambda path:json.loads(path.read_text())
def table(n):
    with (OUT/"tables"/(n+".csv")).open() as h:return list(csv.DictReader(h))
def gz(n):
    with gzip.open(OUT/"networks"/(n+".csv.gz"),"rt") as h:return list(csv.DictReader(h))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.2,"axes.titlesize":11,"axes.labelsize":9.2,"axes.spines.top":False,
    "axes.spines.right":False,"axes.edgecolor":"#a6b3b5","xtick.color":"#455b61","ytick.color":"#455b61","text.color":"#18323b",
    "axes.labelcolor":"#27464f","svg.fonttype":"none","svg.hashsalt":"phase-eight-v1","pdf.fonttype":42,"savefig.facecolor":"white"})
INK="#17353f";TEAL="#19778d";RUST="#bb5439";GREEN="#58856b";GRAY="#78868b";PALETTE=["#24759A","#BB6138","#53825B","#95608F","#9E8532","#557FAD","#AC556B","#647552"]
PHASE=sys.argv[1] if len(sys.argv)>1 else "historical"
MOD=("qwen","phi");NAMES={"qwen":"Qwen","phi":"Phi"};plates=[]
def new(title,desc,w=11,h=5.8):
    fig=plt.figure(figsize=(w,h));fig.text(.055,.96,title,ha="left",va="top",fontsize=19,weight="bold",color=INK)
    fig.text(.057,.885,desc,ha="left",va="top",fontsize=9.2,color="#42616a")
    return fig
def finish(fig,key,foot):
    fig.text(.057,.035,foot,fontsize=8.2,color="#425c64",ha="left",va="bottom")
    fig.savefig(FIG/(key+".pdf"),metadata={"Creator":"Persona Associations, Phase 8"})
    fig.savefig(FIG/(key+".svg"),metadata={"Creator":"Persona Associations, Phase 8"})
    svg=FIG/(key+".svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
    plt.close(fig);plates.append(key)
def light(ax):
    ax.grid(axis="y",color="#dce4e5",lw=.7);ax.set_axisbelow(True)
def txt(s,n=42):return "\n".join(textwrap.wrap(s,width=n,break_long_words=False))
def letter(ax,k):
    ax.text(0,1.035,k,transform=ax.transAxes,ha="left",va="bottom",weight="bold",color=INK)
def points(ax,seq,identifiers=()):
    for i,(lab,r,c) in enumerate(seq):
        v,lo,hi=(r[k] for k in ("mean","lo","hi"))
        line,=ax.plot([lo,hi],[i,i],c=c,lw=2)
        point=ax.scatter(v,i,c=c,s=40,zorder=3,edgecolor="white",linewidth=.6)
        if identifiers:
            line.set_gid(identifiers[i]+"-interval")
            point.set_gid(identifiers[i]+"-point")
    ax.set_yticks(range(len(seq)),[a[0] for a in seq]);ax.invert_yaxis();ax.grid(axis="x",color="#dce4e5")
def plate_A():
    m="qwen";nodes=gz(m+"_"+PHASE+"_neutral_nodes");pos={int(r["id"]):(float(r["x"]),float(r["y"])) for r in nodes}
    keep={0,1,5,8,12,16,17,24,33,49,61};p=np.load(OUT/"plates"/(m+"_"+PHASE+".npz"))
    ev=read(OUT/("evidence_"+PHASE+".json"))["models"][m]["central"]
    fig=new("Words and their measured associations",f"Qwen  ·  {ev['family']}  ·  identical concept positions and neutral-selected arrows in each panel")
    axs=fig.subplots(1,3);fig.subplots_adjust(left=.045,right=.97,bottom=.18,top=.77,wspace=.1)
    for ax,name,cap in zip(axs,("neutral","ab","ba"),("Neutral reference","History AB","Same exchanges, BA")):
        for i,j,v in p[name+"_edges"].T:
            a,b=pos[int(i)],pos[int(j)]
            ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=4+5*float(v)**.5,color=TEAL,alpha=.20+.65*min(1,float(v)),
                lw=.18+2.3*float(v)**.5,shrinkA=2,shrinkB=2,zorder=1))
        for r in nodes:
            j=int(r["id"]);x,y=pos[j];ax.scatter(x,y,c=PALETTE[int(r["community"])%8],s=15,zorder=2)
            if j in keep:ax.annotate(r["label"],(x,y),xytext=(2,4),textcoords="offset points",fontsize=7.1,bbox=dict(fc="white",ec="none",alpha=.78,pad=.3))
        ax.set_aspect("equal");ax.set_xlim(-700,705);ax.set_ylim(-600,600);ax.axis("off");ax.set_title(cap,loc="left")
    finish(fig,"A_first_order_"+PHASE,"Arrow width grows with the square root of native word probability. Each cue contributes its two strongest neutral external destinations.")
def plate_B():
    fig=new("A signed network on word associations","Historical discovery  ·  256 association nodes per checkpoint  ·  reduced views contain training-selected connected links")
    axs=fig.subplots(1,2);fig.subplots_adjust(left=.045,right=.985,bottom=.16,top=.77,wspace=.14)
    for ax,m in zip(axs,MOD):
        nodes=gz(m+"_coupling_readable_nodes");edges=gz(m+"_coupling_readable_edges")
        # Ledger layout for fully legible endpoint labels; the geometric layout is retained in the native companion plates.
        by={r["id"]:r for r in nodes}
        for i,r in enumerate(edges[:7]):
            e=by[r["source"]];g=by[r["target"]];v=float(r["signed_value"]);y=1-(i+.5)/7
            ax.text(.005,y,e["label"],va="center",fontsize=8.4,color=INK)
            ax.plot([.36,.55],[y,y],transform=ax.transAxes,color=TEAL if v>0 else RUST,lw=1.3+3*abs(v),solid_capstyle="round")
            ax.text(.455,y+.027,f"{v:+.2f}",ha="center",va="bottom",fontsize=7.2,color=TEAL if v>0 else RUST)
            ax.text(.59,y,g["label"],va="center",fontsize=8.4,color=INK)
        ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off");ax.set_title(NAMES[m],loc="left")
    finish(fig,"B_readable_coupling","Line color and label encode signed discovery coupling. The two word sets in each row are disjoint. A word can repeat within a single association.")
def backbone():
    fig=new("Selected paths through the association network","A fixed-coordinate view of connected, stable discovery links between associations that share no word identities",11.5,6.7)
    grids=fig.add_gridspec(2,2,left=.055,right=.975,top=.78,bottom=.16,hspace=.08,wspace=.22,height_ratios=(2.6,1.1))
    for col,m in enumerate(MOD):
        ax=fig.add_subplot(grids[0,col]);ax.set_aspect("equal");ax.axis("off")
        ns=gz(m+"_coupling_readable_nodes");es=gz(m+"_coupling_readable_edges")
        loc={v["id"]:(float(v["x"]),float(v["y"])) for v in ns}
        for edge in es:
            p,q=loc[edge["source"]],loc[edge["target"]];v=float(edge["signed_value"])
            ax.plot([p[0],q[0]],[p[1],q[1]],c=TEAL if v>0 else RUST,lw=1+3*abs(v),zorder=1)
        for j,node in enumerate(ns):
            p=loc[node["id"]];ax.scatter(*p,s=130,c=PALETTE[int(node["community"])%8],zorder=2,edgecolors="white",lw=.6)
            ax.text(*p,chr(65+j),ha="center",va="center",color="white",fontsize=8,weight="bold",zorder=3)
        ax.margins(.12);ax.set_title(NAMES[m],loc="left")
        key=fig.add_subplot(grids[1,col]);key.axis("off")
        for j,node in enumerate(ns):
            key.text(.01+.50*(j//5),.92-.19*(j%5),chr(65+j)+"   "+node["label"],fontsize=8.2,va="top")
    finish(fig,"B_fixed_coordinate_paths","Node colors denote training modules. Blue-green links are positive and rust links negative. Strength is the absolute discovery cross-wording coefficient.")
def plate_C():
    m="qwen";r=read(OUT/("evidence_"+PHASE+".json"))["models"][m]["central"];case=r["association_diagram"]
    d=np.load(OUT/"plates"/(m+"_"+PHASE+".npz"))
    fig=new("How one association becomes a predictor of another",f"Qwen  ·  {case['family']}  ·  {case['topics'][0]} and {case['topics'][1]}  ·  one source and one withheld target from the fitted sparse graph",11.5,6.9)
    grid=fig.add_gridspec(2,3,left=.07,right=.965,top=.78,bottom=.17,wspace=.58,hspace=.62,height_ratios=(.62,1.5))
    for j,(head,lab,detail,color) in enumerate((("1   Observed association",r["source"],"Wording 1, source concepts",TEAL),
        ("2   Fitted link","Association → association",f"Link contribution to prediction   {case['one_link_prediction']:+.5f}",GREEN),
        ("3   Withheld association",r["target"],"Wording 2, target concepts",RUST))):
        ax=fig.add_subplot(grid[0,j]);ax.axis("off");ax.set_xlim(0,1);ax.set_ylim(0,1)
        ax.text(0,1.03,head,weight="bold",fontsize=10)
        if j in (0,2):
            a,b=lab.split(" → ")
            for xp,w in ((.19,a),(.80,b)):
                ax.text(xp,.59,w,ha="center",va="center",fontsize=9.2,color=color,weight="bold",zorder=3,
                    bbox=dict(boxstyle="round,pad=.49,rounding_size=.85",fc="white",ec=color,lw=1.7))
            ax.annotate("",(.66,.59),(.32,.59),arrowprops=dict(arrowstyle="-|>",color=color,lw=1.6))
        else:
            for yp,w in ((.78,r["source"]),(.32,r["target"])):
                ax.text(.5,yp,w,ha="center",va="center",fontsize=9.5,bbox=dict(boxstyle="round,pad=.35",fc="white",ec=GREEN,lw=1.5))
            ax.annotate("",(.5,.43),(.5,.67),arrowprops=dict(arrowstyle="-|>",color=GREEN,lw=1.3))
        ax.text(.5,-.03,detail,ha="center",fontsize=7.6)
    ax=fig.add_subplot(grid[1,0]);ax.scatter(d["train_source"],d["train_target"],s=8,alpha=.4,c=GRAY,rasterized=False)
    ax.set(xlabel="Observed source Δ√P",ylabel="Withheld target Δ√P",title="Discovery families")
    ax=fig.add_subplot(grid[1,1]);ax.scatter(d["test_source"],d["test_target"],s=8,alpha=.43,c=TEAL)
    ax.set(xlabel="Observed source Δ√P",ylabel="Withheld target Δ√P",title="Independent families")
    ax=fig.add_subplot(grid[1,2]);ax.scatter(d["test_prediction"],d["test_target"],s=8,alpha=.48,c=RUST)
    ax.set(xlabel="Full graph prediction of Δ√P",ylabel="Measured target Δ√P",title="Withheld prediction")
    for ax in fig.axes[-3:]:
        ax.axhline(0,color="#b9c9cb",lw=.65);ax.axvline(0,color="#b9c9cb",lw=.65)
        ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(5))
        fmt=ScalarFormatter(useMathText=True);fmt.set_powerlimits((-3,3));ax.xaxis.set_major_formatter(fmt)
        ax.tick_params(labelsize=7.8)
    finish(fig,"C_two_levels_"+PHASE,f"Each dot is one family. Target prediction uses all fitted incoming links. For the displayed family the target forecast is {case['target_prediction']:+.5f}, measured {case['target']['root_change'][1]:+.5f}.")
def plate_D():
    rows=table("population_geometry");fig=new("What semantic and contextual pooling preserve","Historical Phase 7 evaluation  ·  each group representation fits one rank-eight predictor on the same Phase 6 families")
    axs=fig.subplots(1,2);fig.subplots_adjust(left=.11,right=.97,top=.77,bottom=.18,wspace=.40)
    for ax,m in zip(axs,MOD):
        subset=[r for r in rows if r["model"]==m]
        for r in subset:
            name=r["name"]
            if name.startswith("strength_matched"):continue
            label={"neutral_coblock":"Semantic","signed_edge_modules":"Signed contextual","context_word_blocks":"Context words","supervised_edge_modules":"Supervised"}.get(name)
            if not label and not name.startswith("random_"):continue
            x=float(r["cancellation"]);y=float(r["mean_cosine"])
            col=GRAY if not label else {"Semantic":RUST,"Signed contextual":TEAL,"Context words":GREEN,"Supervised":"#8c658c"}[label]
            ax.scatter(x,y,s=55 if label else 15,color=col,alpha=1 if label else .5,zorder=3,label=label)
        ax.legend(frameon=False,fontsize=7.1,loc="best")
        ax.set(xlabel="Mean within-group cancellation",ylabel="Disjoint predictive cosine",title=NAMES[m]);ax.margins(.18,.22);light(ax)
    finish(fig,"D_population_geometry","Gray points are 24 single randomized partitions. A value of one on the horizontal axis means complete cancellation inside a group.")
def plate_E():
    info=read(OUT/("geometry_"+PHASE+".json"))["models"];ss=table("fixed_probes_"+PHASE)
    fig=new("Large changes and advance probe selection",f"{PHASE.capitalize()} families  ·  within-family concentration and performance of a selector fixed using Phase 6")
    axs=fig.subplots(1,2);fig.subplots_adjust(left=.09,right=.98,top=.76,bottom=.19,wspace=.38)
    counts=(1,2,4,8,16,32,64,128,256,512)
    for m,c in zip(MOD,(TEAL,RUST)):
        axs[0].plot(counts,info[m]["cumulative_mean"],"-o",ms=3,color=c,label=NAMES[m])
        for label,style in (("reproducible","-"),("random","--")):
            a=[r for r in ss if r["model"]==m and r["selector"]==label]
            axs[1].plot([int(r["cells"]) for r in a],[float(r["accuracy"]) for r in a],style,color=c,marker="o",ms=3,label=NAMES[m]+" "+label)
    axs[0].set(xlabel="Edges ranked within each family",ylabel="Cumulative squared Δ√P",ylim=(0,1.05))
    axs[1].set(xlabel="Edges fixed before evaluation",ylabel="Same-cue order accuracy",ylim=(.4,1.03))
    for ax in axs:ax.set_xscale("log",base=2);ax.legend(fontsize=7,frameon=False);light(ax)
    finish(fig,"E_localization_"+PHASE,"The left ranking sees the measured family. The right selector sees training families only. Small edge counts can still require many distinct cue prompts.")
def plate_F():
    rows=table("self_retraining");fig=new("Where self-associations enter the prediction","Phase 7 historical evaluation  ·  source and target use disjoint concepts  ·  each main restriction is retrained on Phase 6")
    axs=fig.subplots(1,2);fig.subplots_adjust(left=.23,right=.975,top=.76,bottom=.16,wspace=.78)
    labs=(("diag_to_diag","Self → self"),("diag_to_off","Self → external"),("off_to_diag","External → self"),("off_to_off","External → external"),("all_to_all","All → all"),("mask_after_all_fit","Mask after fit"),("matched_external_deletion","Matched external deletion"))
    for ax,m in zip(axs,MOD):
        seq=[]
        for key,label in labs:
            r=next(v for v in rows if v["model"]==m and v["method"]==key)
            seq.append((label,dict(mean=float(r["accuracy"]),lo=float(r["lo"]),hi=float(r["hi"])),RUST if "Self" in label else TEAL))
        points(ax,seq);ax.axvline(.5,ls="--",lw=.8,c=GRAY);ax.set_xlim(.32,1.01);ax.set_xlabel("Order accuracy");ax.set_title(NAMES[m])
    finish(fig,"F_self_retraining","Intervals resample whole families. Different coordinates change both the available information and the fitted observer.")
def plate_G():
    q=table("projection_"+PHASE)
    fig=new("Prediction of a decision sign after random projection",f"{PHASE.capitalize()} families  ·  twelve independent Gaussian projections per dimension  ·  lines are conditional Gaussian predictions")
    axs=fig.subplots(1,2);fig.subplots_adjust(left=.09,right=.975,top=.76,bottom=.19,wspace=.31)
    for ax,m in zip(axs,MOD):
        a=[r for r in q if r["model"]==m and r["method"]=="gaussian"];x=[int(r["dimension"]) for r in a]
        ax.fill_between(x,[float(r["seed_min"]) for r in a],[float(r["seed_max"]) for r in a],color=TEAL,alpha=.13,label="Projection-seed range")
        ax.plot(x,[float(r["gaussian_predicted_accuracy"]) for r in a],color=RUST,lw=1.6,label="Theory")
        ax.scatter(x,[float(r["accuracy"]) for r in a],s=22,color=TEAL,label="Observed",zorder=3)
        ax.set(xlabel="Projection dimension",ylabel="Order accuracy",ylim=(.5,1.01),title=NAMES[m]);ax.set_xscale("log",base=2);light(ax);ax.legend(frameon=False,fontsize=7.5)
    finish(fig,"G_gaussian_"+PHASE,"Binary decisions require the sign of the projected inner product. A high probability of retaining that sign places little restriction on reconstruction error.")
def plate_H():
    r=table("alignment_"+PHASE);fig=new("What paired training adds across architectures",f"{PHASE.capitalize()} evaluation  ·  teaching pairs are independent Phase 6 families  ·  rank-eight corresponding-coordinate transfer")
    axs=fig.subplots(1,2);fig.subplots_adjust(left=.09,right=.975,top=.76,bottom=.19,wspace=.34)
    for ax,m,c in zip(axs,MOD,(TEAL,RUST)):
        a=[v for v in r if v["source"]==m and v["scope"]=="corresponding" and v["method"]=="reduced_ridge" and v["rank"]=="8"]
        a=sorted({int(v["train_families"]):v for v in a}.items());ax.plot([k for k,v in a],[float(v["accuracy"]) for k,v in a],"-o",color=c,ms=4,label="Paired map")
        baseline=next(v for v in r if v["source"]==m and v["scope"]=="corresponding" and v["method"]=="zero_shot")
        ax.axhline(float(baseline["accuracy"]),color=GRAY,ls="--",label="Direct coordinates")
        a=next(v for v in r if v["source"]==m and v["scope"]=="corresponding" and v["method"]=="matched_schedule_mismatch")
        ax.axhline(float(a["accuracy"]),color=GREEN,ls=":",label="Wrong paired families")
        ax.set(xlabel="Paired training families",ylabel="Target order accuracy",ylim=(.25,1.02),title=NAMES[m]+" → "+NAMES["phi" if m=="qwen" else "qwen"]);ax.set_xscale("log",base=2);light(ax);ax.legend(frameon=False,fontsize=7.2)
    finish(fig,"H_alignment_"+PHASE,"Each target uses the other independently written version. Strong transfer with mismatched families limits an interpretation in terms of conversation identity.")
def plate_I():
    m="qwen";r=read(OUT/"evidence_fresh.json")["models"][m]["identity"];p=np.load(OUT/"plates"/(m+"_identity.npz"))
    fig=new("One source conversation, four anonymous candidates",f"Qwen  ·  first complete quartet  ·  source {r['source']}  ·  correct target revealed after scoring",11.5,6.6)
    grid=fig.add_gridspec(2,5,left=.055,right=.975,top=.76,bottom=.14,wspace=.2,hspace=.30,height_ratios=(1.1,.64))
    v=.04
    for j in range(5):
        ax=fig.add_subplot(grid[0,j]);a=p["source"] if j==0 else p["candidates"][j-1]
        im=ax.imshow(a,cmap="RdBu_r",vmin=-v,vmax=v,interpolation="nearest");ax.set_xticks([]);ax.set_yticks([])
        ax.set_title("Source S" if j==0 else "Target "+r["candidates"][j-1]["code"],fontsize=10)
        ax=fig.add_subplot(grid[1,j]);ax.axis("off")
        if j==0:s="Wording 1\n"+r["source_text"][0][0]
        else:
            c=r["candidates"][j-1];s=f"|cos| = {r['scores'][j-1]:.3f}\n"+c["wording"][0][0]
            if j-1==r["true_column"]:s+="\nCorresponding family"
        ax.text(0,.98,"\n".join(txt(line,24) for line in s.splitlines()),va="top",fontsize=8.5,color=INK)
    finish(fig,"I_anonymous_quartet","Each heat map spans −0.04 to +0.04 in signed Δ√P. Blue denotes negative and red positive. Target signs are independently hidden. White diagonals are withheld.")
def plate_J():
    r=read(OUT/("examples_"+PHASE+".json"))["cases"];fig=new("The same observer can succeed or reverse",f"{PHASE.capitalize()} Qwen examples  ·  exact native probabilities are shown for the strongest additive contribution to each family score",11.3,6.4)
    axs=fig.subplots(1,3);fig.subplots_adjust(left=.065,right=.98,top=.76,bottom=.18,wspace=.28)
    for ax,kind in zip(axs,("typical","success","reversal")):
        row=next(v for v in r if v["subject"]=="qwen" and v["selection"]==kind);ax.axis("off")
        ax.text(0,.99,row["family"]+"  ·  "+kind.capitalize(),weight="bold",fontsize=12,va="top")
        ax.text(0,.88,txt(" / ".join(row["topics"]),31),fontsize=9,color=GRAY,va="top")
        for y,k,i in ((.70,"source",0),(.44,"target",2)):
            h=row[k];v=h["probabilities"];ax.text(0,y,h["label"],weight="bold",fontsize=11,color=TEAL if k=="source" else RUST)
            ax.text(0,y-.085,f"AB {v[i]:.5f}     BA {v[i+1]:.5f}",fontsize=9)
            ax.text(0,y-.16,f"ΔP {h['signed_probability'][i//2]:+.5f}",fontsize=8.5)
        ax.text(0,.13,f"Target forecast   {row['target_prediction']:+.5f} Δ√P\nMeasured target  {row['target']['root_change'][1]:+.5f} Δ√P\nFamily cosine      {row['order_cosine']:+.3f}",fontsize=8.4,linespacing=1.5)
    finish(fig,"J_measured_cases_"+PHASE,"Typical means median signed cosine. Success and reversal are the largest and smallest observed cosines among eligible full-panel families. All three were selected retrospectively.")
if PHASE=="historical":
    plate_B();backbone();plate_D();plate_F()
plate_A();plate_C();plate_E();plate_G();plate_H();plate_J()
if PHASE=="fresh":plate_I()
from phase8_fig_extras import produce
produce(sys.modules[__name__])
(OUT/("figure_index_"+PHASE+".json")).write_text(json.dumps(plates,indent=2)+"\n")
