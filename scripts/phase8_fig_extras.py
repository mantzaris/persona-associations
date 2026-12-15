"""Additional atlas plates rendered from GPU-computed summaries. No scientific fits run here."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np


def modules(ctx, detail):
    fig=ctx.new("Which static roles share a contextual module?",
        "Discovery panel  ·  each cell counts directed associations assigned to both a static role pair and a contextual module",11.6,6.0)
    axs=fig.subplots(1,2);fig.subplots_adjust(left=.075,right=.92,top=.73,bottom=.25,wspace=.28)
    limit=max(max(max(v) for v in detail[m]["organization"]["counts"]) for m in ctx.MOD)
    for ax,m in zip(axs,ctx.MOD):
        z=detail[m]["organization"];im=ax.imshow(z["counts"],cmap="Blues",vmin=0,vmax=limit,aspect="auto")
        ax.set_xticks(range(11),z["static_labels"],rotation=48,ha="right",fontsize=7.4)
        ax.set_yticks(range(8),range(1,9),fontsize=8)
        ax.set(xlabel="Neutral cue group → response group",ylabel="Signed contextual module",title=ctx.NAMES[m])
    fig.colorbar(im,cax=fig.add_axes([.94,.26,.012,.44]),label="Associations")
    ctx.finish(fig,"D_module_crossings","The ten most frequent neutral role pairs are displayed separately within each checkpoint. The last column combines all remaining pairs.")


def core(ctx,detail,phase):
    fig=ctx.new("Influential associations in the discovery network",
        "All positions match the native signed graph  ·  color identifies the 32 strongest of the 256 association nodes",11.6,6.5)
    grid=fig.add_gridspec(1,2,left=.055,right=.985,top=.77,bottom=.16,wspace=.13)
    for k,m in enumerate(ctx.MOD):
        ax=fig.add_subplot(grid[k]);ax.set_aspect("equal");ax.axis("off")
        obj=detail[m]["organization"];high=set(obj["core_ids"])
        nodes=ctx.gz(m+"_coupling_nodes");edges=ctx.gz(m+"_coupling_edges")
        xy={int(v["id"]):(float(v["x"]),float(v["y"])) for v in nodes}
        segments=[(xy[int(v["source"])],xy[int(v["target"])]) for v in edges]
        ax.add_collection(LineCollection(segments,colors="#9eafb2",linewidths=.32,alpha=.3))
        for rank,color,size in ((False,"#b4c1c4",9),(True,ctx.RUST,28)):
            pts=[xy[j] for j in xy if (j in high)==rank];ax.scatter(*zip(*pts),c=color,s=size,linewidth=0,zorder=2)
        ax.autoscale_view();ax.margins(.06)
        ax.set_title(f"{ctx.NAMES[m]}   ·   {100*obj['core_weight_share']:.0f}% of displayed weight touches the core",fontsize=9.8)
    ctx.finish(fig,"E_network_core","Core membership is defined by absolute weighted discovery strength. A link touching two core nodes is counted once. Layout has no semantic distance units.")


def topic_support(ctx, detail, phase):
    s=ctx.read(ctx.OUT/("secondary_"+phase+".json"))["models"]
    fig=ctx.new("Stable probe support and graph deletion",
        f"{phase.capitalize()} families  ·  support of the four most repeatable training cells across topic groups  ·  deletion of strongest fitted matching layers",11.6,6.6)
    grid=fig.add_gridspec(2,2,left=.12,right=.97,top=.76,bottom=.20,wspace=.38,hspace=.85,height_ratios=(1.25,1))
    for k,m in enumerate(ctx.MOD):
        z=detail[m]["support"];domains=sorted(z["domain_counts"],key=lambda v:(-v["n"],v["domains"]))[:6]
        ax=fig.add_subplot(grid[0,k]);x=range(len(domains));markers=("o","s","v","D")
        for j,marker in enumerate(markers):
            ax.plot(x,[u["frequencies"][j] for u in domains],marker=marker,ms=4,color=ctx.PALETTE[j],lw=.9,label=z["labels"][j])
        ax.set(ylim=(-.05,1.05),ylabel="Top-32 frequency",title=ctx.NAMES[m])
        ax.set_xticks(list(x),[str(i+1) for i in x]);ax.set_xlabel("Topic-domain pair, largest samples first")
        ax.legend(loc="upper left",bbox_to_anchor=(-.04,1.32),ncol=2,fontsize=6.3,frameon=False);ctx.light(ax)
        ax=fig.add_subplot(grid[1,k]);pre=s[m]["deleted"]
        ax.step([r["fraction"] for r in pre],[r["agreement"] for r in pre],where="post",color=ctx.TEAL,lw=1.5)
        ax.scatter([r["fraction"] for r in pre],[r["agreement"] for r in pre],color=ctx.TEAL,s=22)
        ax.axhline(0,color=ctx.GRAY,lw=.7);ax.set(xlabel="Requested fraction of layers removed",ylabel="Predictive cosine",xlim=(-.05,1.05));ctx.light(ax)
    ctx.finish(fig,"E_support_deletion_"+phase,"Each family contributes two wording-specific top-32 supports. Domain codes and sample counts appear alongside the plate in the atlas. Deletion rounds down to whole layers.")


def reconstruction(ctx,phase):
    rows=ctx.table("projection_"+phase)
    fig=ctx.new("Decision signs and reconstruction have different geometry",
        f"{phase.capitalize()} full panels  ·  observed and predicted agreement with the full sign  ·  random orthogonal reconstruction relative to the original contrast",11.5,5.9)
    axs=fig.subplots(1,2);fig.subplots_adjust(left=.08,right=.975,top=.76,bottom=.19,wspace=.30)
    for m,c in zip(ctx.MOD,(ctx.TEAL,ctx.RUST)):
        for name,ax in (("gaussian",axs[0]),("orthogonal",axs[1])):
            r=[row for row in rows if row["model"]==m and row["method"]==name]
            x=[int(v["dimension"]) for v in r]
            ax.plot(x,[float(v["sign_agreement"]) for v in r],color=c,marker="o",ms=3,label=ctx.NAMES[m]+" sign")
            if name=="gaussian":
                ax.plot(x,[float(v["gaussian_predicted_sign"]) for v in r],color=c,lw=1,ls="--",label=ctx.NAMES[m]+" theory")
            else:ax.plot(x,[float(v["reconstruction_relative_squared"]) for v in r],color=c,ls=":",lw=2,label=ctx.NAMES[m]+" residual")
    for ax,t in zip(axs,("Gaussian projection","Random orthogonal subspace")):
        ax.set(xlabel="Projection dimension",ylabel="Fraction",title=t,ylim=(.45,1.025));ax.set_xscale("log",base=2)
        ax.legend(fontsize=7.2,frameon=False,loc="lower right");ctx.light(ax)
    ctx.finish(fig,"G_sign_reconstruction_"+phase,"One is perfect sign preservation on the solid curves. One on a dotted residual-energy curve means the entire squared norm lies outside the measured subspace.")


def transfer(ctx,phase,diag):
    maps=diag["cross_architecture"]
    fig=ctx.new("A learned map between two models’ responses",
        f"{phase.capitalize()} transfer examples accompany this training-fitted map  ·  source rows and target columns are the eight largest factor-row energies",12.1,7.8)
    axs=fig.subplots(1,2);fig.subplots_adjust(left=.12,right=.96,top=.79,bottom=.32,wspace=.61)
    for ax,m in zip(axs,ctx.MOD):
        z=maps[m];a=np.asarray(z["loadings"])
        vmax=max(abs(v) for row in z["loadings"] for v in row)
        im=ax.imshow(a,cmap="RdBu_r",vmin=-vmax,vmax=vmax,aspect="equal")
        ax.set_yticks(range(8),z["source_labels"],fontsize=7.3)
        ax.set_xticks(range(8),z["target_labels"],rotation=54,ha="right",fontsize=7.3)
        ax.set_title(ctx.NAMES[m]+" → "+ctx.NAMES[z["target"]])
        bar=fig.colorbar(im,ax=ax,orientation="horizontal",fraction=.048,pad=.40)
        bar.ax.tick_params(labelsize=7);bar.set_label("Signed transfer coefficient",fontsize=7.5)
    ctx.finish(fig,"H_transfer_network_"+phase,"Each cell is a directed source-to-target coefficient in a separately fitted rank-eight ridge map. The color range is symmetric within each direction.")


def trajectories(ctx):
    rows=ctx.table("self_trajectories")
    fig=ctx.new("When the cue can be repeated, and when it is discouraged",
        "Same prospectively assigned families under both prompts  ·  first three cues ranked by neutral self probability within each checkpoint",12.0,7.3)
    grid=fig.add_gridspec(2,3,left=.075,right=.98,top=.77,bottom=.20,hspace=.65,wspace=.4)
    x=[0,1,2,3]
    for k,m in enumerate(ctx.MOD):
        zz=[v for v in rows if v["model"]==m];words=list(dict.fromkeys(v["word"] for v in zz))[:3]
        for j,word in enumerate(words):
            ax=fig.add_subplot(grid[k,j]);ls=[v for v in zz if v["word"]==word]
            for name,style in (("unrestricted","-"),("different","--")):
                rs=sorted([v for v in ls if v["prompt"]==name],key=lambda v:int(v["cell"]))
                for field,c in (("self_probability",ctx.RUST),("external_probability",ctx.TEAL)):
                    ax.plot(x,[float(v[field]) for v in rs],style,color=c,marker="o",ms=2.5,lw=1.4)
            ax.set(ylim=(-.02,1.02),title=ctx.NAMES[m]+"   "+word+" / "+ls[0]["external"])
            ax.set_xticks(x,["AB₁","BA₁","AB₂","BA₂"],fontsize=8)
            if j==0:ax.set_ylabel("Native probability")
            ctx.light(ax)
    handles=[Line2D([],[],color=ctx.RUST,label="Cue repeated"),Line2D([],[],color=ctx.TEAL,label="Neutral-selected external word"),
        Line2D([],[],color=ctx.GRAY,label="Original prompt"),Line2D([],[],color=ctx.GRAY,ls="--",label="Different-word prompt")]
    fig.legend(handles=handles,ncol=4,loc="lower center",bbox_to_anchor=(.5,.085),frameon=False,fontsize=8.2)
    ctx.finish(fig,"F_prompt_trajectories","Numbers mark independent wordings. A shared 0–1 probability axis preserves the scale of both the repetition change and remaining external probability.")


def decisions(ctx):
    arr=ctx.read(ctx.OUT/"primary.json")["models"];fig=ctx.new("Two prospective tests of the frozen graph",
        "Native-eligible families  ·  horizontal segments show 95% matched-quartet bootstrap intervals  ·  formal decisions also require multiplicity and practical thresholds",11.7,6.0)
    axs=fig.subplots(1,2);fig.subplots_adjust(left=.12,right=.98,top=.75,bottom=.23,wspace=.61)
    items=[(ctx.NAMES[m],arr[m]["natural"]["matched"]["top1"],c) for m,c in zip(ctx.MOD,(ctx.TEAL,ctx.RUST))]
    ctx.points(axs[0],items,["H1-"+m for m in ctx.MOD]);axs[0].axvline(.25,color=ctx.GRAY,ls="--");axs[0].axvline(.30,color=ctx.GREEN,ls=":")
    axs[0].set(xlabel="Four-way identification accuracy",title="H1   Family retrieval",ylim=(1.65,-.65));axs[0].set_xlim(0,max(.56,1.06*max(r["hi"] for _,r,_ in items)))
    items=[]
    for m,c in zip(ctx.MOD,(ctx.TEAL,ctx.RUST)):
        for tag,name in (("null","rewired"),("global_model","global")):
            items.append((ctx.NAMES[m]+" – "+name,arr[m]["natural"]["h2"][tag]["effect"],c))
    ctx.points(axs[1],items,["H2-"+m+"-"+key for m in ctx.MOD for key in ("null","global_model")]);axs[1].axvline(0,color=ctx.GRAY,ls="--");axs[1].axvline(.015,color=ctx.GREEN,ls=":")
    axs[1].set(xlabel="Graph-minus-control mean cosine",title="H2   Added predictive value")
    ctx.finish(fig,"I_registered_effects","Dashed lines mark chance or zero advantage. Dotted lines mark the advance requirements of 30% identification and 0.015 cosine gain against each comparator.")


def produce(ctx):
    phase=ctx.PHASE;detail=ctx.read(ctx.OUT/("panel_details_"+phase+".json"))["models"]
    diag=ctx.read(ctx.OUT/("diagnostics_"+phase+".json"))
    if phase=="historical":
        modules(ctx,detail);core(ctx,detail,phase);endpoint_classes(ctx)
    familiar_arrows(ctx,phase);topic_support(ctx,detail,phase);reconstruction(ctx,phase);transfer(ctx,phase,diag)
    if phase=="fresh":
        trajectories(ctx);decisions(ctx)

def endpoint_classes(ctx):
    m="qwen";nodes=ctx.gz(m+"_coupling_nodes");edges=ctx.gz(m+"_coupling_edges")
    pos={int(r["id"]):(float(r["x"]),float(r["y"])) for r in nodes}
    fig=ctx.new("Endpoint incidence in the same signed graph",
        "Qwen discovery panel  ·  every panel contains the same 256 nodes at exactly the same positions",11.6,6.5)
    axs=fig.subplots(1,2);fig.subplots_adjust(left=.045,right=.98,top=.77,bottom=.14,wspace=.12)
    for ax,shared,name in zip(axs,(1,0),("Shares at least one word","Disjoint word sets")):
        keep=[v for v in edges if int(v["shared_word"])==shared]
        for s,col in ((1,ctx.TEAL),(-1,ctx.RUST)):
            vals=[v for v in keep if float(v["signed_value"])*s>0]
            seg=[(pos[int(v["source"])],pos[int(v["target"])]) for v in vals]
            ax.add_collection(LineCollection(seg,colors=col,linewidths=.55,alpha=.42))
        ax.scatter(*zip(*pos.values()),s=8,color="#637e87",alpha=.74,zorder=2)
        ax.set_title(name+"   ·   "+str(len(keep))+" links",fontsize=11);ax.autoscale_view();ax.set_aspect("equal");ax.margins(.04);ax.axis("off")
    ctx.finish(fig,"B_endpoint_classes","Blue-green and rust indicate positive and negative discovery coupling. Both panels use the same discovery display threshold.")

def familiar_arrows(ctx,phase):
    region=ctx.read(ctx.OUT/("evidence_"+phase+".json"))["models"]["qwen"]["central"]
    laws=np.load(ctx.OUT/"plates"/("qwen_"+phase+".npz"))
    words={r["label"]:int(r["id"]) for r in ctx.gz("qwen_"+phase+"_neutral_nodes")}
    terms=(("banana","fruit"),("piano","music"),("river","water"),("memory","recall"),("key","lock"),("chef","kitchen"))
    fig=ctx.new("Six familiar arrows in the measured word network",
        f"Qwen  ·  {region['family']}  ·  fixed word pairs in one canonical conversation and its reorder",11.6,6.4)
    grid=fig.add_gridspec(1,4,left=.055,right=.98,top=.76,bottom=.16,wspace=.22,width_ratios=(1.2,1,1,1))
    ku=fig.add_subplot(grid[0,0]);ku.axis("off");ku.set_xlim(0,1);ku.set_ylim(5.5,-.5)
    for i,(u,v) in enumerate(terms):
        ku.text(.00,i,u,va="center",fontsize=10.4);ku.text(.67,i,v,va="center",fontsize=10.4)
        ku.annotate("",(.6,i),(.38,i),arrowprops=dict(arrowstyle="-|>",color=ctx.GRAY,lw=1.1))
    ku.set_title("Directed association",loc="left")
    for j,(key,label) in enumerate((("neutral","Neutral"),("ab","History AB"),("ba","History BA"))):
        ax=fig.add_subplot(grid[0,j+1]);vs=[float(laws[key][words[u],words[v]]) for u,v in terms]
        ax.barh(range(6),vs,color=(ctx.GRAY,ctx.TEAL,ctx.RUST)[j],height=.40)
        ax.set_xlim(0,1);ax.set_ylim(5.5,-.5);ax.set_yticks([]);ax.set_xticks([0,.5,1]);ax.set_xlabel("Probability");ax.set_title(label)
        for i,v in enumerate(vs):
            ax.text(v-.022 if v>.80 else max(.04,v+.035),i,f"{v:.3g}",fontsize=8,va="center",
                    color="white" if v>.80 else ctx.INK,ha="right" if v>.80 else "left")
        ax.spines["left"].set_visible(False);ax.grid(axis="x",color="#dce4e5",lw=.6);ax.set_axisbelow(True)
    ctx.finish(fig,"A_named_arrows_"+phase,"Each number is the unconditional native probability of the complete named response and terminator. The six named events use identical native spellings across histories.")
