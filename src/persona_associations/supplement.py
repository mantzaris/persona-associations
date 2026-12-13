"""Descriptive figure panels built entirely from the compact numerical release."""
import csv
import gzip
import json
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .io import read_rows
from .render import BLUE, DARK, FIG, LIGHT, ORANGE, PURPLE, filtered, label, save


def schedule_figures(out):
    raw=filtered(read_rows(out/"trajectories.csv"),split="evaluate")
    paths=defaultdict(list)
    for row in raw:paths[row["schedule"],row["scenario"]].append(row)
    for rs in paths.values():rs.sort(key=lambda r:int(r["turn"]))
    schedules=sorted({s for s,_ in paths},key=lambda s:(len(s),s))
    families=sorted({f for _,f in paths})
    def values(schedule,outcome):
        return np.array([[float(r[outcome]) for r in paths[schedule,f]] for f in families])
    figure,axes=plt.subplots(2,2,figsize=(7.15,4.65),layout="constrained")
    forecast=defaultdict(list)
    with gzip.open(out/"dynamics_forecasts.csv.gz","rt") as handle:
        for r in csv.DictReader(handle):
            if r["outcome"]=="Q" and r["population"]=="supplied" and r["model"] in ("gradual","switch_hmm") and r["schedule"] in ("KKKKEEEE","EEEEKKKK"):
                forecast[r["schedule"],r["model"],int(r["turn"])].append(float(r["whole"]))
    for ax,s,title in zip(axes[0],("KKKKEEEE","EEEEKKKK"),("A   Kind then event","B   Event then kind")):
        y=values(s,"Q");x=np.arange(y.shape[1]);label(ax,title)
        ax.plot(x,y.T,color=LIGHT,lw=.65,alpha=.75)
        ax.plot(x,y.mean(0),color=DARK,lw=1.8,label="Observed mean")
        for m,c,ls,name in (("gradual",BLUE,"--","Gradual"),("switch_hmm",ORANGE,":","Switching")):
            yp=[np.mean(forecast[s,m,j]) for j in x[1:]]
            ax.plot(x[1:],yp,c=c,ls=ls,lw=1.6,label=name)
        ax.axvline(4.5,color=LIGHT,ls="--");ax.set_xlabel("Exchange");ax.set_ylabel("Complete-word Q")
    bottom=min(ax.get_ylim()[0] for ax in axes[0]);top=max(ax.get_ylim()[1] for ax in axes[0])
    for ax in axes[0]:ax.set_ylim(bottom,top)
    axes[0,0].legend(fontsize=6.5,ncol=3,loc="best")
    ax=axes[1,0];label(ax,"C   Two identical final turns")
    for s,c,ls in (("KKEENN",BLUE,"-"),("EEKKNN",ORANGE,"--")):
        y=values(s,"Q")
        ax.plot(np.arange(7),y.mean(0),c=c,ls=ls,marker="o",ms=2.5,label=s)
    ax.axvspan(4.5,6.15,color=LIGHT,alpha=.38);ax.set_xlabel("Exchange");ax.set_ylabel("Scenario mean Q");ax.legend(fontsize=7)
    ax=axes[1,1];label(ax,"D   Dose and neutral washout")
    for symbol,c in (("K",BLUE),("E",ORANGE)):
        for j,wash in enumerate((1,2,4)):
            response=[values(symbol*d+"N"*wash,"Q")[:,-1].mean() for d in (1,2,3,4)]
            ax.plot([1,2,3,4],response,c=c,ls=("-","--",":")[j],marker=("o","s","^")[j],ms=2.5,
                    label=f"{symbol}, {wash}N")
    ax.set_xticks([1,2,3,4]);ax.set_xlabel("Initial exposures");ax.set_ylabel("Mean Q after washout");ax.legend(fontsize=6,ncol=3)
    save(figure,"06c_forecast_traces.pdf")
    with PdfPages(FIG/"06d_schedule_atlas.pdf",metadata={"Title":"Held-out schedule atlas","Creator":"Persona Associations","CreationDate":None,"ModDate":None}) as pdf:
        for outcome,title in (("Q","Complete-word association contrast"),("G","Layer-21 geometry contrast"),("Y","Generated choice score")):
            columns=5;rows=(len(schedules)+columns-1)//columns
            fig,axes=plt.subplots(rows,columns,figsize=(10.7,1.42*rows+1),sharey=True,layout="constrained")
            for ax,s in zip(axes.flat,schedules):
                x=values(s,outcome);ax.plot(np.arange(x.shape[1]),x.T,color=BLUE,alpha=.21,lw=.65)
                ax.plot(x.mean(0),c=DARK,lw=1.55);ax.set_title(s,loc="left",fontsize=8,weight="bold")
                ax.set_xticks([0,len(s)]);ax.grid(axis="y",alpha=.13)
            for ax in list(axes.flat)[len(schedules):]:ax.set_axis_off()
            fig.suptitle(title+" across every registered schedule",fontsize=14,weight="bold")
            fig.supxlabel("Exchange     ·     Thin lines show individual held-out families and the dark line their mean.",fontsize=9)
            fig.supylabel(title,fontsize=9);pdf.savefig(fig);plt.close(fig)


def trajectory_detail_figures(out):
    resolution = filtered(read_rows(out / "dynamics_resolution.csv"), outcome="Q")
    families = sorted({r["scenario"] for r in resolution})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.1, 2.95), layout="constrained")
    label(ax, "A   Largest step after the switch")
    for schedule, c, symbol, dy in (("KKKKEEEE", BLUE, "o", -.13), ("EEEEKKKK", ORANGE, "s", .13)):
        rows = {r["scenario"]: r for r in filtered(resolution, schedule=schedule)}
        vals = [(i, float(rows[f]["largest_step_fraction"])) for i, f in enumerate(families)
                if rows[f]["largest_step_fraction"]]
        ax.scatter([v for _, v in vals], [i+dy for i, _ in vals], c=c, s=13, marker=symbol, label=schedule)
    ax.set_yticks(range(len(families)), [s.replace("_", " ").capitalize() for s in families], fontsize=6.5)
    ax.set_xlim(.20, 1.04); ax.set_xlabel("Fraction of total movement in one exchange")
    ax.legend(fontsize=6, loc="lower right"); ax.grid(axis="x", alpha=.15)
    label(bx, "B   Endpoint and intermediate resolution")
    for i, family in enumerate(families):
        rs = filtered(resolution, scenario=family)
        span = float(rs[0]["endpoint_span"])
        for r, dy in zip(rs, (-.13, .13)):
            count = int(r["intermediate_turns"])
            positive = r["schedule"].startswith("K")
            bx.scatter(span, i+dy, edgecolors=BLUE if positive else ORANGE,
                       facecolors=(BLUE if positive else ORANGE) if count else "white",
                       marker="o" if positive else "s", s=17)
    bx.axvline(2*float(resolution[0]["development_tolerance"]), color=DARK, ls=":", lw=1,
               label="Twice development tolerance")
    bx.set_yticks(range(len(families)), []); bx.legend(fontsize=6, loc="lower right")
    for axis in (ax, bx):
        axis.set_ylim(len(families)-.35, -.7)
    bx.set_xlabel("Absolute Q difference between pure endpoints"); bx.grid(axis="x", alpha=.15)
    save(fig, "06e_individual_transitions.pdf")

    ordinary = filtered(read_rows(out / "ordinary_trajectories.csv"), schedule="KKKEEE")
    pairs = sorted({r["pair"] for r in ordinary})
    fig, axs = plt.subplots(2, 4, figsize=(7.15, 3.25), layout="constrained", sharey=True)
    for i, (ax, pair) in enumerate(zip(axs.flat, pairs)):
        rows = sorted(filtered(ordinary, pair=pair), key=lambda r: int(r["turn"]))
        turns = [int(r["turn"]) for r in rows]
        for field, title, c, ls in (("distance_a", "To A", BLUE, "-"), ("distance_b", "To B", ORANGE, "--"),
                                   ("orthogonal", "Perpendicular", PURPLE, ":")):
            ax.plot(turns, [float(r[field]) for r in rows], c=c, ls=ls, label=title)
        ax.axvline(3.5, c=LIGHT, lw=1); ax.set_title(pair, loc="left", fontsize=8, weight="bold")
        ax.set_xticks([1, 3, 6]); ax.grid(axis="y", alpha=.15)
    fig.supxlabel("Exchange     ·     Three topic A exchanges followed by three topic B exchanges", fontsize=8)
    fig.supylabel("RMS difference per edge (log probability)", fontsize=8)
    axs[0,0].legend(fontsize=5.5, loc="best")
    save(fig, "06f_ordinary_distances.pdf")


def robustness_figure(out):
    estimates=read_rows(out/"estimates.csv")
    blocks=read_rows(out/"robustness_blocks.csv")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.05,2.9),layout="constrained")
    label(ax,"A   Matched cohorts and panel change")
    comparisons=[("evaluate","screened","7B primary"),("replicate","screened","1.5B primary"),("second","all","7B second panel")]
    for i,(stage,stratum,name) in enumerate(comparisons):
        for pop,offset,c in (("natural",-.12,BLUE),("supplied",.12,ORANGE)):
            rs=filtered(estimates,stage=stage,stratum=stratum,arm="ordinary",metric="T",population=pop)
            if not rs:continue
            r=rs[0];m=float(r["estimate"]);lo=float(r["low"] or m);hi=float(r["high"] or m)
            ax.errorbar(m,i+offset,xerr=[[max(0,m-lo)],[max(0,hi-m)]],c=c,marker="o",ms=4,capsize=2,label=pop.capitalize() if i==0 else None)
    cohort_labels=[]
    for stage,stratum,name in comparisons:
        matched=filtered(estimates,stage=stage,stratum=stratum,arm="ordinary",metric="T",population="natural")
        cohort_labels.append(name if matched else name+"\n(0 natural pairs)")
    ax.set_yticks(range(len(comparisons)),cohort_labels);ax.invert_yaxis();ax.axvline(0,color=LIGHT)
    ax.set_xlabel("Cross-pass T (log²)");ax.legend(fontsize=7)
    label(bx,"B   Independent word scoring")
    for name,col in (("natural",BLUE),("natural_and_supplied",PURPLE),("supplied",ORANGE)):
        rs=filtered(blocks,population=name)
        if rs:
            bx.scatter([float(r["cached_T_same_nodes"]) for r in rs],[float(r["direct_T"]) for r in rs],color=col,s=20,label=name.replace("_"," ").capitalize())
    lo=min(bx.get_xlim()[0],bx.get_ylim()[0]);hi=max(bx.get_xlim()[1],bx.get_ylim()[1])
    bx.plot([lo,hi],[lo,hi],c=LIGHT);bx.set_xlim(lo,hi);bx.set_ylim(lo,hi)
    bx.set_xlabel("Cached T, four-node panel");bx.set_ylabel("Full-prefix T, same four nodes");bx.legend(fontsize=6.5)
    save(fig,"09_robustness.pdf")


def causal_figure(out):
    table=out/"causal_contrasts.csv"
    if not table.is_file():return False
    rows=filtered(read_rows(table),reference="no_edit")
    modes=[m for m in ("joint","self","same_condition_other_pass","adjacent_prior_position","seeded_random_earlier_position",
        "norm_matched_noise","keys","values","restricted","joint_restricted") if any(r["mode"]==m for r in rows)]
    names={"joint":"Joint swap","self":"Self","same_condition_other_pass":"Same condition","adjacent_prior_position":"Adjacent position",
           "seeded_random_earlier_position":"Random position","norm_matched_noise":"Matched noise","keys":"Keys","values":"Values",
           "restricted":"Restricted reads","joint_restricted":"Joint + restriction"}
    fig,axes=plt.subplots(1,3,figsize=(7.2,3.15),layout="constrained",sharey=True)
    for ax,field,title in zip(axes,("Y","Q","factual"),("A   Choice transfer","B   Quartet transfer","C   Factual accuracy")):
        label(ax,title)
        choices=(("both",DARK,0,"Both"),) if field=="factual" else (("A",BLUE,-.13,"B to A"),("B",ORANGE,.13,"A to B"))
        for i,mode in enumerate(modes):
            for side,c,offset,legend in choices:
                match=filtered(rows,mode=mode,outcome=field,recipient=side)
                if not match or not match[0]["estimate"]:continue
                r=match[0];v=float(r["estimate"]);lo=float(r["low"] or v);hi=float(r["high"] or v)
                ax.errorbar(v,i+offset,xerr=[[max(0,v-lo)],[max(0,hi-v)]],marker="o",ms=3,c=c,capsize=1.5,
                          label=legend if i==0 else None)
        ax.axvline(0,c=LIGHT);ax.set_xlabel("Oriented shift" if field!="factual" else "Accuracy change")
        if field=="factual":ax.axvline(-.05,c=ORANGE,ls=":",lw=1)
    axes[0].set_yticks(range(len(modes)),[names[m] for m in modes]);axes[0].invert_yaxis();axes[0].legend(fontsize=6)
    save(fig,"07_causal_controls.pdf");return True
