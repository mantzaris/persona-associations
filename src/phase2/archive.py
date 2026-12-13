import csv,gzip,shutil
import torch
from .common import *
from .network import community,leading_union
from .drawing import coordinates,triptych

# Independently transcribed from the supplied PDF. All numerical entries are percentages or points.
CASES={
"C03":("foot","shoe","hand",28,2,[(51,91.5,2.5,19.1,-60.5),(31.5,4.1,81.1,67.7,56.6)]),
"C01":("chicken","hen","egg",28,1,[(37.4,55.2,8.2,11.9,-36.3),(30.5,18.3,79.7,67.1,49)]),
"C04":("chicken","egg","feather",26,2,[(88.9,91.5,23,27.5,-65),(.3,1.5,71.7,51,60.4)]),
"C02":("key","piano","shoe",26,1,[(68,95.9,3.7,12.1,-74.1),(.7,2.1,50.8,63,55.5)])}
SWITCHES={
"C03":"chicken feather 60.2 egg 72.4 Y;foot shoe 71.3 hand 74.4 Y;drum stick 53.6 hat 38.3 N;knife chef 66.5 steak 59.2 N",
"C01":"chicken hen 46.3 egg 73.4 Y;chest milk 22.9 spoon 25.7 N;hen chicken 92.0 egg 52.4 N;key piano 41.6 chest 39.2 N",
"C04":"chicken egg 90.2 feather 61.3 Y;key piano 74.9 shoe 46.5 Y;chest feather 24.5 shirt 30.2 N;drum hat 35.2 stick 51.5 N;foot hand 39.3 shoe 39.1 N;spoon soup 41.6 kitchen 65.1 N",
"C02":"key piano 81.9 shoe 56.9 Y;chest spoon 21.7 milk 18.1 N;chicken egg 46.9 feather 52.4 N;drum hat 41.7 stick 42.1 N;foot shoe 36.7 hand 51.5 N;web spider 98.8 soup 62.7 N"}
CLOSE={
"C03":"foot shoe 71.3 10.8;shoe foot >99.9 >99.9;foot hand 17.8 74.4;hand glove 96.6 99.6;glove hand >99.9 >99.9",
"C01":"chicken hen 46.3 10.0;hen chicken 92.0 47.6;chicken egg 24.4 73.4;feather chicken 56.5 77.0;chicken feather 23.1 15.7;egg chicken 97.0 93.9;hen egg 8.0 52.4",
"C04":"chicken hen 8.6 11.3;hen chicken 62.1 84.8;chicken egg 90.2 25.2;feather chicken 92.9 57.2;chicken feather 0.9 61.3;egg chicken 96.2 97.8;hen egg 37.9 15.2",
"C02":"key piano 81.9 7.9;piano key >99.9 >99.9;key shoe 1.4 56.9;shoe foot >99.9 >99.9;foot shoe 36.7 25.7"}

def archive_data():
    names=[r["node"] for r in read_rows(OLD/"nodes.csv")]
    with gzip.open(OLD/"network_edges.csv.gz","rt") as stream:
        rows=list(csv.DictReader(stream))
    blocks={}
    for pair in CASES:
        sub=[r for r in rows if r["pair"]==pair]
        assert len(sub)==len(set((r["cue"],r["target"]) for r in sub))==992
        p=torch.zeros(4,32,32,device=GPU,dtype=torch.double)
        i,j=([names.index(r[k]) for r in sub] for k in ("cue","target"))
        assert all(a!=b for a,b in zip(i,j))
        for k,label in enumerate(PASSES):
            p[k,i,j]=torch.tensor([float(r["P_"+label]) for r in sub],device=GPU,dtype=p.dtype)
        assert float((p.sum(2)-1).abs().max())<1e-7
        blocks[pair]=p
    return names,blocks

def run(stage,options,device):
    names,blocks=archive_data()
    examples=read_rows(OLD/"anchor_examples.csv");materials=json_at(OLD/"screened_materials.json")
    pooled=torch.stack(list(blocks.values())).mean((0,1))
    groups=community(pooled)
    layout=coordinates(names,pooled.tolist(),groups.tolist())
    write_rows(NET/"legacy32_layout.csv",[dict(node=n,x=x,y=y,community=int(g)) for n,(x,y),g in zip(names,layout,groups)])
    checks=[];details=[]
    for pair,p in blocks.items():
        a,b=p[:2].mean(0),p[2:].mean(0)
        tops=p.argmax(2);ties=(p==p.amax(2,keepdim=True)).sum(2)>1
        wa,wb=a.argmax(1),b.argmax(1)
        repeated=(wa!=wb)&(tops[0]==tops[1])&(tops[2]==tops[3])&~ties.any(0)
        cue,t1,t2,stable,rep,expected=CASES[pair]
        def check(metric,source,target,obs,exp):
            if isinstance(exp,str) and exp.startswith(">"): ok=obs>float(exp[1:])
            elif isinstance(exp,str): ok=obs==exp
            else: ok=abs(obs-exp)<=.0500001
            checks.append(dict(pair=pair,metric=metric,cue=source,target=target,expected=exp,observed=obs,verified=ok))
            if not ok: raise ValueError(checks[-1])
        check("unchanged","","",int((wa==wb).sum()),stable)
        check("repeated","","",int(repeated.sum()),rep)
        for row in CLOSE[pair].split(";"):
            source,target,*values=row.split()
            i,j=names.index(source),names.index(target)
            for lab,v,exp in zip("AB",(a,b),values):
                check("close_"+lab,source,target,float(100*v[i,j]),exp if exp.startswith(">") else float(exp))
        for target,values in zip((t1,t2),expected):
            i,j=names.index(cue),names.index(target)
            obs=[*p[:,i,j].tolist(),float(b[i,j]-a[i,j])]
            for label,v,exp in zip((*PASSES,"BminusA"),obs,values):
                check(label,cue,target,100*v,exp)
        for row in SWITCHES[pair].split(";"):
            s,ta,pa,tb,pb,r=row.split();i=names.index(s)
            for label,which,v,t,exp in (("A",wa,a,ta,pa),("B",wb,b,tb,pb)):
                check("winner_"+label,s,"",names[which[i]],t)
                check("winner_share_"+label,s,t,float(100*v[i,which[i]]),float(exp))
            check("repeats",s,"","Y" if repeated[i] else "N",r)
        ex={e["history"]:e for e in examples if e["pair"]==pair and e["model"]=="7B" and e["arm"]=="ordinary" and e["anchor"]=="0" and e["panel"]=="primary"}
        assert len(ex)==4 and {e["text"] for e in ex.values()}=={"3"}
        topics=[ex[k]["topic"] for k in ("A1","B1")]
        material=next(m for m in materials if m["topics"]==topics)
        keep=leading_union(a,b,5)
        triptych(FIG/("reference_"+pair),names,layout,groups.tolist(),pooled.sum(0).tolist(),a.tolist(),b.tolist(),(b-a).tolist(),keep.tolist(),topics,cue)
        details.append(dict(pair=pair,cue=cue,targets=[t1,t2],topics=topics,question=ex["A1"]["question"],answer="3",
            excerpts={k:material["versions"][k][1]["content"] for k in PASSES},shares=p[:,names.index(cue),[names.index(t1),names.index(t2)]].tolist(),
            top_ties_per_pass=ties.sum(1).tolist(),mean_ties=[int((x==x.amax(1,keepdim=True)).sum(1).gt(1).sum()) for x in (a,b)],
            dense_edges=int(keep.sum()),full_edges=992,stable=stable,repeated=rep))
    write_rows(OUT/"reference_verification.csv",checks)
    atomic_json(OUT/"reference_cases.json",details)
    atomic_json(OUT/"preflight.json",dict(device=device,archive_commit="64eaee3993918f3013a8b7730bbce7708e77ea4b",inputs={str(p.relative_to(ROOT)):file_hash(p) for p in [OLD/"checksums.sha256",OLD/"network_edges.csv.gz",OLD/"nodes.csv",OLD/"screened_materials.json",OLD/"anchor_examples.csv",ROOT/"plan/Concept_Association_Networks.pdf",ROOT/"plan/Phase_2_Codex_Runbook.md"]},visual_reference_pages=8,checks=len(checks),gephi=shutil.which("gephi"),layout="NetworkX 3.4.2 ForceAtlas2, seed 713209, followed by deterministic label clearance",disk_free_gib=shutil.disk_usage(ROOT).free/2**30))
    print(f"Verified {len(checks)} reference values across four 32-node graphs",flush=True)
