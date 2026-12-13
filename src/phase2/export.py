"""Interchange exports. All edge quantities and display masks arrive from CUDA."""
from pathlib import Path
import gzip
import math
import networkx as nx
import torch
from .common import *
from .drawing import COLORS,coordinates,save,INK
from .network import community,node_metrics,leading_union

def layout(key,names,ref):
    group=community(ref).tolist();xy=coordinates(names,ref.tolist(),group)
    strength,pr,entropy=(v.tolist() for v in node_metrics(ref))
    rows=[dict(id=w,label=w,x=xy[i][0],y=xy[i][1],community=group[i],incoming=strength[i],pagerank=pr[i],entropy_nats=entropy[i])
          for i,w in enumerate(names)]
    write_rows(NET/(key+"_nodes.csv"),rows)
    return rows
def export(key,names,nodes,p,info,r=None,logs=None):
    a,b=p[:2].mean(0),p[2:].mean(0);diff=b-a;keep=leading_union(a,b,5)
    values={**{lab:p[k].tolist() for k,lab in enumerate(PASSES)},"A":a.tolist(),"B":b.tolist(),"B_minus_A":diff.tolist(),
        "agrees_direction":((p[2]-p[0])*(p[3]-p[1])>0).tolist(),"display5":keep.tolist(),"display10":leading_union(a,b,10).tolist()}
    if r is not None:values["adjusted_B_minus_A"]=(r[2:].mean(0)-r[:2].mean(0)).tolist()
    if logs is not None:
        for k,lab in enumerate(PASSES):values["logp_"+lab]=logs[k].tolist()
    attrs=dict(model=info["model"],anchor=str(info["anchor"]),case=key,unit="conditional non-self share")
    def edges():
        for i,cue in enumerate(names):
            for j,t in enumerate(names):
                if i!=j:yield dict(source=cue,target=t,**{k:v[i][j] for k,v in values.items()})
    rows=list(edges());dump_gz(NET/(key+"_edges.csv.gz"),rows)
    checks=[]
    for kind in (("complete","difference","display") if len(names)<=32 else ("complete",)):
        g=nx.DiGraph()
        for node in nodes:
            w=node["id"];h=COLORS[int(node["community"])%len(COLORS)].lstrip("#")
            rgb=[int(h[j:j+2],16) for j in (0,2,4)]
            g.add_node(w,**{k:v for k,v in node.items() if k!="id"},viz=dict(position=dict(x=300*node["x"],y=300*node["y"],z=0.),
                size=4+2*min(3,math.sqrt(node["incoming"])),color=dict(r=rgb[0],g=rgb[1],b=rgb[2],a=1.)))
        for row in rows:
            if kind=="display" and not row["display5"]:continue
            weight=abs(row["B_minus_A"]) if kind=="difference" else row["A"]
            g.add_edge(row["source"],row["target"],weight=weight,**attrs,
                **{k:v for k,v in row.items() if k not in ("source","target")})
        path=NET/(key+"_"+kind+(".gexf.gz" if len(names)>32 else ".gexf"))
        if path.suffix==".gz":
            with path.open("wb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as stream:
                nx.write_gexf(g,stream,prettyprint=False)
        else:
            nx.write_gexf(g,path,prettyprint=False)
        h=nx.read_gexf(path)
        assert h.is_directed() and set(h)==set(g) and h.number_of_edges()==g.number_of_edges()
        assert all(math.isclose(float(h[u][v]["weight"]),v0["weight"],abs_tol=1e-15) and h[u][v]["B_minus_A"]==v0["B_minus_A"] for u,v,v0 in g.edges(data=True))
        checks.append(dict(file=path.name,nodes=len(h),directed_links=h.number_of_edges(),verified_weights=True,encoding="absolute magnitude with signed attribute" if kind=="difference" else "conditional share of A"))
    atomic_json(NET/(key+"_export.json"),dict(**info,checks=checks,labels=list(PASSES),A="mean of A1 and A2",B="mean of B1 and B2",sign="B minus A",complete=len(rows),display=int(keep.sum())))
    return keep

def legacy():
    from .archive import archive_data
    names,blocks=archive_data();pooled=torch.stack(list(blocks.values())).mean((0,1))
    nodes=layout("legacy32",names,pooled);p=blocks["C03"]
    export("C03",names,nodes,p,dict(model="Qwen2.5-7B-Instruct",anchor="triangle / 3",topic_A="limestone porosity",topic_B="cattle brands",source="Phase 1 network_edges.csv.gz, natural complete-word population"))
