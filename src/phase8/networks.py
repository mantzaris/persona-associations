"""Gephi interchange, shared layouts and measured examples with additive decision contributions."""
import csv
import gzip
import io
import xml.etree.ElementTree as ET
from phase4.design import original,slots,NEUTRAL
from phase6.networks import NS,VIZ,el
from phase7.networks import COLORS,gzip_bytes
from .inference import *
from .acquire import SUFFIXES
from phase6.common import INSTRUMENT

FOLDER=OUT/"networks"
POS="#217497";NEG="#bd543b"
def wordpair(e):return WORDS[e//64]+" → "+WORDS[e%64]


def colors(node,tag,col):
    q=col.lstrip("#")
    ET.SubElement(node,"{"+VIZ+"}"+tag,{name:str(int(q[j:j+2],16)) for name,j in zip("rgb",(0,2,4))})


def gztable(name,rows):
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader();w.writerows(rows);gzip_bytes(FOLDER/(name+".csv.gz"),buf.getvalue().encode())


def export(name,nodes,edges,directed,preview):
    root=ET.Element("{"+NS+"}gexf",version="1.2")
    graph=el(root,"graph",mode="static",defaultedgetype="directed" if directed else "undirected")
    for tag,cols in (("node",("community","influence","visible_label")),("edge",("signed_value","held_value","shared_word","stability"))):
        attrs=el(graph,"attributes",**{"class":tag})
        for k in cols:el(attrs,"attribute",id=k,title=k,type="double")
    tag=el(graph,"nodes")
    for r in nodes:
        nod=el(tag,"node",id=r["id"],label=r["label"]);vals=el(nod,"attvalues")
        for k in ("community","influence","visible_label"):el(vals,"attvalue",**{"for":k,"value":str(r[k])})
        ET.SubElement(nod,"{"+VIZ+"}position",{"x":str(r["x"]),"y":str(r["y"]),"z":"0"})
        ET.SubElement(nod,"{"+VIZ+"}size",{"value":str(r["size"])})
        colors(nod,"color",COLORS[int(r["community"])%8])
    ee=el(graph,"edges")
    for j,r in enumerate(edges):
        edge=el(ee,"edge",id=j,source=r["source"],target=r["target"],weight=abs(r["signed_value"]))
        vals=el(edge,"attvalues")
        for k in ("signed_value","held_value","shared_word","stability"):el(vals,"attvalue",**{"for":k,"value":str(r[k])})
        colors(edge,"color",("#899da4" if directed else POS if r["signed_value"]>=0 else NEG))
    ET.register_namespace("",NS);ET.register_namespace("viz",VIZ)
    gzip_bytes(FOLDER/(name+".gexf.gz"),ET.tostring(root,encoding="utf-8",xml_declaration=True))
    gztable(name+"_nodes",nodes);gztable(name+"_edges",edges)
    return dict(name=name,nodes=len(nodes),edges=len(edges),directed=directed,preview=preview)


def joint_layout(books):
    ids=torch.cat([v["nodes"] for v in books]).unique(sorted=True)
    n=len(ids);a=eye(n)*0
    for b in books:
        ii,jj=b["edges"];nn=b["nodes"]
        i=torch.searchsorted(ids,nn[ii]);j=torch.searchsorted(ids,nn[jj]);w=b["weight"].abs()
        a[i,j]+=w;a[j,i]+=w
    g=rng(602);coords=torch.randn(n,2,device=GPU,generator=g,dtype=torch.double)
    # Fixed label-aware initial spectral positions with mild deterministic jitter and repulsion.
    degree=a.sum(1).clamp_min(1e-8)
    norm=a*degree.rsqrt()[:,None]*degree.rsqrt()[None,:]
    _,v=torch.linalg.eigh(norm)
    coords=.7*unit(v[:,-3:-1])+.3*coords
    k=(3/n)**.5
    for step in range(140):
        diff=coords[:,None]-coords[None,:];dist=diff.square().sum(-1).clamp_min(1e-7).sqrt()
        forces=(diff*(k*k/dist.square()-a*dist/k)[:,:,None]).sum(1)-.05*coords
        coords+=unit(forces)*forces.norm(dim=1,keepdim=True).clamp_max(.07*(1-step/145))
        coords-=coords.mean(0)
    # Equalize display area across radial ranks so disconnected points do not compress
    # the dense connected core. Angles and common identities are kept across checkpoints.
    radius=coords.norm(dim=1)
    rank=radius.argsort(stable=True).argsort(stable=True).double()
    coords=unit(coords)*(620*((rank+.5)/n).sqrt())[:,None]
    lookup=torch.full((4096,),-1,device=GPU,dtype=torch.long);lookup[ids]=arange(n)
    return ids,coords,lookup


def visible(pos,priority,count,gap):
    chosen=[]
    for i in priority.tolist():
        if not chosen or (pos[chosen]-pos[i]).norm(dim=1).min()>=gap:chosen.append(i)
        if len(chosen)>=count:break
    return set(chosen)


def cases_for(m,phase,pack):
    if phase=="fresh":
        ids,p=full_cohort(m,"core");by={f["id"]:f for f in read(DATA/"families.json")};fs=[by[i] for i in ids]
        fixed=read(OUT/"design.json")["full"][0]
        eligible_ids=set(ids)
        if fixed not in ids:
            extra,_,_=read_measure(m,fixed,"core")
            p=torch.cat((p,extra[None]));ids=ids+[fixed];fs=fs+[by[fixed]]
    else:
        fam,q,ok=archive(m,7);p=q[ok];fs=[f for f,b in zip(fam,ok.tolist()) if b];ids=[f["id"] for f in fs];fixed="U004";eligible_ids=set(ids)
    s,t=pack["s"],pack["t"];g=pick(pack,"graph")
    x,y=matrices(contrast(p),s,t)
    pred=graph_predict(x[:,0],g,len(t));score=cos(pred,y[:,1])
    indices=[("assigned",ids.index(fixed))] if fixed in ids else []
    order=arange(len(ids))[tensor([key in eligible_ids for key in ids],torch.bool)]
    order=order[score[order].argsort()];indices.extend([("typical",int(order[len(order)//2])),("success",int(order[-1])),("reversal",int(order[0]))])
    out=[]
    for kind,j in indices:
        f=fs[j];law=p[j];ix=g["indices"];dest=g["j"]
        each=x[j,0,g["i"]][ix]/g["sx"][ix]*g["weights"][:,None]*g["sy"][None,:]
        spread=each*y[j,1,dest]/(pred[j].norm()*y[j,1].norm()).clamp_min(1e-80)
        assert (spread.sum()-score[j]).abs()<1e-12
        q=spread.abs().argmax();layer=int(q//len(dest));v=int(q%len(dest))
        src=int(s[g["i"][ix[layer,v]]]);tar=int(t[dest[v]])
        def cell(edge):
            a=law[:,edge//64,edge%64];d=a[::2]-a[1::2]
            return dict(index=edge,label=wordpair(edge),probabilities=a.tolist(),signed_probability=d.tolist(),absolute_probability=d.abs().tolist(),
                    root_change=(a[::2].sqrt()-a[1::2].sqrt()).tolist())
        sched=f["bookend"] if phase=="fresh" else f["index"]
        original_turns=[original(f,w) for w in (0,1)]
        seqs=[[ [original_turns[w][i] for i in slots(sched,arm)] for arm in ("AB","BA")] for w in (0,1)]
        shift=SUFFIXES[f["suffix"]] if phase=="fresh" else 3*f["index"]
        anchor=f["anchor"] if phase=="fresh" else f["index"]%2
        out.append(dict(subject=m,phase=phase,selection=kind,family=f["id"],native_eligible=f["id"] in eligible_ids,topics=f["topics"],source_author=f["source"],
            order_cosine=float(score[j]),source=cell(src),target=cell(tar),target_prediction=float(pred[j,dest[v]]),
            standardized_link_weight=float(g["weights"][layer]),effective_link_coefficient=float(g["weights"][layer]*g["sy"][v]/g["sx"][ix[layer,v]]),
            one_link_prediction=float(each[layer,v]),one_link_margin=float(spread[layer,v]),all_links_margin=float(spread.sum()),
            source_wordings=original_turns,ordered_conversations=seqs,suffix=[NEUTRAL[(shift+j)%len(NEUTRAL)] for j in range(8)],
            factual_anchor=INSTRUMENT["anchors"][anchor]))
    return out


def run(args,device):
    phase=args[0];FOLDER.mkdir(parents=True,exist_ok=True)
    books=[load_arrays(OUT/"coupling"/(m+".npz")) for m in MODELS]
    ids,xy,lookup=joint_layout(books)
    gztable("shared_association_layout",[dict(id=int(i),label=wordpair(int(i)),x=float(x),y=float(y)) for i,(x,y) in zip(ids,xy)])
    index=[];cases=[]
    for m,b in zip(MODELS,books):
        pack=load_arrays(OUT/"operators"/(m+".npz"))
        case=cases_for(m,phase,pack);cases+=case
        pos=xy[lookup[b["nodes"]]];strength=b["strength"];size=3+8*(strength/strength.max()).sqrt()
        vis=visible(pos,strength.argsort(descending=True),12,165)
        nodes=[dict(id=int(e),label=wordpair(int(e)),community=int(b["groups"][k]),influence=float(strength[k]),
                    x=float(pos[k,0]),y=float(pos[k,1]),size=float(size[k]),visible_label=int(k in vis)) for k,e in enumerate(b["nodes"])]
        edges=[dict(source=int(b["nodes"][i]),target=int(b["nodes"][j]),signed_value=float(b["weight"][k]),held_value=float(b["historical"][k]),
            shared_word=int(not bool(b["disjoint"][k])),stability=float(b["stability"][k])) for k,(i,j) in enumerate(b["edges"].T)]
        index.append(export(m+"_coupling",nodes,edges,False,True))
        # A sparse readable panel contains a training-chosen induced set; positions are inherited.
        src,dst=b["edges"]
        tops=arange(len(src))[(b["disjoint"])&(b["stability"]>.4)]
        chosen=[];es=[]
        for k in tops.tolist():
            u,v=int(src[k]),int(dst[k])
            if not chosen or u in chosen or v in chosen:
                if u not in chosen or v not in chosen:
                    chosen.extend(a for a in (u,v) if a not in chosen);es.append(k)
            if len(chosen)>=10:break
        ns=[{**nodes[j],"visible_label":1} for j in chosen]
        if es:index.append(export(m+"_coupling_readable",ns,[edges[k] for k in es],False,False))
        first=case[0]["family"]
        path=(OUT if phase=="fresh" else V7)/"core"/m/(first+".npz");p=load_arrays(path)["p"]
        ref=refs(m)["a"][:64,:64];c=refs(m)["comm"].long()
        coords=read_rows(V6/"networks/layout.csv");pos=tensor([[float(v["x"]),float(v["y"])] for v in coords])*395
        ss=ref.sum(0);nodelist=[dict(id=j,label=w,community=int(c[j]),influence=float(ss[j]),x=float(pos[j,0]),y=float(pos[j,1]),size=float(5+4*ss[j].sqrt()),visible_label=1) for j,w in enumerate(WORDS)]
        for name,mat in (("neutral",ref),("AB",p[0]),("BA",p[1])):
            edges=[dict(source=i,target=j,signed_value=float(mat[i,j]),held_value=float(ref[i,j]),shared_word=int(i==j),stability=1.) for i in range(64) for j in range(64)]
            index.append(export(m+"_"+phase+"_"+name,nodelist,edges,True,False))
    put(OUT/("examples_"+phase+".json"),dict(device=device,cases=cases))
    put(FOLDER/("index_"+phase+".json"),index)
