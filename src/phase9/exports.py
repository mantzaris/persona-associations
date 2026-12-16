"""Gephi exchange with shared coordinates, training-only display selection and signed weights."""
import csv
import gzip
from unittest.mock import patch
from phase8 import networks as v8
from phase8.common import V6
from .cohort import *
from phase8.template_generalization import coordinates4
from phase8.coupling import edges

def run(args,device):
    folder=OUT/"networks";folder.mkdir(parents=True,exist_ok=True)
    with gzip.open(V8/"networks/shared_association_layout.csv.gz","rt") as stream:
        layout={int(r["id"]):(float(r["x"]),float(r["y"])) for r in csv.DictReader(stream)}
    words=read_rows(V6/"networks/layout.csv");wp=tensor([[float(v["x"]),float(v["y"])] for v in words])*395
    indices=[]
    with patch.object(v8,"FOLDER",folder):
        for m in MODELS:
            bb=load_arrays(OUT/"network_matrices"/f"9_{m}.npz");old=load_arrays(V8/"coupling"/(m+".npz"))
            nodes=bb["nodes"];pos=tensor([layout[i] for i in nodes.tolist()]);strength=old["strength"]
            chosen=v8.visible(pos,strength.argsort(descending=True),15,145)
            def higher(k):
                return [dict(id=int(e),label=v8.wordpair(int(e)),community=int(old["groups"][j]),influence=float(strength[j]),
                     x=float(pos[j,0]),y=float(pos[j,1]),size=float(3+8*(strength[j]/strength.max()).sqrt()),visible_label=int(j in chosen))
                      for j,e in enumerate(nodes[:k])]
            ref=refs(m);com=ref["comm"].long();ss=bb["ordinary"].sum(0)
            wordnodes=[dict(id=j,label=w,community=int(com[j]),influence=float(ss[j]),x=float(wp[j,0]),y=float(wp[j,1]),
                     size=float(5+4*ss[j].sqrt()),visible_label=1) for j,w in enumerate(WORDS)]
            def save(name,nd,ii,jj,v,w,directed,preview=False,shared=None):
                n=len(nd);ixlist=ii.tolist();jxlist=jj.tolist();A=v.tolist();B=w.tolist()
                if shared is None:shared=[i==j for i,j in zip(ixlist,jxlist)]
                else:shared=shared.tolist()
                links=[dict(source=nd[i]["id"],target=nd[j]["id"],signed_value=float(a),held_value=float(b),
                       shared_word=int(h),stability=float(a*b>0)) for i,j,a,b,h in zip(ixlist,jxlist,A,B,shared)]
                indices.append(v8.export(m+"_"+name,nd,links,directed,preview))
            i,j=torch.triu_indices(len(nodes),len(nodes),1,device=GPU)
            strict_i,strict_j=coordinates4(nodes)
            for name in ("within_covariance","cross_wording","global_adjusted","collective_residual","partial","four_words"):
                key="cross_wording" if name=="four_words" else name
                a,h=bb[key+"_train"],bb[key+"_held"];nd=higher(len(a))
                if name=="four_words":u,v=strict_i,strict_j
                else:u,v,_=edges(nodes[:len(a)],None)
                # The three comparable full-network layers display identical candidate edges.
                if name in ("cross_wording","global_adjusted","collective_residual"):
                    baseline=bb["cross_wording_train"];jj=baseline[u,v].abs().argsort(descending=True,stable=True)[:900]
                else:jj=a[u,v].abs().argsort(descending=True,stable=True)[:min(900,len(u))]
                u,v=u[jj],v[jj];n1,n2=nodes[u],nodes[v]
                share=(n1//64==n2//64)|(n1//64==n2%64)|(n1%64==n2//64)|(n1%64==n2%64)
                save(name,nd,u,v,a[u,v],h[u,v],False,name=="cross_wording",share)
            ii,jj=arange(4096)//64,arange(4096)%64
            for name,a,h in (("ordinary",bb["ordinary"],bb["ordinary_held"]),("perturbation",bb["representative_perturbation"],bb["mean_perturbation"])):
                pick_=a.flatten().abs().argsort(descending=True,stable=True)[:220];u,v=ii[pick_],jj[pick_]
                save(name,wordnodes,u,v,a[u,v],h[u,v],True)
            book=load_arrays(OUT/"modes"/(m+".npz"));fs,p=full(m,9);z=contrast(p).flatten(2)-book["mean"]
            for k in range(4):
                a=book["repro"][k];amp=z@a;h=(amp[:,:,None]*z).mean((0,1))/amp.square().mean().clamp_min(1e-30)
                ids=a.abs().argsort(descending=True,stable=True)[:160]
                save("mode_"+str(k+1),wordnodes,ii[ids],jj[ids],a[ids],h[ids],True)
    put(folder/"index.json",indices)
    put(folder/"display.json",dict(device=device,node_layout="Coordinates inherited from the joint Phase 8 association layout and the Phase 6 word map.",
        edge_selection="900 discovery-ranked links for higher-order layers, including the same 900 raw discovery links in the cross-wording, global and collective-residual maps. The independent held_value drives the colored panels. Full matrices determine all statistics.",
        sign="The GEXF weight holds absolute discovery magnitude. signed_value preserves its sign. held_value stores the independent weight. stability indicates sign agreement, not a bootstrap probability. Mode validation weights regress the held perturbation onto its measured mode amplitude."))