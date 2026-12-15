"""Numerical release summaries and additional preplanned experimental diagnostics."""
from .common import *


def rows(name):
    return read_rows(OUT/"tables"/(name+".csv"))


def paired_probe_fraction(m):
    from .inference import full_cohort
    ids,p=full_cohort(m,"core");d=contrast(p).flatten(2)
    idx=load_arrays(OUT/"selectors"/(m+".npz"))["reproducible"]
    full=orient(cos(d[:,0],d[:,1]))
    out=[]
    for k in (4,8,16,32,64,128,256):
        reduced=orient(cos(d[:,0,idx[:k]],d[:,1,idx[:k]]))
        den=(full.mean()-.5)
        both=torch.randint(len(d),(4096,len(d)),generator=rng(897),device=GPU)
        n=full[both].mean(1)-.5;v=reduced[both].mean(1)-.5;good=n.abs()>1e-9
        boot=v[good]/n[good];ci=boot.quantile(tensor([.025,.975]))
        out.append(dict(k=k,n=len(d),accuracy=float(reduced.mean()),excess_retained=float((reduced.mean()-.5)/den) if den.abs()>1e-9 else None,
            ratio_lo=float(ci[0]),ratio_hi=float(ci[1]),bootstrap_defined=int(good.sum()),full_accuracy=float(full.mean()),
            physical_cues=int((idx[:k]//64).unique().numel())))
    return out


def run(args,device):
    z=read(OUT/"primary.json");mapping={}
    for m in MODELS:
        allrows=[r for r in rows("primary_families") if r["model"]==m]
        def stats(field):
            return tensor([float(r[field]) for r in allrows])
        gv=load_arrays(OUT/"operators"/(m+".npz"))
        g={k:v for k,v in gv.items() if k.startswith("graph_")}
        table1=[r for r in rows("competitors_fresh") if r["model"]==m]
        sparse=next(r for r in table1 if r["method"]=="signed_matching_graph")
        ridge=next(r for r in table1 if r["method"]=="unrestricted_ridge")
        graph_bytes=int(sparse["serialized_array_payload_bytes"]);ridge_bytes=int(ridge["serialized_array_payload_bytes"])
        neutral=refs(m)["a"].flatten()
        # Empirical probability/co-variation across all actual matched histories under the two prompts.
        self_rows=[r for r in rows("self_trajectories") if r["model"]==m]
        trained=read(OUT/"coupling.json")["models"][m]
        raw=read(OUT/"aggregate.json")["models"][m]
        info=read(OUT/"diagnostics_fresh.json")["lexical"][m]
        cc=read(OUT/"examples_fresh.json")["cases"]
        coverage=read(OUT/"evidence_fresh.json")["models"][m]["integrity"]
        mapping[m]=dict(probe_fractions=paired_probe_fraction(m),graph_bytes=graph_bytes,ridge_bytes=ridge_bytes,
            compression_ratio=float(tensor(ridge_bytes)/graph_bytes),retrieval_directions_bytes=sum(v.numel()*v.element_size() for k,v in g.items() if k.endswith("mean_x") or k.endswith("mean_y")),
            graph_payload_bytes_with_retrieval=graph_bytes+sum(v.numel()*v.element_size() for k,v in g.items() if k.endswith("mean_x") or k.endswith("mean_y")),
            sparse_prompt_count=int(sparse["source_cues"]),core_calls=coverage["core"]["association_backbone_calls"],
            core_cues=coverage["core"]["logical_cue_prompts"],subject_conservation=coverage["core"]["max_conservation"],
            quality=read(OUT/"quality"/(m+".json"))["rates"])
    put(OUT/"synthesis.json",dict(device=device,models=mapping))
