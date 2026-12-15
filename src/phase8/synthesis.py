"""Release summaries of measurement costs and held-out probe performance."""
from .common import *
from .inference import full_cohort


def paired_probe_fraction(model):
    _, laws = full_cohort(model, "core")
    changes = contrast(laws).flatten(2)
    indices = load_arrays(OUT / "selectors" / (model + ".npz"))["reproducible"]
    full = orient(cos(changes[:, 0], changes[:, 1]))
    draws = torch.randint(len(full), (4096,len(full)), generator=rng(897), device=GPU)
    denominator = full.mean() - .5
    bootstrap_den = full[draws].mean(1) - .5
    valid = bootstrap_den.abs() > 1e-9
    output = []
    for count in (4,8,16,32,64,128,256):
        chosen = indices[:count]
        limited = orient(cos(changes[:,0,chosen], changes[:,1,chosen]))
        estimate = (limited.mean() - .5) / denominator if denominator.abs()>1e-9 else None
        bounds = [None,None]
        if valid.any():
            numerator = limited[draws].mean(1) - .5
            bounds = (numerator[valid]/bootstrap_den[valid]).quantile(tensor([.025,.975])).tolist()
        cues = int((chosen//64).unique().numel())
        output.append(dict(k=count,n=len(full),accuracy=float(limited.mean()),
            excess_retained=float(estimate) if estimate is not None else None,
            ratio_lo=bounds[0],ratio_hi=bounds[1],bootstrap_defined=int(valid.sum()),
            full_accuracy=float(full.mean()),physical_cues=cues,
            projected_logical_prompts=4*cues,projected_packed_calls=4*(1+(cues+1)//2)))
    return output


def run(args, device):
    data = read_rows(OUT / "tables/competitors_fresh.csv")
    evidence = read(OUT / "evidence_fresh.json")["models"]
    models = {}
    for model in MODELS:
        ops = load_arrays(OUT / "operators" / (model + ".npz"))
        counts = {r["method"]:r for r in data if r["model"]==model}
        sparse = counts["signed_matching_graph"]
        graph_bytes = int(sparse["serialized_array_payload_bytes"])
        ridge_bytes = int(counts["unrestricted_ridge"]["serialized_array_payload_bytes"])
        directions_bytes = sum(ops[key].numel()*ops[key].element_size() for key in ("graph_mean_x","graph_mean_y"))
        coverage = evidence[model]["integrity"]["core"]
        models[model] = dict(probe_fractions=paired_probe_fraction(model),graph_bytes=graph_bytes,ridge_bytes=ridge_bytes,
            compression_ratio=float(tensor(ridge_bytes)/graph_bytes),retrieval_directions_bytes=directions_bytes,
            graph_payload_bytes_with_retrieval=graph_bytes+directions_bytes,sparse_prompt_count=int(sparse["source_cues"]),
            core_calls=coverage["association_backbone_calls"],core_cues=coverage["logical_cue_prompts"],
            subject_conservation=coverage["max_conservation"],quality=read(OUT/"quality"/(model+".json"))["rates"])
    put(OUT/"synthesis.json",dict(device=device,models=models))
