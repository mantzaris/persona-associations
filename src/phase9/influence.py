"""Post-confirmatory description of matched-group influence on two registered means."""
from .common import OUT, load_arrays, put, tensor


def group_summary(values):
    values = values.double().reshape(-1)
    count = len(values)
    assert count > 1
    total = values.sum()
    leave_one_out = (total - values) / (count - 1)
    absolute = values.abs()
    quantiles = values.quantile(tensor([.25,.5,.75])).tolist()
    return {
        "groups": count,
        "mean": float(values.mean()),
        "quartiles": quantiles,
        "positive": int((values>1e-12).sum()),
        "negative": int((values< -1e-12).sum()),
        "within_1e-12_of_zero": int((absolute<=1e-12).sum()),
        "leave_one_group_mean_range": [float(leave_one_out.min()),float(leave_one_out.max())],
        "largest_share_absolute_group_scores": float(absolute.max()/absolute.sum().clamp_min(1e-60)),
    }


def run(args,device):
    assert not args
    cohorts={}
    for phase in (7,8,9):
        cohorts[phase]={}
        for model in ("qwen","phi"):
            primary=load_arrays(OUT/"scores"/f"{phase}_{model}.npz")["sparse_order_delta"]
            template=load_arrays(OUT/"template_scores"/f"{phase}_{model}_joint.npz")["block"]
            cohorts[phase][model] = {
                "source_substitution": group_summary(primary),
                "adjusted_four_word": group_summary(template),
            }
    put(OUT/"group_influence.json",{
        "device": device, "cohorts": cohorts,
        "status": "Exploratory description added after the independent primary and secondary decisions were computed.",
        "method": "Delete each intact matched group once, retaining the originally scored outcomes and their units. The resulting range describes influence on a mean. It is not an uncertainty interval or an additional hypothesis test. Counts use an absolute tolerance of 1e-12 solely to identify zero group scores.",
    })
