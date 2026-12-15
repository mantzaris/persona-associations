"""Exploratory descriptive summaries for network and support diagrams."""
from .inference import full_cohort
from .geometry import overlap
from .networks import wordpair
from .common import *


def support_panel(m, phase):
    if phase == "fresh":
        ids, p = full_cohort(m, "core")
        roster = {f["id"]: f for f in read(DATA / "families.json")}
        fs = [roster[k] for k in ids]
    else:
        families, p, ok = archive(m, 7)
        fs = [f for f, good in zip(families, ok.tolist()) if good]
        p = p[ok]
    changes = contrast(p).flatten(2)
    best = changes.abs().topk(32, dim=-1).indices
    domains = sorted({tuple(f["domains"]) for f in fs})
    labels = tensor([domains.index(tuple(f["domains"])) for f in fs], torch.long)
    # Each index represents one independent family. Average its candidate comparisons first.
    within, outside = [], []
    for h in range(len(fs)):
        others = arange(len(fs))
        for result, mask in ((within, labels == labels[h]), (outside, labels != labels[h])):
            j = others[mask & (others != h)]
            if len(j):
                result.append(overlap(best[h:h+1, 0].expand(len(j), -1), best[j, 1]).mean())
    ids = load_arrays(OUT / "selectors" / (m + ".npz"))["reproducible"][:12]
    freq = (best[:,:,:,None] == ids).any(2).double()
    domain_counts = []
    for k, domain in enumerate(domains):
        idx = labels == k
        domain_counts.append(dict(domains=list(domain), n=int(idx.sum()), frequencies=freq[idx].mean((0,1)).tolist()))
    return dict(labels=[wordpair(int(i)) for i in ids], overall=freq.mean((0,1)).tolist(),
                domain_counts=domain_counts, within_domain=dict(families=len(within), mean=float(torch.stack(within).mean()) if within else None),
                outside_domain=dict(families=len(outside), mean=float(torch.stack(outside).mean()) if outside else None))


def organization(m):
    b = load_arrays(OUT / "coupling" / (m + ".npz"))
    c, static = b["groups"], b["static"]
    n_static = int(refs(m)["comm"].max()) + 1
    size = torch.bincount(static, minlength=n_static*n_static)
    top = size.argsort(descending=True, stable=True)[:10]
    cells = torch.cat([static[:,None] == top[None,:], (~torch.isin(static, top))[:,None]], 1).double()
    mix = onehot(c, 8).T @ cells
    assert int(mix.sum()) == len(c)
    core = b["strength"].argsort(descending=True, stable=True)[:32]
    i, j = b["edges"]
    order = torch.isin(i,core).long() + torch.isin(j,core).long()
    w = b["weight"]
    histogram = []
    for k in (2,1,0):
        bit = order == k
        histogram.append(dict(core_endpoints=k, edges=int(bit.sum()), absolute_weight=float(w[bit].abs().sum()),
            shared_word=int((bit & ~b["disjoint"]).sum()), positive=int((bit & (w > 0)).sum())))
    return dict(static_labels=[f"{int(k)//n_static+1} → {int(k)%n_static+1}" for k in top]+["Other"],
                counts=mix.long().tolist(), core_ids=b["nodes"][core].tolist(),
                core_names=[wordpair(int(k)) for k in b["nodes"][core[:10]]], display_strata=histogram,
                core_weight_share=float(w[order>0].abs().sum()/w.abs().sum()))


def run(args, device):
    phase, = args
    values = {m: dict(support=support_panel(m, phase), organization=organization(m)) for m in MODELS}
    put(OUT / ("panel_details_" + phase + ".json"), dict(device=device, models=values,
        definition="Descriptive whole-family support and discovery graph summaries. Top-32 membership is measured in absolute root-probability change. Word role-pair labels denote the communities of cue and response in the neutral reference."))
