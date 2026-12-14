"""Exploratory cross-check of cross-architecture geometry against the registered schedule null."""

from .common import *
from .cohort import Family
from .decoding import unit
from .design import CFG
from .inference import geometry


def run(args, device):
    families = read(DATA / "families.json")[16:]
    directions = {key: ([], []) for key in ("qwen-to-phi", "phi-to-qwen")}
    margins = []
    ids = []
    for f in families:
        q, p = [Family(m, f) for m in ("qwen", "phi")]
        for key, ref, query in (("qwen-to-phi", q, p), ("phi-to-qwen", p, q)):
            if ref.eligible(rs=(0,)) and query.eligible(rs=(1,)):
                ref_shape = upper(rdm(ref.get(rs=(0,))[0]))
                query_shape = upper(rdm(query.get(rs=(1,))[0]))
                directions[key][0].append(torch.stack((ref_shape, query_shape)))
                directions[key][1].append(f)
        if q.eligible() and p.eligible():
            margins.append(
                torch.stack([decomposition(g.get()[:, :2]).sum() for g in (q, p)])
            )
            ids.append(f["id"])
    x = torch.stack(margins)
    draws = torch.randint(
        len(x), (CFG["bootstrap"], len(x)), device=GPU, generator=rng(1982)
    )
    samples = x[draws].transpose(1, 2)
    a, b = unit(samples).unbind(1)
    ci = (a * b).sum(-1).quantile(tensor([0.025, 0.975]))
    output = {
        route: geometry(torch.stack(z), fs) for route, (z, fs) in directions.items()
    }
    put(
        OUT / "architecture_geometry.json",
        dict(
            status="Exploratory cross-check added after the confirmatory freeze during acquisition. Same schedule/domain stratification as H2; no additional confirmatory decision.",
            margin_correlation=dict(
                n=len(x),
                estimate=float(corr(x[:, 0], x[:, 1])),
                lo=float(ci[0]),
                hi=float(ci[1]),
                ids=ids,
            ),
            transfer=output,
        ),
    )
