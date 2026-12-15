"""Disentangle probability transform, fitted roles and coordinate weighting in the selected N133 example."""

from .common import MODELS, OUT, V6, contrast, load_arrays, onehot, put, rows_csv, summary, tensor, torch
from .compression import cos
from phase6.graph import load_cohort
from persona_associations.io import read_rows


def agreement(d):
    return cos(d[:, 0].flatten(1), d[:, 1].flatten(1))


def model(m):
    families, laws, eligible = load_cohort(m, "evaluation")
    index = next(i for i, f in enumerate(families) if f["id"] == "N133")
    assert eligible[index]
    comparison = eligible.clone()
    comparison[index] = False
    ref = load_arrays(V6 / "calibration" / (m + ".npz"))
    pop = load_arrays(OUT / "population" / (m + ".npz"))
    c = ref["comm"]
    previous = onehot(c, int(c.max()) + 1)
    roles = {
        "phase6_communities": (previous, previous),
        "phase7_directed_roles": (pop["co_dc_8_u"], pop["co_dc_8_v"]),
    }
    rows = []
    for transform in ("absolute", "square_root"):
        d = contrast(laws, sqrt=transform == "square_root")
        edge = agreement(d)
        scores = [("word_edges", "full", edge)]
        for basis, (u, v) in roles.items():
            for weight, exponent in (("equal_block_means", 1.0), ("edge_weighted_projection", 0.5)):
                source = u / u.sum(0).clamp_min(1).pow(exponent)
                target = v / v.sum(0).clamp_min(1).pow(exponent)
                scores.append((basis, weight, agreement(source.T @ d @ target)))
        for basis, weighting, score in scores:
            gain = score - edge
            others = gain[comparison]
            rows.append(dict(
                model=m, transform=transform, assignment=basis, weighting=weighting,
                case_cosine=float(score[index]), case_gain_over_edges=float(gain[index]),
                other_families=int(comparison.sum()),
                other_mean_cosine=summary(score[comparison], 663),
                other_paired_gain=summary(others, 664),
                other_fraction_exceeding_edges=summary((others > 0).double(), 665),
                other_gains_greater_than_case=int((others > gain[index] + 1e-12).sum()),
            ))
    legacy = next(r for r in read_rows(V6 / "tables" / (m + "_structure.csv")) if r["family"] == "N133")
    raw = next(r for r in rows if (r["transform"], r["assignment"]) == ("absolute", "word_edges"))
    blocks = next(r for r in rows if (r["transform"], r["assignment"], r["weighting"])
                  == ("absolute", "phase6_communities", "equal_block_means"))
    old = tensor([float(legacy["edge_cos"]), float(legacy["community_cos"])])
    new = tensor([raw["case_cosine"], blocks["case_cosine"]])
    assert torch.allclose(old, new, atol=2e-12, rtol=0)
    return rows


def run(args, device):
    rows = [r for m in MODELS for r in model(m)]
    put(OUT / "historical_N133.json", dict(
        device=device, family="N133", rows=rows,
        selection="Qwen's largest Phase 6 community-minus-edge cosine in the original evaluation panel. Phi uses the same topic family. All comparisons are retrospective.",
        context="The other-family column uses the original Phase 6 natural evaluation panel, excluding N133. Its rank describes the case selection and supplies no independent test.",
    ))
    rows_csv("historical_N133.csv", rows)
