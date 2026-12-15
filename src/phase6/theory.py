"""Weighted nested projections, constructive counterexamples, and leakage fixtures."""

from .graph import *
from .statistics import sign_tail


def basis(x):
    u, s, _ = torch.linalg.svd(x, full_matrices=False)
    cutoff = max(x.shape) * torch.finfo(x.dtype).eps * s.max()
    return u[:, s > cutoff]


def project_mask(values, groups, mask, weight):
    n = len(groups)
    i, j = torch.where(mask)
    k = int(groups.max()) + 1
    src = torch.nn.functional.one_hot(i, n)
    dst = torch.nn.functional.one_hot(j, n)
    block = torch.nn.functional.one_hot(groups[i] * k + groups[j], k * k)
    root = weight[i, j].sqrt()
    x = torch.cat((src, dst), 1).double() * root[:, None]
    z = torch.cat((x, block.double() * root[:, None]), 1)
    a, b = basis(x), basis(z)
    y = values[..., i, j] * root
    first = (y @ a) @ a.T
    both = (y @ b) @ b.T
    return (first, both - first, y - both), [a.shape[1], b.shape[1]]


def parts_complete(d, groups):
    k = int(groups.max()) + 1
    g = torch.nn.functional.one_hot(groups, k).double()
    g = g / g.sum(0).clamp_min(1)
    node = d.mean(-1, keepdim=True) + d.mean(-2, keepdim=True) - d.mean((-2, -1), keepdim=True)
    centered = d - node
    means = g.T @ centered @ g
    block = means[..., groups[:, None], groups[None, :]]
    return node, block, centered - block


def node_agreement(d):
    """Orthogonal grand, centered-source and centered-destination margins per cue on a full square."""
    n = d.shape[-1]
    assert d.shape[1] == 2 and d.shape[-2] == n
    grand = d.mean((-2, -1))
    rows = d.mean(-1) - grand[..., None]
    columns = d.mean(-2) - grand[..., None]
    return {
        "grand": n * grand[:, 0] * grand[:, 1],
        "source": (rows[:, 0] * rows[:, 1]).sum(-1),
        "destination": (columns[:, 0] * columns[:, 1]).sum(-1),
    }


def run(args, device):
    g = generator(11)
    n = 12
    v = torch.randn(128, 2, n, n, device=GPU, dtype=torch.double, generator=g)
    group = torch.arange(n, device=GPU) % 3
    mask = torch.rand(n, n, device=GPU, generator=g) > 0.3
    mask.fill_diagonal_(False)
    mask[0] = False
    w = torch.rand(n, n, device=GPU, generator=g, dtype=torch.double) + 0.05
    parts, ranks = project_mask(v, group, mask, w)
    observed = (v[:, 0] * v[:, 1] * w * mask).sum((-2, -1))
    approx = sum((x[:, 0] * x[:, 1]).sum(-1) for x in parts)
    err = float((approx - observed).abs().max())
    full = torch.ones_like(mask)
    ortho, _ = project_mask(v, group, full, torch.ones_like(w))
    simple = parts_complete(v, group)
    analytical = float(
        torch.stack([(x - y.flatten(-2)).abs().max() for x, y in zip(ortho, simple)]).max()
    )
    detailed = node_agreement(v)
    node_error = float(
        (sum(detailed.values()) - (simple[0][:, 0] * simple[0][:, 1]).sum((-2, -1)) / n).abs().max()
    )
    pure_destination = v.mean(-2, keepdim=True).expand_as(v)
    column_only = node_agreement(pure_destination)
    assert node_error < 1e-12 and column_only["source"].abs().max() < 1e-20

    additive = v.mean(-1, keepdim=True) + v.mean(-2, keepdim=True)
    _, middle, remain = parts_complete(additive, group)
    assert (
        err < 1e-11
        and analytical < 1e-11
        and max(float(middle.abs().max()), float(remain.abs().max())) < 1e-12
    )
    a = torch.rand(n, n, device=GPU, dtype=torch.double, generator=g) + 0.005
    nulls, null_info = balanced_nulls(a, 5)
    part = partitions(n)
    s, t = part[0]
    out = weights("out", {"a": a}, part[0])
    reverse = weights("in", {"a": a}, part[0])
    assert torch.allclose(out, normalized(a[t][:, s])) and not torch.allclose(out, reverse)
    x = v[:, 0, s]
    y = v[:, 1, t]
    dot = ((out @ x) * y).sum((-2, -1))
    expanded = torch.einsum("ij,fjk,fik->f", out, x, y)
    assert torch.allclose(dot, expanded, atol=1e-12)
    d = v[:32, 0]
    d2 = d.clone()
    d2[:, t] = float("nan")
    assert torch.equal(out @ d[:, s], out @ d2[:, s])
    null = a.new_ones(n, n)
    uniform = weights("out", {"a": null}, part[0])
    assert torch.allclose(uniform @ x, x.mean(1, keepdim=True).expand_as(y))
    individual = torch.eye(n, device=GPU, dtype=torch.double)
    assert torch.equal(individual @ d, d)
    perturb = 0.0001 * v[:32, 1, s]
    ex = 0.0001 * v[:32, 0, t]
    change = (((out @ (x[:32] + perturb)) * (y[:32] + ex)).sum((-2, -1)) - dot[:32]).abs()
    norm = lambda z: torch.linalg.vector_norm(z, dim=(-2, -1))
    limit = torch.linalg.matrix_norm(out, ord=2) * (
        norm(perturb) * norm(y[:32]) + norm(x[:32]) * norm(ex) + norm(perturb) * norm(ex)
    )
    assert (change <= limit + 1e-14).all()
    difference = tensor([1, 0.5, -1, 0])
    p = sign_tail(difference)["p"]
    brute = torch.cartesian_prod(*([tensor([-1.0, 1.0])] * 3))
    assert (
        abs(p - float(((brute @ difference[:3].abs()) >= difference.sum()).double().mean())) < 1e-14
    )
    # Bound unmeasured completions without assigning a concept label to a tail.
    hidden = torch.rand(32, 4, n, 9, device=GPU, dtype=torch.double, generator=g)
    masses = torch.rand(32, 4, n, device=GPU, dtype=torch.double, generator=g)
    hidden = hidden / hidden.sum(-1, keepdim=True) * masses[..., None]
    dx = hidden[:, 0, s].sqrt() - hidden[:, 1, s].sqrt()
    dy = hidden[:, 2, t].sqrt() - hidden[:, 3, t].sqrt()
    missing = ((out @ dx) * dy).sum((-2, -1)).abs()
    cap = (
        (out @ (masses[:, 0, s] + masses[:, 1, s]).sqrt()[..., None]).squeeze(-1)
        * (masses[:, 2, t] + masses[:, 3, t]).sqrt()
    ).sum(1)
    assert (missing <= cap + 1e-12).all()
    small = tensor([[0.0, 2.0, 0.0], [2.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    U = tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    beta = tensor([0.4, -0.6])
    known = tensor([0, 2], torch.long)
    bad = tensor([0, 1], torch.long)
    assert torch.allclose(U @ torch.linalg.lstsq(U[known], (U @ beta)[known]).solution, U @ beta)
    assert torch.equal((U @ beta)[bad], (U @ (beta + tensor([0.0, 1.0])))[bad])
    ss = tensor([0, 2], torch.long)
    tt = tensor([1], torch.long)
    harmonic = weights("harmonic", {"a": small}, (ss, tt))
    assert torch.allclose(harmonic, tensor([[2.0, 1.0]]) / (3 + 0.05 * small.sum(1).mean()))
    fixture_ref = {"a": small, "cov": eye(3), "cross_cov": torch.zeros_like(small)}
    directed_prior = weights("out", fixture_ref, (ss, tt))
    learned = weights("graph_ridge", fixture_ref, (ss, tt))
    assert torch.allclose(learned, directed_prior * (0.1 / 1.1))
    assert torch.equal(weights("crossridge", fixture_ref, (ss, tt)), torch.zeros_like(learned))
    partial = weights("harmonic", {"a": small}, (ss[:1], ss[1:]))
    ridge = 0.05 * small.sum(1).mean()
    assert torch.allclose(partial, 2 / ((3 + ridge) * (1 + ridge) - 1))
    from .network_stats import roles

    probe = tensor([[0.02, 0.8, 0.01], [0.02, 0.03, 0.7], [0.01, 0.03, 0.04]])
    geodesic = roles(probe, tensor([0, 0, 1], torch.long))["betweenness"]
    assert torch.allclose(geodesic, tensor([0.0, 0.5, 0.0]))
    keep = torch.arange(len(s), device=GPU) % 2 == 0
    dropped = ((out[:, ~keep] @ x[:, ~keep]) * y).sum((-2, -1))
    subset = ((out[:, keep] @ x[:, keep]) * y).sum((-2, -1))
    assert torch.allclose(subset + dropped, dot, atol=1e-12)
    put(
        OUT / "theory.json",
        dict(
            device=device["device_id"],
            random_fixtures=len(v),
            masked_ranks=ranks,
            masked_projection_error=err,
            complete_projection_error=analytical,
            additive_submargin_error=node_error,
            max_triple_identity_error=float((dot - expanded).abs().max()),
            missing_completion_bounds=len(missing),
            harmonic_closed_form=True,
            supervised_graph_prior_closed_form=True,
            unknown_intermediate_closed_form=True,
            geodesic_betweenness=geodesic.tolist(),
            rank_deficiency_example=True,
            deleted_triple_identity=True,
            sign_fixture=p,
            unchanged_observer_after_poisoning_targets=True,
            uniform_graph_is_mean=True,
            stability_fixtures=len(change),
            null_fixture=null_info,
        ),
    )
