"""Community flow at three scales and the stability of bridges and neighborhoods."""

from .graph import *
from .network_stats import roles, correlation, cosine_rows, block_mean, flow
from .robustness import reduced
from .statistics import estimate
from .theory import parts_complete


def participation(a, groups):
    n = a.shape[-1]
    nonself = a * (1 - eye(n))
    h = torch.nn.functional.one_hot(groups, int(groups.max()) + 1).double()
    return (
        1
        - (
            (
                normalized(nonself @ h).square()
                + normalized(nonself.transpose(-2, -1) @ h).square()
            ).sum(-1)
        )
        / 2
    )


def flow_change(p, g):
    absflow = flow(p, g)
    relative = absflow / absflow.sum(-1, keepdim=True).clamp_min(1e-30)
    per_pair = block_mean(p, g)
    return {
        k: v[:, :, 0] - v[:, :, 1]
        for k, v in (
            ("total", absflow),
            ("edge_mean", per_pair),
            ("fraction_of_named_source_flow", relative),
        )
    }


def dimension_adjustment(delta, groups):
    """Compare total agreement with agreement per degree of freedom on the complete square."""
    n = len(groups)
    k = int(groups.max()) + 1
    node = torch.arange(n, device=GPU)
    source, destination = torch.cartesian_prod(node, node).T
    design = torch.cat(
        [torch.nn.functional.one_hot(x, n) for x in (source, destination)], 1
    ).double()
    blocks = torch.nn.functional.one_hot(groups[source] * k + groups[destination], k**2).double()
    rank_node = int(torch.linalg.matrix_rank(design))
    rank_both = int(torch.linalg.matrix_rank(torch.cat((design, blocks), 1)))
    ranks = dict(node=rank_node, community=rank_both - rank_node, edge=n * n - rank_both)
    assert ranks["node"] == 2 * n - 1 and ranks["community"] == (k - 1) ** 2
    scores = {}
    for (name, rank), component in zip(ranks.items(), parts_complete(delta, groups)):
        if rank:
            scores[name] = (component[:, 0] * component[:, 1]).sum((-2, -1)) / (n * rank)
    # Each canonical edge occurs once, with the second writer's amplitude twice the first.
    # Their uncentered cross moment is I/8, so a rank-r projector has mean agreement r/8.
    basis = eye(16).reshape(16, 4, 4)
    pair = torch.stack((basis, 2 * basis), 1)
    reference = tensor([0, 0, 1, 1], torch.long)
    mean_terms = torch.stack(
        [(part[:, 0] * part[:, 1]).sum((-2, -1)).mean() for part in parts_complete(pair, reference)]
    )
    expected = tensor([7, 1, 8]) / 8
    trace_error = float((mean_terms - expected).abs().max())
    assert trace_error < 1e-12
    return dict(
        ranks=ranks,
        isotropic_fixture=dict(
            expected=expected.tolist(), observed=mean_terms.tolist(), max_error=trace_error
        ),
        signed_margin_per_dimension={name: estimate(score) for name, score in scores.items()},
        edge_minus_other_per_dimension={
            name: estimate(scores["edge"] - scores[name])
            for name in ("node", "community")
            if name in scores and "edge" in scores
        },
        scope="Exploratory dimension adjustment on the equally weighted full square including self-loops. Resampling is over families.",
    )


def analyze(m):
    fs, p, ok = load_cohort(m, "evaluation")
    ref = load_arrays(OUT / "calibration" / (m + ".npz"))
    fit = read(OUT / "calibration" / (m + ".json"))
    a = ref["a"]
    groups = ref["comm"]
    n = len(a)
    p = p[ok, ..., :n].reshape(-1, 2, 2, n, n)
    role = roles(a, groups)
    base_strength = role["in_strength"] + role["out_strength"]
    ordering = base_strength.argsort()
    core = ordering[-n // 4 :]
    periph = ordering[: n // 4]
    parts = ref["parts"]
    delta = p[:, :, 0] - p[:, :, 1]
    h0 = participation(a, groups)
    hp = participation(p, groups)
    candidates = {}
    memberships = []
    for neutral in ref["neutrals"]:
        for method in ("directed", "symmetric"):
            for seed in (71, 315, 833):
                c = communities(neutral, 8, method, seed)
                memberships.append((c[:, None] == c[None, :]).double())
    consensus = communities(torch.stack(memberships).mean(0), 8, "symmetric", 315)
    actual = flow_change(p, groups)
    for k, v in actual.items():
        candidates[k] = estimate(cosine_rows(v[:, 0], v[:, 1]))
    within = groups[:, None] == groups[None, :]
    qty = {}
    for name, mask in (("within", within), ("between", ~within)):
        prob = p[..., mask]
        q = delta[..., mask]
        qty[name] = dict(
            mean_probability=estimate(prob.mean((1, 2, 3))),
            mean_absolute_change=estimate(q.abs().mean((1, 2))),
            rewrite_cos=estimate((unit(q[:, 0]) * unit(q[:, 1])).sum(-1)),
        )
    # Neutral graph top-five is used only for neighborhood overlap diagnostics.
    top = 5

    def support(mat):
        w = mat * (1 - eye(n))
        return torch.zeros_like(w, dtype=torch.bool).scatter_(-1, w.topk(top, -1).indices, True)

    supp = support(p)
    inter = (supp[:, :, 0] & supp[:, :, 1]).sum(-1)
    union = (supp[:, :, 0] | supp[:, :, 1]).sum(-1)
    overlap = estimate((inter / union).mean((1, 2)))
    stability = read(OUT / "structure.json")[m]["partition_stability"]
    aris = tensor([rec["ari"] for rec in stability])
    result = dict(
        resolution_seed_slice_ari_quantiles=aris.quantile(tensor([0, 0.25, 0.5, 0.75, 1])).tolist(),
        neutral_consensus_ari=float(adjusted_rand(consensus, groups)),
        flow_agreement=candidates,
        flow_weights=qty,
        top5_neighborhood_jaccard=overlap,
        concentration=estimate((p.square().sum(-1) + (1 - p.sum(-1)).square()).mean((1, 2, 3))),
        participation_displacement=estimate((hp[:, :, 0] - hp[:, :, 1]).abs().mean((1, 2))),
        neutral_role_persistence=estimate(correlation(hp, h0).mean((1, 2))),
        core_perturbation=estimate(delta[:, :, core].abs().mean((1, 2, 3))),
        peripheral_perturbation=estimate(delta[:, :, periph].abs().mean((1, 2, 3))),
    )
    D = p[:, :, 0].sqrt() - p[:, :, 1].sqrt()
    result["dimension_adjustment"] = dimension_adjustment(D, groups)
    key = fit["choices"]["graph"]
    mode = key.split(".")[1]
    eps = fit["floors"][key]
    sg, tg = gains(a, parts, mode)
    src = D[:, :, parts[:, 0]]
    target = D.flip(1)[:, :, parts[:, 1]]
    labels = {
        "genuine": groups,
        "neutral_consensus": consensus,
        "semantic": cluster(ref["emb"], 8, 81),
        "random_graph": communities(ref["nulls"][0], 8, "directed", 315),
    }
    generator0 = generator(472)
    random = []
    matched = []
    quartiles = ordering.chunk(4)
    for _ in range(24):
        random.append(groups[torch.randperm(n, device=GPU, generator=generator0)])
        lab = groups.clone()
        for ix in quartiles:
            lab[ix] = groups[ix[torch.randperm(len(ix), device=GPU, generator=generator0)]]
        matched.append(lab)
    # Each control makes its own predictions before within-family averaging across randomized partitions.
    predtype = "community." + mode
    tol = fit["floors"][predtype]
    scale = fit["scales"][predtype]
    results = {}
    for name, labs in {
        **{k: [v] for k, v in labels.items()},
        "equal_size": random,
        "strength_matched": matched,
    }.items():
        vals = []
        ms = []
        for lab in labs:
            op = torch.stack([weights("community", ref, part, group=lab) for part in parts])
            pred = source_prediction(src, op, sg, tg) * scale
            z = measurements(pred, target)
            vals.append(accuracy(z["margin"], tol))
            ms.append(z["mse"])
        results[name] = (torch.stack(vals).mean(0), torch.stack(ms).mean(0))
    result["partition_observers"] = {
        k: dict(
            accuracy=estimate(v), mse=estimate(e), genuine_minus=estimate(results["genuine"][0] - v)
        )
        for k, (v, e) in results.items()
    }
    # Post-hoc upper-influence diagnostic, intentionally separate from development-selected deletion.
    contribution = (D[:, 0] * D[:, 1]).sum(-1).abs()
    worst = contribution.argmax(-1)
    full = torch.ones(n, device=GPU, dtype=torch.bool)
    base, _ = reduced(D, ref, parts, key, fit["scales"][key], full)
    rem = torch.zeros_like(base)
    for node in worst.unique().tolist():
        keep = full.clone()
        keep[node] = False
        select = worst == node
        z, _ = reduced(D[select], ref, parts, key, fit["scales"][key], keep)
        rem[select] = z
    result["retrospective_top_contributor"] = dict(
        accuracy=estimate(accuracy(rem, eps)),
        paired_loss=estimate(accuracy(base, eps) - accuracy(rem, eps)),
    )
    dynamics = []
    for i, f in enumerate([x for x in fs if x["index"] < 48]):
        path = OUT / "core" / m / f["id"]
        q = load_arrays(path.with_suffix(".npz"))["p"][..., :n]
        labs = [communities(mat, 8, "directed", 315) for mat in q]
        co = [c[:, None] == c[None, :] for c in labs]
        pair = [
            (one != two).double().sum(-1) / (n - 1) for one, two in ((co[0], co[1]), (co[2], co[3]))
        ]
        v = torch.stack(pair).mean(0)
        dynamics.append(
            dict(
                family=f["id"],
                mean_membership_change=float(v.mean()),
                bridge_vs_membership=float(correlation(h0, v)),
            )
        )
    result["co_membership_flexibility"] = dynamics
    return result


def run(args, device):
    put(OUT / "mesoscale.json", {m: analyze(m) for m in CFG["models"]})
