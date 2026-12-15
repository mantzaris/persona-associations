"""Independent finite-response draws and one-anonymous-history decoding."""

from .graph import *
from .network_stats import adjusted_rand, block_mean, correlation
from .statistics import estimate


def single_history_costs(labeled, one_query, parts, predict):
    """Receive two labeled references in one wording and exactly one anonymous query."""
    assert labeled.ndim == 4 and labeled.shape[1] == 2 and one_query.ndim == 3
    graph = []
    vector = []
    for c in (0, 1):
        forecast = predict(labeled[:, c, parts[:, 0]].unsqueeze(1)).squeeze(1)
        graph.append((forecast - one_query[:, parts[:, 1]]).square().mean((1, 2, 3)))
        vector.append((labeled[:, c] - one_query).square().mean((1, 2)))
    return torch.stack(graph), torch.stack(vector)


def observed_scores(laws, ref, fit, key, regularize=False):
    n = len(ref["a"])
    parts = ref["parts"]
    method, mode = key.split(".")
    src, tar, _ = boundary(laws, parts)
    sg, tg = gains(ref["a"], parts, mode)
    op = ref["W_" + method]
    scale = fit["scales"][key]
    smooth = (
        torch.stack([normalized(no_self(ref["a"])[s][:, s]) for s, t in parts])
        if regularize
        else None
    )

    def predict(x):
        if smooth is not None:
            x = 0.75 * x + 0.25 * torch.einsum("pij,frpjk->frpik", smooth, x)
        return source_prediction(x, op, sg, tg, method == "marginal") * scale

    paired = accuracy(measurements(predict(src), tar)["margin"], fit["floors"][key])
    # Two labeled references are available, but each target query enters its own independent cost.
    z = laws[..., :n].clamp_min(0).sqrt().reshape(len(laws), 2, 2, n, n) - ref["a"].sqrt()
    single = []
    vector = []
    for r in (0, 1):
        for label in (0, 1):
            gc, vc = single_history_costs(z[:, r], z[:, 1 - r, label], parts, predict)
            single.append(accuracy(gc[1 - label] - gc[label], fit["floors"][key]))
            vector.append(accuracy(vc[1 - label] - vc[label], fit["floors"][key]))
    return paired, torch.stack(single).mean(0), torch.stack(vector).mean(0)


def ranks(x):
    ordered = x.sort(-1).values.contiguous()
    z = x.contiguous()
    return (
        torch.searchsorted(ordered, z) + torch.searchsorted(ordered, z, right=True) - 1
    ).double() / 2


def flow_reliability(law, memberships):
    """Compare signed AB-minus-BA flow changes between independent writers on identical draws."""
    f, _, n, _ = law.shape
    p = law.reshape(f, 2, 2, n, n)
    d = p[:, :, 0] - p[:, :, 1]
    edge = (unit(d[:, 0].flatten(1)) * unit(d[:, 1].flatten(1))).sum(-1)
    flow = torch.einsum("gic,frij,gjk->frgck", memberships, d, memberships)
    cos = (unit(flow[:, 0].flatten(-2)) * unit(flow[:, 1].flatten(-2))).sum(-1)
    return {
        "sampled_edge_cosine": edge,
        "sampled_flow_cosine": cos[:, 0],
        "sampled_flow_minus_edge": cos[:, 0] - edge,
        "sampled_flow_minus_matched": cos[:, 0] - cos[:, 1:].mean(1),
    }


def run_one(model):
    fs, all_laws, eligible = load_cohort(model, "evaluation")
    ref = load_arrays(OUT / "calibration" / (model + ".npz"))
    fit = read(OUT / "calibration" / (model + ".json"))
    graph = fit["choices"]["graph"]
    base = fit["choices"]["baseline"]
    n = len(ref["a"])
    g1, s1, v1 = observed_scores(all_laws[eligible], ref, fit, graph)
    _, non, _ = observed_scores(all_laws[eligible], ref, fit, base)
    direct = dict(
        paired=estimate(g1),
        graph_single=estimate(s1),
        vector_single=estimate(v1),
        non_network_single=estimate(non),
        graph_minus_vector=estimate(s1 - v1),
        graph_minus_non_network=estimate(s1 - non),
    )
    direct["other_single_observers"] = {}
    for typ in ("community", "diffusion", "uniform"):
        rows = [r for r in fit["rows"] if r["key"].split(".")[0] == typ]
        name = sorted(
            rows, key=lambda r: (-r["validation_accuracy"], r["validation_mse"], r["key"])
        )[0]["key"]
        _, sing, _ = observed_scores(all_laws[eligible], ref, fit, name)
        direct["other_single_observers"][name] = dict(
            accuracy=estimate(sing), difference_vs_vector=estimate(sing - v1)
        )
    mask = eligible[:32]
    laws = all_laws[:32][mask, ..., :n]
    dist = torch.cat((laws, (1 - laws.sum(-1, keepdim=True)).clamp_min(0)), -1)
    neutral = ref["a"]
    truth = ranks(laws)
    group = ref["comm"]
    full_flow = block_mean(laws, group)
    neutral_no_self = no_self(neutral)
    strength_order = (neutral_no_self.sum(0) + neutral_no_self.sum(1)).argsort()
    groups = [group]
    shuffle = generator(822)
    for _ in range(12):
        control = group.clone()
        for ix in strength_order.chunk(4):
            control[ix] = group[ix[torch.randperm(len(ix), device=GPU, generator=shuffle)]]
        groups.append(control)
    memberships = torch.nn.functional.one_hot(torch.stack(groups), int(group.max()) + 1).double()
    memberships = memberships / memberships.sum(1, keepdim=True).clamp_min(1)
    budgets = (1, 4, 16, 64, 256)
    results = {}
    g = generator(829)
    for b in budgets:
        collect = {}
        for rep in range(16):
            samples = torch.multinomial(dist.reshape(-1, n + 1), b, replacement=True, generator=g)
            cnt = torch.zeros(len(samples), n + 1, device=GPU, dtype=torch.int32).scatter_add_(
                1, samples, torch.ones_like(samples, dtype=torch.int32)
            )
            cnt = cnt.reshape(*dist.shape)[..., :n].double()
            emp = cnt / b
            shrunk = (cnt + 4 * neutral) / (b + 4)
            for name, law, reg in (
                ("empirical", emp, False),
                ("neutral_prior", shrunk, False),
                ("neighbor_regularized", shrunk, True),
            ):
                pa, si, ve = observed_scores(law, ref, fit, graph, reg)
                ba, _, _ = observed_scores(law, ref, fit, base, reg)
                metrics = dict(
                    graph_accuracy=pa,
                    baseline_accuracy=ba,
                    paired_gain=pa - ba,
                    graph_single=si,
                    vector_single=ve,
                    reconstruction_mse=(law - laws).square().mean((1, 2, 3)),
                    flow_mse=(block_mean(law, group) - full_flow).square().mean((1, 2, 3)),
                    edge_rank=correlation(ranks(law), truth).mean((1, 2)),
                )
                if not reg:
                    metrics.update(flow_reliability(law, memberships))
                if rep == 0:
                    scores = []
                    for i in range(len(law)):
                        scores.append(
                            adjusted_rand(
                                communities(law[i, 0], 8, "directed", 315),
                                communities(laws[i, 0], 8, "directed", 315),
                            )
                        )
                    metrics["one_draw_boundary_ari"] = torch.stack(scores)
                for k, val in metrics.items():
                    collect.setdefault((name, k), []).append(val)
        results[str(b)] = {}
        for (name, k), reps in collect.items():
            results[str(b)].setdefault(name, {})[k] = estimate(torch.stack(reps).mean(0), b)
        regularized = torch.stack(collect["neighbor_regularized", "graph_accuracy"]).mean(0)
        neutral_only = torch.stack(collect["neutral_prior", "graph_accuracy"]).mean(0)
        results[str(b)]["neighbor_regularized"]["gain_vs_neutral_smoothing"] = estimate(
            regularized - neutral_only, b
        )
    return dict(
        complete_observer=direct,
        assigned_sampling_families=32,
        natural_sampling_families=len(laws),
        monte_carlo_repeats=16,
        matched_partitions_for_sampled_flows=12,
        budgets=results,
        simulation="Independent exact draws from the named complete-event probabilities plus a single unmeasured category.",
    )


def run(args, device):
    put(OUT / "finite.json", {m: run_one(m) for m in CFG["models"]})
