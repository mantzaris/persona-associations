"""Compare forecasts with exactly the same observed and predicted association cells."""
from .inference import (
    MODELS, OUT, DATA, GPU, torch, read, put, archive, observations, matrices,
    contrast, pick, load_arrays, stack, fit_ridge, fit_global, global_predict,
    graph_predict, random_routes, cos, interval, historical_blocks, arange, eye,
)
from .common import refs


def observations_on_split(model, phase, pack):
    if phase == "historical":
        roster, laws, ok = archive(model, 7)
        families = [f for f, use in zip(roster, ok.tolist()) if use]
        x, y = matrices(contrast(laws[ok]), pack["s"], pack["t"])
        eligible = torch.ones(len(families), device=GPU, dtype=torch.bool)
        return x[:, 0], y[:, 1], historical_blocks(families, eligible)
    ids = read(OUT / "design.json")["assigned"]
    z, good, _ = observations(model, ids)
    off = ~eye(32).bool()
    delta = z[:,:,0].sqrt() - z[:,:,1].sqrt()
    roster = {row["id"]: row for row in read(DATA / "families.json")}
    groups = {}
    for j, (key, eligible) in enumerate(zip(ids, good.tolist())):
        if eligible:
            groups.setdefault(roster[key]["block"], []).append(j)
    return delta[:,0,off], delta[:,1,off], [v for v in groups.values() if len(v) >= 2]


def independent_coefficients(x, y, observed, graph, route):
    """One fixed-penalty conditional regression per target on exactly its routed neighbors."""
    src, dst = stack(x / graph["sx"], y / graph["sy"])
    features = src[:, route].permute(2, 0, 1)
    gram = features.transpose(1, 2) @ features
    penalty = .3 * gram.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-24)
    rhs = features.transpose(1, 2) @ dst.T.unsqueeze(-1)
    coefficients = torch.linalg.solve(gram + penalty[:,None,None]*eye(len(route)), rhs).squeeze(-1)
    prediction = (observed / graph["sx"])[:, route].transpose(1, 2)
    return (prediction * coefficients).sum(-1) * graph["sy"]


def model_panel(model, phase):
    pack = load_arrays(OUT / "operators" / (model + ".npz"))
    graph = pick(pack, "graph")
    s, t = graph["i"], graph["j"]
    _, training, good = archive(model, 6)
    x, y = matrices(contrast(training[good]), pack["s"][s], pack["t"][t])
    source, full_target, groups = observations_on_split(model, phase, pack)
    observed, target = source[:,s], full_target[:,t]
    fraction = target.norm(dim=1) / full_target.norm(dim=1).clamp_min(1e-80)
    cfg = read(OUT / "development.json")["models"][model]["selection"]
    base = refs(model)["a"][:64,:64]
    ridge = fit_ridge(x, y, cfg["ridge"]["alpha"])
    # The restricted marginal basis sums multiple cells for a cue. Select the
    # deterministic CUDA reduction for this secondary refit.
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        global_ = fit_global(x, y, pack["s"][s], base,
                             cfg["global_model"]["name"], cfg["global_model"]["alpha"])
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    real = graph_predict(source, graph, len(pack["t"]))
    conditional = cos(real[:,t], target)
    full = cos(real, full_target)
    identity_error = (full - conditional*fraction).abs().max()
    assert identity_error < 1e-12
    def blocked(values):
        return torch.stack([values[group].mean() for group in groups])
    scores = {}
    def record(name, within):
        scores[name] = dict(on_support=interval(blocked(within), 832),
            on_full_zero_outside=interval(blocked(within*fraction), 833),
            full_gain_over_frozen_graph=interval(blocked(within*fraction-full), 834))
    record("frozen_routes", conditional)
    record("restricted_ridge", cos(observed @ ridge["l"] @ ridge["r"], target))
    record("restricted_global", cos(global_predict(observed, global_), target))
    refit_real = cos(independent_coefficients(x,y,observed,graph,graph["indices"]), target)
    record("independent_weights_on_frozen_routes", refit_real)
    fixed_null, refit_null = [], []
    for seed in range(24):
        route = random_routes(graph, seed)
        fixed = graph_predict(source, graph, len(pack["t"]), route)[:,t]
        refit = independent_coefficients(x,y,observed,graph,route)
        fixed_null.append(cos(fixed, target))
        refit_null.append(cos(refit, target))
    fixed_null = torch.stack(fixed_null).mean(0)
    refit_null = torch.stack(refit_null).mean(0)
    record("fixed_weights_on_rewired_routes", fixed_null)
    record("independent_weights_on_rewired_routes", refit_null)
    topology_gain = interval(blocked((refit_real-refit_null)*fraction), 835)
    nonzero_direction = (graph["mean_x"] != 0).any(0)
    retrieval_sources = torch.cat((s, arange(len(pack["s"]))[nonzero_direction])).unique()
    cues = lambda cells: int((pack["s"][cells]//64).unique().numel())
    return dict(training_families=int(good.sum()), test_blocks=len(groups),
        test_families=sum(len(g) for g in groups), active_cells=len(s), all_target_cells=len(pack["t"]),
        order_source_cells=len(s), order_source_cues=cues(s), identification_source_cells=len(retrieval_sources),
        identification_source_cues=cues(retrieval_sources), identification_target_cells=len(pack["t"]),
        frozen_layer_weights=len(graph["weights"]), separate_route_weights=graph["indices"].numel(),
        dense_restricted_coefficients=len(s)*len(t), global_source_rank=len(global_["basis"]),
        attainable_cosine_ceiling=interval(blocked(fraction),831), max_factorization_error=float(identity_error),
        methods=scores, refitted_real_minus_refitted_rewired=topology_gain)


def run(args, device):
    phase, = args
    assert phase in ("historical", "fresh")
    put(OUT / ("support_cost_" + phase + ".json"), dict(
        device=device, models={m:model_panel(m,phase) for m in MODELS},
        definition="All methods observe the frozen k source cells and output the same k target cells. "
        "Other forecasts are zero. Full-target cosine equals on-support cosine times the active target norm fraction. "
        "The fraction is an evaluation-only attainable ceiling and is never supplied to a predictor. "
        "The restricted global and ridge reuse their respective frozen development settings and fit on all eligible Phase 6 families. "
        "Per-route refits use the same number of untied coefficients and penalty across the real and 24 randomized routing diagrams. "
        "Intervals resample matched design blocks. Historical schedule groups form complete quartets. "
        "Fresh groups retain every originally assigned quartet with at least two eligible families."))
