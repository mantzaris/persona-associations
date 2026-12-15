"""Structural measurements on absolute directed weights and their history perturbations."""

from .graph import *
from .statistics import estimate
from .theory import node_agreement, parts_complete, project_mask
from persona_associations.io import write_rows


def cosine_rows(a, b):
    return (unit(a.flatten(-2)) * unit(b.flatten(-2))).sum(-1)


def flow(laws, groups):
    h = torch.nn.functional.one_hot(groups, int(groups.max()) + 1).double()
    return h.T @ laws @ h


def block_mean(laws, groups):
    h = torch.nn.functional.one_hot(groups, int(groups.max()) + 1).double()
    membership = h / h.sum(0).clamp_min(1)
    return membership.T @ laws @ membership


def roles(a, c):
    n = len(a)
    w = no_self(a)
    ins, outs = w.sum(0), w.sum(1)
    h = torch.nn.functional.one_hot(c, int(c.max()) + 1).double()
    outgoing = w @ h
    incoming = w.T @ h
    part = 1 - (normalized(outgoing).square().sum(1) + normalized(incoming).square().sum(1)) / 2
    q = normalized(w)
    central = torch.full_like(outs, 1 / n)
    for _ in range(250):
        nxt = 0.85 * central @ q + 0.15 / n
        if float((nxt - central).abs().max()) < 1e-13:
            break
        central = nxt
    cost = torch.where(w > 0, -w.clamp_min(1e-280).log(), float("inf"))
    cost.fill_diagonal_(float("inf"))
    dist = cost.clone()
    dist.fill_diagonal_(0)
    for k in range(n):
        dist = torch.minimum(dist, dist[:, k, None] + dist[k, None, :])
    ix = torch.arange(n, device=GPU)
    order = dist.argsort(1)
    count = eye(n)
    for step in range(1, n):
        v = order[:, step]
        onpath = (dist + cost[:, v].T - dist[ix, v, None]).abs() < 1e-10
        count[ix, v] = (onpath * count).sum(1)
    bet = []
    for k in range(n):
        valid = (dist[:, k, None] + dist[k, None, :] - dist).abs() < 1e-10
        valid[k] = False
        valid[:, k] = False
        bet.append(
            (valid * count[:, k, None] * count[k, None, :] / count.clamp_min(1)).sum()
            / ((n - 1) * (n - 2))
        )
    # Directed weighted clustering of Fagiolo. All measured nonself edges are retained.
    support = (w > 0).double()
    kt = support.sum(0) + support.sum(1)
    kr = (support * support.T).sum(1)
    sym = (w / w.max()).pow(1 / 3)
    sym = sym + sym.T
    clustering = (sym @ sym @ sym).diag() / 2 / (kt * (kt - 1) - 2 * kr).clamp_min(1)
    reachable = torch.isfinite(dist) & ~torch.eye(n, device=GPU, dtype=torch.bool)
    law = torch.cat((a, (1 - a.sum(1, keepdim=True)).clamp_min(0)), 1)
    return dict(
        in_strength=ins,
        out_strength=outs,
        participation=part,
        pagerank=central,
        betweenness=torch.stack(bet),
        clustering=clustering,
        reciprocity=torch.minimum(w, w.T).sum(1) / outs.clamp_min(1e-30),
        entropy=-torch.special.xlogy(law, law).sum(1),
        self_probability=a.diag(),
        mean_path=dist.masked_fill(~reachable, 0).sum(1) / reachable.sum(1).clamp_min(1),
    )


def correlation(a, b):
    return (unit((a - a.mean(-1, keepdim=True))) * unit((b - b.mean(-1, keepdim=True)))).sum(-1)


def structure(model):
    fs, laws, ok = load_cohort(model, "evaluation")
    ref = load_arrays(OUT / "calibration" / (model + ".npz"))
    n = len(ref["a"])
    groups = ref["comm"]
    a = ref["a"]
    role = roles(a, groups)
    p = laws[..., :n].reshape(len(fs), 2, 2, n, n)
    dp = p[:, :, 0] - p[:, :, 1]
    d = p[:, :, 0].sqrt() - p[:, :, 1].sqrt()
    fs_nat = [f for f, b in zip(fs, ok.tolist()) if b]
    D = d[ok]
    P = dp[ok]
    parts = parts_complete(D, groups)
    totals = (D[:, 0] * D[:, 1]).sum((-2, -1)) / n
    comp = torch.stack([(x[:, 0] * x[:, 1]).sum((-2, -1)) / n for x in parts], 1)
    assert (comp.sum(1) - totals).abs().max() < 1e-12
    snapshot = dict(
        n=len(D),
        total=estimate(totals),
        components={},
        conditional_node_share=float(comp[:, 0].sum() / totals.sum())
        if float(totals.sum()) != 0
        else None,
    )
    for i, key in enumerate(("node", "community", "edge")):
        snapshot["components"][key] = dict(
            signed=estimate(comp[:, i], 12 + i),
            magnitude_share=estimate(comp[:, i].abs() / comp.abs().sum(1).clamp_min(1e-30), 20 + i),
            energy_share=estimate(
                (parts[i].square().sum((-2, -1)) / D.square().sum((-2, -1)).clamp_min(1e-30)).mean(
                    1
                ),
                26 + i,
            ),
        )
    node_terms = node_agreement(D)
    assert (sum(node_terms.values()) - comp[:, 0]).abs().max() < 1e-12
    snapshot["additive_detail"] = {
        k: estimate(v, 35 + j) for j, (k, v) in enumerate(node_terms.items())
    }
    mask = ~torch.eye(n, device=GPU, dtype=torch.bool)
    weight = (a + 1e-4).sqrt()
    alt, ranks = project_mask(D, groups, mask, weight)
    snapshot["weighted_nonself"] = dict(
        ranks=ranks, signed=[estimate((x[:, 0] * x[:, 1]).sum(-1) / n) for x in alt]
    )
    # Check the two row laws separately before coarsening the response alphabet.
    augmented = (
        torch.cat((laws, (1 - laws.sum(-1, keepdim=True)).clamp_min(0)), -1)
        .sqrt()
        .reshape(len(fs), 2, 2, n, -1)
    )
    df = augmented[:, :, 0] - augmented[:, :, 1]
    prod = df[:, 0] * df[:, 1]
    snapshot["coverage"] = dict(
        square=estimate(p[ok].sum(-1).mean((1, 2, 3))),
        rectangle=estimate(laws[ok].sum(-1).mean((1, 2))),
        self=estimate(p[ok].diagonal(dim1=-2, dim2=-1).mean((1, 2, 3))),
        residual_margin=estimate(prod[ok, ..., -1].sum(-1) / n),
        external_margin=estimate(prod[ok, ..., n:-1].sum((-2, -1)) / n),
    )
    edge = cosine_rows(P[:, 0], P[:, 1])

    def community_agree(c):
        b = block_mean(P, c)
        return cosine_rows(b[:, 0], b[:, 1])

    genuine = community_agree(groups)
    rank = (role["in_strength"] + role["out_strength"]).argsort()
    sets = rank.chunk(4)
    g = generator(332)
    random = []
    strat = []
    for _ in range(64):
        random.append(community_agree(groups[torch.randperm(n, device=GPU, generator=g)]))
        lab = groups.clone()
        for ix in sets:
            lab[ix] = groups[ix[torch.randperm(len(ix), device=GPU, generator=g)]]
        strat.append(community_agree(lab))
    rand = torch.stack(random).mean(0)
    matched = torch.stack(strat).mean(0)
    semantic = cluster(ref["emb"], 8, 81)
    null_c = communities(ref["nulls"][0], 8, "directed", 315)
    inside = groups[:, None] == groups[None, :]
    snapshot["communities"] = dict(
        edge=estimate(edge),
        block=estimate(genuine),
        random=estimate(rand),
        strength_stratified=estimate(matched),
        semantic=estimate(community_agree(semantic)),
        random_graph=estimate(community_agree(null_c)),
        paired_minus_edge=estimate(genuine - edge),
        paired_minus_random=estimate(genuine - rand),
        paired_minus_strength=estimate(genuine - matched),
        within_absolute=estimate(P[..., inside].abs().mean((1, 2))),
        between_absolute=estimate(P[..., ~inside].abs().mean((1, 2))),
        fixed_counts=torch.bincount(groups).tolist(),
    )
    stability = []
    for m in ("directed", "symmetric"):
        for k in (5, 8, 10):
            for j, net in enumerate(ref["neutrals"]):
                for seed in (71, 315, 833):
                    alternate = communities(net, k, m, seed)
                    stability.append(
                        dict(
                            method=m,
                            k=k,
                            neutral=j,
                            seed=seed,
                            ari=float(adjusted_rand(groups, alternate)),
                        )
                    )
    snapshot["partition_stability"] = stability
    # Same weighted sum identity for named edge contributions across independent writers.
    contribution = (D[:, 0] * D[:, 1]).sum(-1) / n
    sensitivity = D.abs().mean((1, 3))
    agreement = correlation(D[:, 0], D[:, 1])
    node_table = []
    for i, word in enumerate(read(OUT / "instrument.json")["cues"]):
        node_table.append(
            dict(
                concept=word,
                community=int(groups[i]),
                **{k: float(v[i]) for k, v in role.items()},
                mean_sensitivity=float(sensitivity[:, i].mean()),
                mean_rewrite_r=float(agreement[:, i].mean()),
                mean_signed_contribution=float(contribution[:, i].mean()),
            )
        )
    snapshot["role_associations"] = {
        k: {
            s: estimate(correlation(v[None, :].expand_as(y), y))
            for s, y in (
                ("sensitivity", sensitivity),
                ("signed_contribution", contribution),
                ("wording_agreement", agreement),
            )
        }
        for k, v in role.items()
    }
    modular = []
    for i in range(min(16, len(fs))):
        grid = []
        for mat in p[i].flatten(0, 1):
            lab = communities(mat, 8, "directed", 315)
            grid.append(float(adjusted_rand(groups, lab)))
        modular.append(dict(family=fs[i]["id"], fixed_vs_dynamic_ari=grid))
    snapshot["prospective_boundary_stability"] = modular
    write_rows(OUT / "tables" / (model + "_nodes.csv"), node_table)
    write_rows(
        OUT / "tables" / (model + "_structure.csv"),
        [
            dict(
                family=f["id"],
                edge_cos=float(edge[i]),
                community_cos=float(genuine[i]),
                random_community_cos=float(rand[i]),
                matched_community_cos=float(matched[i]),
                total=float(totals[i]),
                **{k: float(v[i]) for k, v in node_terms.items()},
                **{k: float(comp[i, j]) for j, k in enumerate(("node", "community", "edge"))},
            )
            for i, f in enumerate(fs_nat)
        ],
    )
    return snapshot


def run(args, device):
    put(OUT / "structure.json", {m: structure(m) for m in CFG["models"]})
