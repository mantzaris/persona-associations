"""Exercise all candidate observers on neutral-derived fixtures before opening the cohort."""

from .graph import *
from .finite import flow_reliability, observed_scores
from .network_stats import roles
from .robustness import reduced


def run(args, device):
    m = "qwen"
    n = read(OUT / "instrument.json")["size"]
    a = load_arrays(OUT / "reference" / m / "neutral_0.npz")["p"][:, :n]
    emb = load_arrays(OUT / "features/text.npz")["emb"]
    g = generator(81)
    h = torch.randn(5, 4, n, n, device=GPU, dtype=torch.double, generator=g)
    p = (a[None, None] * (0.015 * h).exp()).clamp_max(1)
    p = p / p.sum(-1, keepdim=True).clamp_min(1.0)
    parts = partitions(n)
    x, y, d = boundary(p, parts)
    cov = torch.einsum("frik,frjk->ij", d, d)
    ref = dict(
        a=a,
        comm=communities(a, 8, "directed", 315),
        emb=emb,
        freq=tensor(read(OUT / "features/lexical.json")["per_million"]),
        cov=cov,
        cross_cov=cov,
        parts=parts,
    )
    nulls, report = balanced_nulls(a, 4)
    permutation = torch.randperm(n, generator=g, device=GPU)
    ops = make_operators(ref, parts, nulls, a[permutation][:, permutation])
    ref.update({"W_" + name: v for name, v in ops.items()})
    fit = dict(scales={}, floors={})
    corrupted = p.clone()
    corrupted[:, :, parts[0, 1], :] = float("nan")
    independent_source, _, _ = boundary(corrupted, parts[:1])
    sg, tg = gains(a, parts[:1], "neutral_gain")
    for name in ops:
        key = name + ".neutral_gain"
        fit["scales"][key] = 1.0
        fit["floors"][key] = 1e-12
        clean = source_prediction(x[:, :, :1], ops[name][:1], sg, tg, name == "marginal")
        checked = source_prediction(independent_source, ops[name][:1], sg, tg, name == "marginal")
        assert torch.equal(clean, checked), name
        paired, single, vec = observed_scores(p, ref, fit, key)
        assert all(
            q.shape == (5,) and torch.isfinite(q).all() and q.min() >= 0 and q.max() <= 1
            for q in (paired, single, vec)
        ), key
    members = torch.nn.functional.one_hot(ref["comm"], int(ref["comm"].max()) + 1).double()
    members = members / members.sum(0, keepdim=True).clamp_min(1)
    repeated = p[:, :2].repeat(1, 2, 1, 1)
    flows = flow_reliability(repeated, torch.stack((members, members)))
    assert torch.allclose(
        flows["sampled_flow_cosine"], torch.ones_like(flows["sampled_flow_cosine"])
    )
    assert not flows["sampled_flow_minus_matched"].abs().any()
    from .statistics import validation_power

    ones = torch.ones(4, device=GPU, dtype=torch.double)
    assert validation_power(ones, 0 * ones, 0 * ones)["joint_conditional_power"] == 1
    assert validation_power(ones, 0 * ones, ones)["joint_conditional_power"] == 0
    r = roles(a, ref["comm"])
    assert all(z.shape == (n,) and torch.isfinite(z).all() for z in r.values())
    keep = torch.arange(n, device=GPU) % 3 != 0
    margin, err = reduced(d, ref, parts, "out.neutral_gain", 1.0, keep)
    assert margin.shape == err.shape == (5,)
    put(
        OUT / "observer_fixtures.json",
        dict(
            device=device["device_id"],
            operators=len(ops),
            mock_families=5,
            poisoned_both_writers_for_all_operators=True,
            conjunction_power_extremes=[0, 1],
            identical_flow_comparison=True,
            no_evaluation_data=True,
            null_audit=report,
            single_history_interface="two labeled references and exactly one target network",
            source_interface="only observed cue rows and frozen reference-derived tensors",
        ),
    )
