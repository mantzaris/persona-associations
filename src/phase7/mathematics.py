"""Numerical witnesses for the finite probability identities and masked identifiability statements."""

from .common import *
from .populations import fit_given
from .compression import orth, kron
from .observer import parts


def information(p):
    return torch.special.xlogy(
        p, p.clamp_min(1e-90) / (p.sum(0) * p.sum(1, keepdim=True)).clamp_min(1e-90)
    ).sum()


def observer_support(m, pop, partitions):
    spec = read(OUT / "observers.json")["models"][m]
    method = spec["choices"]["population"].split(".")[0]
    key = spec["methods"][method]["basis_key"]
    u, v = [pop[key + "_" + side] for side in ("u", "v")]
    assert torch.equal(u, onehot(u.argmax(1), u.shape[1])) and torch.equal(v, onehot(v.argmax(1), v.shape[1]))
    book = load_arrays(OUT / "observers" / (m + ".npz"))
    assert torch.equal(partitions, book["parts"])
    rows = []
    for i, (s, t) in enumerate(partitions):
        src = u[s].sum(0)[:, None] * v[s].sum(0)[None, :]
        dest = u[t].sum(0)[:, None] * v[t].sum(0)[None, :]
        unsupported = (src == 0) & (dest > 0)
        rows.append(dict(
            model=m, basis=key, view=i, split_class=("balanced" if i < 4 else "unrestricted" if i < 8 else "semantically_distant"),
            source_rank=int((src > 0).sum()), target_role_pairs=int((dest > 0).sum()),
            unsupported_pair_count=int(unsupported.sum()), unsupported_target_edges=int(dest[unsupported].sum()),
            total_target_edges=int(dest.sum()), unsupported_target_fraction=float(dest[unsupported].sum() / dest.sum()),
            unsupported_role_pairs=torch.nonzero(unsupported).tolist(),
            support_codes=((src > 0).long() + 2 * (dest > 0).long()).tolist(),
        ))
    return rows


def model(m):
    ref = load_arrays(V6 / "calibration" / (m + ".npz"))
    pop = load_arrays(OUT / "population" / (m + ".npz"))
    q = prob(ref["neutrals"][:3].mean(0))
    joint = q / len(q)
    out = []
    for k in SIZES:
        u, v = [pop[f"co_dc_{k}_" + x] for x in ("u", "v")]
        b, e = fit_given(q, u, v)
        pred = u @ b @ e
        kl = torch.special.xlogy(
            joint, q.clamp_min(1e-90) / pred.clamp_min(1e-90)
        ).sum()
        before = information(joint)
        after = information(u.T @ joint @ v)
        err = float((kl - (before - after)).abs())
        assert err < 3e-12
        out.append(
            dict(
                k=k,
                word_mi_nats=float(before),
                block_mi_nats=float(after),
                conditional_kl=float(kl),
                identity_error=err,
            )
        )
    u, v = pop["co_dc_8_u"], pop["co_dc_8_v"]
    part, _ = parts(ref["emb"])
    info = []
    vector = kron(u, v)
    ids = torch.arange(4096, device=GPU).reshape(64, 64)
    for ix, (s, t) in enumerate(part):
        xs = vector[ids[s[:, None], s[None, :]].flatten()]
        xt = vector[ids[t[:, None], t[None, :]].flatten()]
        mask = xs.square().sum(0) == 0
        influence = xt[:, mask].norm()
        info.append(
            dict(
                view=ix,
                source_rank=int((~mask).sum()),
                nonidentified_target_pair_count=int((xt[:, mask].sum(0) > 0).sum()),
                target_nullspace_norm=float(influence),
            )
        )
    _, p, ok, sp = old(m)
    d = contrast(p[sp["test"] & ok])
    o, t = (u / u.sum(0).sqrt(), v / v.sum(0).sqrt())
    pred = o @ (o.T @ d @ t) @ t.T
    inner = ((d - pred) * pred).sum((-1, -2)).abs().max()
    assert inner < 1e-12
    return dict(kl=out, support=info, observer_support=observer_support(m, pop, part),
                orthogonal_projection_error=float(inner))


def run(args, device):
    result = {m: model(m) for m in MODELS}
    rows_csv("observer_support.csv", [r for m in MODELS for r in result[m]["observer_support"]])
    seq = []
    for n in (16, 32, 64, 128, 256):
        a = torch.eye(n, device=GPU, dtype=torch.double)
        w = n * a
        seq.append(
            dict(
                n=n,
                step_integral=float(a.mean()),
                normalized_integral=float(w.mean()),
                concentration_area=float((w > 0).double().mean()),
                height=float(w.max()),
                integral_above_8=float((w * (w > 8)).mean()),
            )
        )
    # A linear transport and its score agree across label permutations, and positive scaling
    # commutes with normalized score ties at a dimensionless floor.
    x = torch.randn(6, device=GPU, generator=rng(851), dtype=torch.double)
    y = x.roll(2)
    p = torch.randperm(6, device=GPU, generator=rng(117))
    base = x @ y / (x.norm() * y.norm())
    err = max(
        float((s * x[p] @ y[p] / ((s * x[p]).norm() * y[p].norm()) - base).abs())
        for s in (0.001, 1.0, 700.0)
    )
    assert err < 1e-12
    put(
        OUT / "mathematics.json",
        dict(
            device=device,
            models=result,
            identity_counterexample=seq,
            normalized_permutation_scaling_error=err,
        ),
    )
