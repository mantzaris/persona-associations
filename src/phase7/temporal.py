"""Finite visible-history trajectories. Rolling one-step forecasts hold out entire families."""

from .common import *
from .compression import cos, orth
from .mechanisms import fitted, prepare

LAGS = (0, 1, 2, 4, 8, 16, 32, 64)


def paired_roles(u, v):
    """Maximum shared-node overlap. Explore all 8! bijections as arrays on CUDA."""
    k = u.shape[1]
    assert k <= 8
    p = torch.zeros(1, 1, device=GPU, dtype=torch.long)
    for i in range(1, k):
        new = torch.full_like(p[:, :1], i)
        p = torch.cat(
            [torch.cat((p[:, :j], new, p[:, j:]), 1) for j in range(i + 1)], 0
        )
    overlap = u.T @ v
    return p[overlap[torch.arange(k, device=GPU)[None, :], p].sum(1).argmax()]


def panels(m):
    fs = [f for f in read(D6 / "families.json") if f["split"] == "evaluation"][:8]
    arrays = []
    valid = []
    for f in fs:
        records = {}
        elig = {}
        for lane in ("core", "lags"):
            path = V6 / lane / m / f["id"]
            meta = read(path.with_suffix(".json"))["rows"]
            p = load_arrays(path.with_suffix(".npz"))["p"]
            for row, a in zip(meta, p):
                key = (row["lag"], row["wording"], row["arm"])
                records[key] = a[:, :64]
                elig[key] = bool(row["natural"]["exact"])
        keys = [[(t, w, arm) for w in (0, 1) for arm in ("AB", "BA")] for t in LAGS]
        arrays.append(
            torch.stack([torch.stack([records[k] for k in kk]) for kk in keys])
        )
        valid.append([all(elig[k] for k in kk) for kk in keys])
    return [f["id"] for f in fs], torch.stack(arrays), tensor(valid, torch.bool)


def forecasting(z, complete):
    # z is family x time x writer x frozen interaction coordinates.
    n, t, r, k = z.shape
    train = complete & (torch.arange(n, device=GPU) % 2 == 0)
    test = complete & ~train
    x = z[:, :-1]
    y = z[:, 1:].flip(2)
    l = tensor(LAGS)
    width = l.diff()
    idx = torch.where(train)[0]

    def getloss(p, mask):
        return (p - y)[mask].square().mean((1, 2, 3))

    methods = {}
    methods["zero"] = (torch.zeros_like(x), {})
    methods["persistence"] = (x, {})
    ex = torch.exp(
        -width[None, :] / tensor([1, 2, 4, 8, 16, 32, 64, 128, 256])[:, None]
    )
    power = ((1 + l[1:] / 4) / (1 + l[:-1] / 4))[None, :].pow(
        -tensor([0.1, 0.25, 0.5, 1, 2])[:, None]
    )
    session = l[1:][None, :]
    prev = l[:-1][None, :]
    grids = {
        "exponential": ex,
        "power": power,
        "floor_and_decay": torch.cat([a + (1 - a) * ex for a in (0.25, 0.5, 0.75)]),
        "two_timescales": torch.stack(
            [
                (w * ex[i] + (1 - w) * ex[j])
                for i in range(len(ex))
                for j in range(i + 1, len(ex))
                for w in (0.25, 0.5, 0.75)
            ]
        ),
    }
    for name, grid in grids.items():
        training = (
            (x[train, None] * grid[None, :, :, None, None] - y[train, None])
            .square()
            .mean((0, 2, 3, 4))
        )
        best = int(training.argmin())
        methods[name] = (
            x * grid[best][None, :, None, None],
            {"interval_multipliers": grid[best].tolist()},
        )
    # Seven development-only scalar regressions can rise, reverse or fall independently.
    prior = 0.1 * x[train].square().mean()
    slope = ((x[train] * y[train]).mean((0, 2, 3)) + prior) / (
        x[train].square().mean((0, 2, 3)) + prior
    ).clamp_min(1e-30)
    methods["nonmonotonic"] = (
        x * slope[None, :, None, None],
        {"interval_multipliers": slope.tolist()},
    )
    _, _, v = torch.linalg.svd(z[train].reshape(-1, k), full_matrices=False)
    basis = v[:4].T
    coef = x @ basis
    target = y @ basis
    gate = width / (width + 8)
    design = (coef * gate[None, :, None, None])[train].flatten(0, 2)
    dy = (target - coef)[train].flatten(0, 2)
    gram = design.T @ design
    lam = 0.5 * gram.diag().mean().clamp_min(1e-20)
    transition = torch.linalg.solve(
        gram + lam * torch.eye(4, device=GPU), design.T @ dy
    )
    pred = (coef + gate[None, :, None, None] * (coef @ transition)) @ basis.T
    methods["state_space_4"] = (
        pred,
        {"smoothing_lags": 8, "fitted_drift": transition.tolist()},
    )
    results = {}
    persistence = getloss(x, test)
    for name, (pred, params) in methods.items():
        loss = getloss(pred, test)
        sc = cos(pred.flatten(3), y.flatten(3)).mean((1, 2))[test]
        flag = sc.abs() > 1e-9
        results[name] = dict(
            mse=summary(loss, 219),
            paired_vs_persistence=summary(loss - persistence, 221),
            cosine=summary(sc, 222),
            energy=float(pred[test].square().mean()),
            scale=1.0,
            tolerance=1e-9,
            ties=int((~flag).sum()),
            conditional=float((sc[flag] > 0).double().mean()) if flag.any() else None,
            accuracy=float(((torch.where(flag, sc, 0.0).sign() + 1) / 2).mean()),
            parameters=params,
        )
    return results, train, test


def model(m):
    fs, a, elig = panels(m)
    complete = elig.all(1)
    ref = load_arrays(V6 / "calibration" / (m + ".npz"))
    pop = load_arrays(OUT / "population" / (m + ".npz"))
    base = prepare(ref, pop, 8)
    u, v = base[1:3]
    ou, iv = orth(u), orth(v)
    perm = paired_roles(u, v)
    aligned = perm[u.argmax(1)[:, None]] == v.argmax(1)[None, :]
    z = a.sqrt().unflatten(2, (2, 2))
    d = z[:, :, :, 0] - z[:, :, :, 1]
    # Preserve actual block IDs in plots and account for varying group sizes via isometric columns.
    ou = u / u.sum(0).sqrt()
    iv = v / v.sum(0).sqrt()
    b = ou.T @ d @ iv
    fit = ou @ b @ iv.T
    clean = a.unflatten(2, (2, 2))
    interactions = []
    for t in range(len(LAGS)):
        q = prob(clean[:, t])
        h = prob((u.T @ q @ v).clamp_min(1e-18))
        interactions.append(h[:, :, 0] - h[:, :, 1])
    absolute = torch.stack(interactions, 1)
    chosen = read(OUT / "mechanisms_archive.json")["models"][m]["chosen_penalties"][
        "F_8"
    ]
    fac = fitted(a.flatten(0, 2), base, "F", chosen)
    labels = [h.argmax(-1).reshape(len(a), len(LAGS), 2, 2, 64) for h in fac[1:3]]
    curves = []
    for j, t in enumerate(LAGS):
        dd = d[:, j]
        bb = b[:, j]
        den = dd.square().sum((-1, -2)).clamp_min(1e-30)
        eig = torch.linalg.svdvals(dd).square()
        vals = dict(
            edge_energy=den.mean(1),
            block_energy=bb.square().sum((-1, -2)).mean(1),
            block_fraction=(bb.square().sum((-1, -2)) / den).mean(1),
            within_rms=dd[..., aligned].square().mean(-1).sqrt().mean(1),
            between_rms=dd[..., ~aligned].square().mean(-1).sqrt().mean(1),
            edge_agreement=cos(dd.flatten(2), dd.flip(1).flatten(2)).mean(1),
            block_agreement=cos(bb.flatten(2), bb.flip(1).flatten(2)).mean(1),
            edge_persistence_from_zero=cos(
                dd.flatten(2), d[:, 0].flip(1).flatten(2)
            ).mean(1),
            block_persistence_from_zero=cos(
                bb.flatten(2), b[:, 0].flip(1).flatten(2)
            ).mean(1),
            effective_rank=(-phi(prob(eig)).sum(-1)).exp().mean(1),
        )
        for name, lab in zip(("source", "destination"), labels):
            prev = max(0, j - 1)
            vals[name + "_switch_from_previous"] = (
                (lab[:, j] != lab[:, prev]).double().mean((1, 2, 3))
            )
        curves.append(
            dict(
                lag=t,
                complete={k: summary(x[complete], 441) for k, x in vals.items()},
                available={k: summary(x[elig[:, j]], 442) for k, x in vals.items()},
            )
        )
    preds, train, test = forecasting(b.flatten(-2), complete)
    nonzero = absolute[complete].mean((0, 2))
    checkpoint(
        OUT / "temporal" / (m + ".npz"),
        eligible=elig,
        interactions=absolute,
        block_sqrt=b,
        fixed_nodes_signed=d[0].mean(1),
        example_id=tensor([int(fs[0][1:])]),
        aligned_pairs=aligned,
        reference_source=u.argmax(1),
        reference_destination=v.argmax(1),
    )
    return dict(
        assigned=fs,
        complete=int(complete.sum()),
        train=[s for s, b in zip(fs, train.tolist()) if b],
        test=[s for s, b in zip(fs, test.tolist()) if b],
        curves=curves,
        forecast=preds,
        max_overlap_permutation=perm.tolist(),
    )


def run(args, device):
    models = {m: model(m) for m in MODELS}
    put(
        OUT / "temporal.json",
        dict(
            device=device,
            lags=LAGS,
            models=models,
            limits="Eight archived families with earlier exchanges still present in the prompt. Forecasts use rolling one-step origins of held families with interval-aware transitions fitted only on complete, disjoint development families.",
        ),
    )
    rows_csv(
        "temporal_forecasts.csv",
        [
            dict(model=m, method=k, **v)
            for m, s in models.items()
            for k, v in s["forecast"].items()
        ],
    )
