"""Fit temporal competitors on development, select on validation, score untouched paths."""

from .common import *
from .design import LAGS


def shapes():
    lag = tensor(LAGS)
    v = {"flat": torch.ones_like(lag), "recent2": (lag <= 2).double(), "input_last": (lag == 0).double()}
    for t in (1, 2, 4, 8, 16, 32, 64, 128):
        v[f"exp_{t}"] = 2 ** (-lag / t)
    for a in (0.25, 0.5, 1.0, 2.0):
        v[f"power_{a}"] = (1 + lag) ** (-a)
    for a, b in ((1, 8), (2, 32), (4, 64)):
        v[f"two_{a}_{b}"] = (2 ** (-lag / a) + 2 ** (-lag / b)) / 2
    for t in (2, 8, 32):
        v[f"switch_{t}"] = (lag < t).double()
    return v


def ridge(x, y, lam=0.08):
    x = x.flatten(0, -2)
    y = y.reshape(len(x), -1)
    reg = lam * len(x) * torch.eye(x.shape[-1], device=GPU, dtype=x.dtype)
    return torch.linalg.solve(x.T @ x + reg, x.T @ y)


def schedule_design(x, shape):
    xx = torch.cat((torch.ones_like(x[:, :1]), x), 1)
    return xx[:, None, :] * shape[None, :, None]


def state_design(z, x):
    lag = tensor(LAGS)
    step = lag[1:] - lag[:-1]
    dt = (step.log2() / 5)[None, :, None].expand(z.shape[0], -1, -1)
    return torch.cat(
        (torch.ones_like(dt), dt, dt.square(), x[:, None, :].expand(-1, z.shape[1], -1), z, z * dt), -1
    )


def fit(train):
    y, x = train["y"], train["x"]
    xscale = x.square().mean(0).sqrt().clamp_min(0.01)
    x = x / xscale
    fits = {"xscale": xscale}
    for name, shape in shapes().items():
        design = schedule_design(x, shape)
        fits["s_" + name] = ridge(design, y)
    _, sing, v = torch.linalg.svd(y.flatten(0, 1), full_matrices=False)
    fits["singular"] = sing
    for k in (2, 4, 8):
        basis = v[:k]
        z = y @ basis.T
        scale = z[:, :-1].square().mean((0, 1)).sqrt().clamp_min(1e-5)
        fits[f"V{k}"] = basis
        fits[f"scale{k}"] = scale
        fits[f"A{k}"] = ridge(state_design(z[:, :-1] / scale, x), z[:, 1:])
    return fits


def predict(data, fit):
    y = data["y"]
    x = data["x"] / fit["xscale"]
    sched = {"zero": torch.zeros_like(y)}
    check = {"persistence": y[:, :-1]}
    for name, shape in shapes().items():
        design = schedule_design(x, shape)
        sched[name] = design @ fit["s_" + name]
        # Conditional damping from the most recent actual measurement. Pre-collapse zeros
        # leave a zero prediction. A constant shape duplicates persistence and is omitted.
        if name != "flat":
            factor = torch.where(shape[:-1] > 1e-12, shape[1:] / shape[:-1].clamp_min(1e-12), 0.0)
            check["damp_" + name] = y[:, :-1] * factor[None, :, None]
    for k in (2, 4, 8):
        basis = fit[f"V{k}"]
        scale = fit[f"scale{k}"]
        coef = fit[f"A{k}"]
        z = (y[:, :-1] @ basis.T) / scale
        check[f"state{k}"] = (state_design(z, x) @ coef) @ basis
        # A separate state rollout initializes at the schedule-only time-zero estimate.
        first = sched["flat"][:, :1] @ basis.T
        chain = [first[:, 0]]
        for t in range(len(LAGS) - 1):
            prev = chain[-1][:, None, :].expand(-1, len(LAGS) - 1, -1) / scale
            chain.append((state_design(prev, x)[:, t] @ coef))
        sched[f"roll{k}"] = torch.stack(chain, 1) @ basis
    return {n: u[:, 1:] for n, u in sched.items()}, check


def loss_table(data, fit):
    target = data["y"][:, 1:]
    a, b = predict(data, fit)
    return {k: (v - target).square().mean((1, 2)) for k, v in a.items()}, {
        k: (v - target).square().mean((1, 2)) for k, v in b.items()
    }


def select(train, validation):
    fits = fit(train)
    a, b = loss_table(validation, fits)

    def best(d):
        labels = list(d)
        j = int(torch.stack([d[n].mean() for n in labels]).argmin())
        return labels[j]

    names = dict(
        schedule=best(a),
        checkpoint=best({k: v for k, v in b.items() if k != "persistence"}),
        state=best({k: v for k, v in b.items() if k.startswith("state")}),
        decay=best({k: v for k, v in b.items() if k.startswith("damp_")}),
    )
    return fits, dict(
        selected=names,
        validation_schedule={k: float(v.mean()) for k, v in a.items()},
        validation_checkpoint={k: float(v.mean()) for k, v in b.items()},
        train=train["ids"],
        validation=validation["ids"],
    )
