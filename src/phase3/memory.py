"""Prospective family-weighted forecasts on independently oriented association axes."""

from .common import *
from .inference import safe_corr


def measured(model, kind, ids):
    rows = []
    checks = []
    for i in ids:
        stem = OUT / "time" / f"{model}_{kind}_{i:02}"
        meta = read(stem / "trials.json")
        p = load_arrays(stem / "readouts.npz")["logp"].double().exp()
        x = torch.cat((p, (1 - p.sum(2)).clamp_min(0)[:, :, None]), 2).sqrt().flatten(1)
        refs = {t["schedule"]: t["row"] for t in meta["trials"] if t["schedule"].startswith("ref")}
        a = x[refs["ref1_-1"]]
        b = x[refs["ref1_1"]]
        axis = b - a
        projection = 2 * ((x - (a + b) / 2) @ axis) / axis.square().sum().clamp_min(1e-18)
        ends = projection[refs["ref2_1"]] - projection[refs["ref2_-1"]]
        lookup = {(t["schedule"], t["t"]): float(projection[t["row"]]) for t in meta["trials"]}
        scope = [t for t in meta["trials"] if t["t"] and not t["schedule"].startswith("ref")]
        schedules = sorted({t["schedule"] for t in scope})
        for sched in schedules:
            samples = sorted((t for t in scope if t["schedule"] == sched), key=lambda t: t["t"])
            last = -1
            for t in samples:
                rows.append(
                    dict(
                        family=i,
                        schedule=sched,
                        t=t["t"],
                        seq=t["seq"],
                        target=float(projection[t["row"]]),
                        prev=last,
                        within=1 / (len(schedules) * len(samples)),
                        natural=meta["anchors"][t["row"]]["matched"],
                    )
                )
                last = len(rows) - 1
        checks.append(
            dict(
                family=i,
                endpoint=float(ends),
                reference_energy=float(axis.square().sum()),
                wash8=lookup["wash_plus", 8] - lookup["wash_minus", 8],
                wash16=lookup["wash_plus", 16] - lookup["wash_minus", 16],
                ordered_block=lookup["permutation0", 16] - lookup["permutation1", 16],
                ordered_alternate=lookup["permutation2", 16] - lookup["permutation3", 16],
                reversal=lookup["reversal", 32] - lookup["reversal", 8],
                balanced_offset=meta["offsets_matched"],
                natural=sum(bool(meta["anchors"][t["row"]]["matched"]) for t in scope),
                scheduled=len(scope),
                longest=max(t["t"] for t in scope),
                reset=float(
                    projection[next(t["row"] for t in meta["trials"] if t["schedule"] == "reset")]
                ),
            )
        )
    return rows, checks


def features(rows):
    width = 64
    n = len(rows)
    x = tensor([list(reversed(r["seq"])) + [0] * (width - r["t"]) for r in rows])
    age = torch.arange(width, device=GPU)
    mask = age[None, :] < tensor([r["t"] for r in rows], torch.long)[:, None]
    f = {}

    def add(k, variant, weights):
        w = weights[None, :] * mask
        pred = (w * x).sum(1) / w.sum(1).clamp_min(1e-15)
        f.setdefault(k, {})[str(variant)] = pred[:, None]

    add("last", 1, (age == 0).double())
    add("equal", "all", torch.ones_like(age).double())
    for size in (2, 4, 8):
        add("recent", size, (age < size).double())
    for h in (1, 2, 4, 8, 16, 32, 64):
        add("exponential", h, torch.exp2(-age.double() / h))
    for rate in (0.25, 0.5, 1.0, 2.0):
        add("power", rate, (1 + age.double()).pow(-rate))
    cols = []
    limits = ((0, 1), (1, 4), (4, 8), (8, 16), (16, 64))
    for lo, hi in limits:
        cols.append((x * ((age >= lo) & (age < hi))[None, :]).sum(1) / mask.sum(1))
    f["lag_bands"] = {"ridge": torch.stack(cols, 1)}
    eq = f["equal"]["all"]
    for slope in (1.0, 2.0, 4.0):
        f.setdefault("saturating", {})[str(slope)] = torch.tanh(slope * eq)
    for h in (2, 4, 8, 16):
        e = f["exponential"][str(h)]
        for threshold in (0.0, 0.3, 0.6):
            # A thresholded two-level state, with occupancy in the ambiguous band retained at zero.
            f.setdefault("switch", {})[f"{h}/{threshold}"] = e.sign() * (e.abs() > threshold)
    for stay in (0.70, 0.90, 0.97):
        for strength in (1.0, 2.0):
            z = torch.full((n,), 0.5, device=GPU, dtype=torch.double)
            for j in range(width - 1, -1, -1):
                prior = stay * z + (1 - stay) * (1 - z)
                update = torch.sigmoid(torch.logit(prior.clamp(1e-9, 1 - 1e-9)) + strength * x[:, j])
                z = torch.where(mask[:, j], update, z)
            f.setdefault("markov", {})[f"{stay}/{strength}"] = (2 * z - 1)[:, None]
    # Latest non-neutral run supplies the changepoint-only forecast.
    for run in (1, 3, 6):
        first = x[:, 0:1]
        prefix = (x == first).long().cumprod(1) * mask
        f.setdefault("change_point", {})[str(run)] = first * (prefix.sum(1)[:, None] >= run)
    return f


def solve(x, y, weight):
    X = torch.cat((torch.ones_like(x[:, :1]), x), 1)
    gram = X.T @ (weight[:, None] * X)
    penalty = torch.eye(X.shape[1], device=GPU, dtype=x.dtype) * 0.001
    penalty[0, 0] = 1e-10
    return torch.linalg.solve(gram + penalty, X.T @ (weight * y))


def predict(x, b):
    return b[0] + x @ b[1:]


def previous(values, rows):
    indices = tensor([max(0, r["prev"]) for r in rows], torch.long)
    return torch.where(
        tensor([r["prev"] >= 0 for r in rows], torch.bool), values[indices], torch.zeros_like(values)
    )


def fit(model, kind, ids):
    rows, _ = measured(model, kind, ids)
    y = tensor([r["target"] for r in rows])
    weight = tensor([r["within"] / len(ids) for r in rows])
    grid = features(rows)
    result = {}
    for name, variants in grid.items():
        stats = []
        for key, x in variants.items():
            b = solve(x, y, weight)
            pred = predict(x, b)
            loss = ((pred - y).square() * weight).sum()
            stats.append((float(loss), key, b))
        loss, key, b = min(stats, key=lambda t: t[0])
        v = predict(variants[key], b)
        innovation = previous(y - v, rows)
        gains = tensor([0, 0.25, 0.5, 0.75, 1.0])
        errors = ((v + gains[:, None] * innovation - y).square() * weight).sum(1)
        result[name] = dict(
            variant=key,
            coeff=b.tolist(),
            checkpoint_gain=float(gains[errors.argmin()]),
            training_mse=loss,
        )
    # Linear state-space predictor uses a decaying input mean and a development-tuned innovation gain.
    result["state_space"] = dict(result["exponential"])
    result["exponential"]["checkpoint_gain"] = 0
    return result


def evaluate(model, kind, ids, fits):
    rows, checks = measured(model, kind, ids)
    grid = features(rows)
    y = tensor([r["target"] for r in rows])
    losses = {}
    natural_losses = {}
    forecasts = []
    for modelname, fit in fits.items():
        x = grid["exponential" if modelname == "state_space" else modelname][fit["variant"]]
        pred = predict(x, tensor(fit["coeff"]))
        for mode, vals in (
            ("schedule", pred),
            ("checkpoint", pred + fit["checkpoint_gain"] * previous(y - pred, rows)),
        ):
            loss = (vals - y).square()
            fam = []
            eligible = []
            for famid in ids:
                mask = tensor([r["family"] == famid for r in rows], torch.bool)
                weights = tensor([r["within"] for r in rows])
                fam.append(float((loss[mask] * weights[mask]).sum()))
                good = mask & tensor([r["natural"] for r in rows], torch.bool)
                if good.any():
                    eligible.append(float((loss[good] * weights[good]).sum() / weights[good].sum()))
            losses[modelname, mode] = tensor(fam)
            natural_losses[modelname, mode] = tensor(eligible)
            forecasts.extend(
                dict(
                    model=model,
                    kind=kind,
                    method=modelname,
                    horizon=mode,
                    family=r["family"],
                    schedule=r["schedule"],
                    t=r["t"],
                    actual=r["target"],
                    prediction=p,
                    natural=r["natural"],
                )
                for r, p in zip(rows, vals.tolist())
            )
    out = {
        k: boot([r[k] for r in checks])
        for k in (
            "endpoint",
            "reference_energy",
            "wash8",
            "wash16",
            "ordered_block",
            "ordered_alternate",
            "reversal",
        )
    }
    out["oriented"] = int(tensor([r["endpoint"] > 0 for r in checks]).sum())
    out["offsets_matched"] = all(r["balanced_offset"] for r in checks)
    out["passes"] = (
        out["oriented"] >= 0.75 * len(checks)
        and out["endpoint"]["lo"] is not None
        and out["endpoint"]["lo"] > 0
    )
    for mode in ("schedule", "checkpoint"):
        out[mode] = {k: boot(v) for (k, m), v in losses.items() if m == mode}
        out[mode]["relative_to_equal"] = {
            k: boot(v - losses["equal", mode])
            for (k, m), v in losses.items()
            if m == mode and k != "equal"
        }
        out[mode]["exp_minus_switch"] = boot(losses["exponential", mode] - losses["switch", mode])
        continuous = min(
            ("equal", "exponential", "power", "lag_bands", "saturating"),
            key=lambda k: fits[k]["training_mse"],
        )
        discrete = min(("switch", "markov", "change_point"), key=lambda k: fits[k]["training_mse"])
        out[mode]["development_selected"] = dict(
            continuous=continuous,
            discrete=discrete,
            continuous_minus_discrete=boot(losses[continuous, mode] - losses[discrete, mode]),
        )
        out[mode]["natural_subset"] = {k: boot(v) for (k, m), v in natural_losses.items() if m == mode}
    return out, checks, forecasts
