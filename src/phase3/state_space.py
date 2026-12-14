"""Four-exchange bivariate state transitions fitted on independent development trajectories."""

from .common import *


def snapshot(model, kind, i):
    path = OUT / "time" / f"{model}_{kind}_{i:02}"
    m = read(path / "trials.json")
    p = load_arrays(path / "readouts.npz")["logp"].double().exp()
    z = torch.cat((p, (1 - p.sum(-1, keepdim=True)).clamp_min(0)), -1).sqrt().flatten(1)
    rows = {(x["schedule"], x["t"]): x for x in m["trials"]}
    z = z - z[rows["reset", 0]["row"]].clone()
    return rows, z


def trials(model, kind, ids, basis):
    blocks = []
    for i in ids:
        rows, x = snapshot(model, kind, i)
        z = x @ basis.T
        ref = {s: z[rows[f"ref1_{s}", 4]["row"]] for s in (-1, 1)}
        ref[0] = torch.zeros_like(ref[1])
        schedules = sorted({k for k, t in rows if t > 0 and not k.startswith("ref")})
        fam = []
        for name in schedules:
            measured = {t: z[row["row"]] for (k, t), row in rows.items() if k == name and t >= 4}
            if not measured:
                continue
            seq = rows[name, max(measured)]["seq"]
            inp = torch.stack([ref[s] for s in seq]).reshape(-1, 4, 2).mean(1)
            fam.append((name, measured, inp))
        blocks.append(fam)
    return blocks


def regression(X, Y, weights):
    intercept = torch.ones(len(X), 1, device=GPU, dtype=X.dtype)
    X = torch.cat((intercept, X), 1)
    scale = X.square().mean(0).sqrt().clamp_min(1e-8)
    Z = X / scale
    penalty = torch.eye(Z.shape[1], device=GPU, dtype=X.dtype) * 0.01
    penalty[0, 0] = 1e-12
    return (
        torch.linalg.solve(Z.T @ (weights[:, None] * Z) + penalty, Z.T @ (weights[:, None] * Y))
        / scale[:, None]
    )


def fit(model, kind):
    ids = range(4)
    raw = torch.cat([snapshot(model, kind, i)[1] for i in ids])
    _, _, vh = torch.linalg.svd(raw, full_matrices=False)
    b = vh[:2].clone()
    b *= b.gather(1, b.abs().argmax(1, keepdim=True)).sign()
    data = trials(model, kind, ids, b)
    X = []
    Y = []
    W = []
    for fam in data:
        for name, target, u in fam:
            ts = [t for t in (4, 8, 12, 16) if t in target]
            for t in ts:
                prev = target[t - 4] if t > 4 else torch.zeros_like(target[t])
                X.append(torch.cat((prev, u[t // 4 - 1])))
                Y.append(target[t])
                W.append(1 / (len(ids) * len(fam) * len(ts)))
    X = torch.stack(X)
    Y = torch.stack(Y)
    W = tensor(W)
    trans = regression(X, Y, W)
    drive = regression(X[:, 2:], Y, W)
    return dict(basis=b, transition=trans, input_only=drive)


def evaluate(model, kind, ids, fit):
    data = trials(model, kind, ids, fit["basis"])
    coef = fit["transition"]
    drive = fit["input_only"]
    losses = {}
    rows = []
    for i, fam in zip(ids, data):
        per = {}
        for name, targets, U in fam:
            score = {}
            for mode in ("rollout", "checkpoint"):
                state = torch.zeros(2, device=GPU, dtype=U.dtype)
                latest = state.clone()
                for j, u in enumerate(U):
                    t = 4 * (j + 1)
                    pred = coef[0] + state @ coef[1:3] + u @ coef[3:]
                    simple = drive[0] + u @ drive[1:]
                    if t in targets:
                        y = targets[t]
                        for k, val in (
                            ("transition", pred),
                            ("persistence", latest),
                            ("input_only", simple),
                            ("reset", torch.zeros_like(y)),
                        ):
                            score.setdefault(mode + "_" + k, []).append((val - y).square().mean())
                        rows.append(
                            dict(
                                model=model,
                                kind=kind,
                                family=i,
                                schedule=name,
                                mode=mode,
                                t=t,
                                pc1=float(y[0]),
                                pc2=float(y[1]),
                                forecast1=float(pred[0]),
                                forecast2=float(pred[1]),
                            )
                        )
                        if mode == "checkpoint":
                            latest = y
                            state = y
                            continue
                    state = pred
            for k, v in score.items():
                per.setdefault(k, []).append(torch.stack(v).mean())
        for k, v in per.items():
            losses.setdefault(k, []).append(torch.stack(v).mean())
    losses = {k: torch.stack(v) for k, v in losses.items()}
    out = {k: boot(v) for k, v in losses.items()}
    for mode in ("rollout", "checkpoint"):
        for other in ("persistence", "input_only", "reset"):
            out[mode + "_over_" + other] = boot(
                losses[mode + "_" + other] - losses[mode + "_transition"]
            )
    out["spectral_radius"] = float(torch.linalg.eigvals(coef[1:3]).abs().max())
    return out, rows
