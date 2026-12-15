"""Discrete lags, role persistence, and held-out forecasting of perturbation magnitude."""

from .graph import *
from .network_stats import cosine_rows, block_mean, correlation
from .inference import evaluate
from .statistics import estimate


def series(model):
    fs = [f for f in read(DATA / "families.json") if f["split"] == "evaluation"][:8]
    frames = []
    good = []
    ref = load_arrays(OUT / "calibration" / (model + ".npz"))
    for f in fs:
        by_time = {}
        factual = {}
        for lane in ("core", "lags"):
            path = OUT / lane / model / f["id"]
            meta = read(path.with_suffix(".json"))["rows"]
            values = load_arrays(path.with_suffix(".npz"))["p"]
            for row, p in zip(meta, values):
                key = (row["lag"], row["wording"], row["arm"])
                by_time[key] = p
                factual[key] = row["natural"]["exact"]
        frames.append(
            torch.stack(
                [
                    torch.stack([by_time[t, r, a] for r in (0, 1) for a in ("AB", "BA")])
                    for t in CFG["lags"]
                ]
            )
        )
        good.append(
            [all(factual[t, r, a] for r in (0, 1) for a in ("AB", "BA")) for t in CFG["lags"]]
        )
    x = torch.stack(frames)
    elig = tensor(good, torch.bool)
    complete = elig.all(1)
    n = len(ref["a"])
    fits = read(OUT / "calibration" / (model + ".json"))
    key = fits["choices"]["graph"]
    curve = []
    data = {}
    weights = x[..., :n].reshape(len(fs), len(CFG["lags"]), 2, 2, n, n)
    rect = torch.cat((x, (1 - x.sum(-1, keepdim=True)).clamp_min(0)), -1).reshape(
        len(fs), len(CFG["lags"]), 2, 2, n, -1
    )
    absolute = weights[:, :, :, 0] - weights[:, :, :, 1]
    from .mesoscale import participation

    base_sqrt = ref["a"].sqrt()
    base_part = participation(weights[:, 0], ref["comm"])
    base_bridge = participation(ref["a"], ref["comm"]).topk(max(1, n // 4)).indices
    for j, lag in enumerate(CFG["lags"]):
        res, _ = evaluate(model, fs, x[:, j], only=[key])
        measure = res[key]
        D = absolute[:, j]
        B = block_mean(D, ref["comm"])
        B0 = block_mean(absolute[:, 0], ref["comm"])
        z = weights[:, j].sqrt()
        ds = torch.linalg.svdvals(z[:, :, 0]) - torch.linalg.svdvals(z[:, :, 1])
        deg0 = absolute[:, 0].sum(-2)
        deg = D.sum(-2)
        # Boundary agreement is measured by fitting each observed layer independently.
        aris = []
        for fam in weights[:, j]:
            aris.append(
                torch.stack(
                    [
                        adjusted_rand(communities(mat, 8, "directed", 315), ref["comm"])
                        for mat in fam.flatten(0, 1)
                    ]
                ).mean()
            )
        values = dict(
            TV=(rect[:, j, :, 0] - rect[:, j, :, 1]).abs().sum(-1).mean((1, 2)) / 2,
            neutral_displacement=(z - base_sqrt).square().sum(-1).mean((1, 2, 3)) / 2,
            edge_persistence=cosine_rows(D, absolute[:, 0]).mean(1),
            community_persistence=cosine_rows(B, B0).mean(1),
            rewrite_edge=cosine_rows(D[:, 0], D[:, 1]),
            rewrite_community=cosine_rows(B[:, 0], B[:, 1]),
            centrality_shift=deg.abs().mean((1, 2)),
            centrality_persistence=correlation(deg, deg0).mean(1),
            boundary_ari=torch.stack(aris),
            bridge_persistence=correlation(
                participation(weights[:, j], ref["comm"])[..., base_bridge],
                base_part[..., base_bridge],
            ).mean((1, 2)),
            spectral_rms=ds.square().mean((1, 2)).sqrt(),
            graph_accuracy=measure["accuracy"],
            graph_mse=measure["mse"],
            graph_cosine=measure["cosine"],
        )
        for k, v in values.items():
            data.setdefault(k, []).append(v)
        curve.append(
            dict(
                lag=lag,
                complete={k: estimate(v[complete], j) for k, v in values.items()},
                available={k: estimate(v[elig[:, j]], j) for k, v in values.items()},
            )
        )
    v = torch.stack(data["TV"], 1)
    ratio = v / v[:, :1].clamp_min(1e-20)
    train = complete & (torch.arange(len(fs), device=GPU) % 2 == 0)
    test = complete & ~train
    forecasts = {}
    if train.any() and test.any():
        t = tensor(CFG["lags"])
        decay = tensor([1, 2, 4, 8, 16, 32, 64, 128])
        exp = (-t / decay[:, None]).exp()
        power = (1 + t / 4).pow(-tensor([0.1, 0.25, 0.5, 1, 2])[:, None])
        pool = {
            "constant": torch.ones_like(t)[None],
            "training_lag_mean": ratio[train].mean(0, keepdim=True),
            "exponential": exp,
            "power": power,
            "persistent": torch.stack([a + (1 - a) * b for a in (0.25, 0.5, 0.75) for b in exp]),
            "two_scales": torch.stack(
                [0.5 * (a + b) for i, a in enumerate(exp) for b in exp[i + 1 :]]
            ),
        }
        for name, grid in pool.items():
            trainm = (
                (grid[:, None, 1:] - ratio[train, None, 1:].transpose(0, 1)).square().mean((1, 2))
            )
            best = int(trainm.argmin())
            err = (grid[best, 1:] - ratio[test, 1:]).square().mean(1)
            forecasts[name] = dict(
                test_mse=estimate(err), shape=grid[best].tolist(), train_mse=float(trainm[best])
            )
    checkpoint(
        OUT / "tables" / (model + "_lags.npz"),
        **{k: torch.stack(v, 1) for k, v in data.items()},
        eligible=elig,
    )
    return dict(
        assigned=len(fs),
        complete=int(complete.sum()),
        curves=curve,
        forecasts=forecasts,
        train=[f["id"] for f, b in zip(fs, train.tolist()) if b],
        test=[f["id"] for f, b in zip(fs, test.tolist()) if b],
    )


def run(args, device):
    put(OUT / "temporal.json", {m: series(m) for m in CFG["models"]})
