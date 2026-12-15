"""Sample and measurement costs of frozen architectures across historical training-panel sizes."""

from .common import *
from .inference import cohort
from .observer import split_views, learned_transport, ridge, measures, direction
from .compression import cos
from .populations import canonical, hard


def record(c, e, mse, idx):
    angles = torch.stack(c)
    ac = direction(angles, 1e-6)
    per = ac.mean(0)
    flags = ac != 0.5
    return dict(
        accuracy=summary(per, idx),
        mean_angle=summary(angles.mean(0), idx),
        energy=float(torch.stack(e).mean()),
        mse=float(torch.stack(mse).mean()),
        scale=1.0,
        tolerance=1e-6,
        ties=int((~flags).sum()),
        conditional=float(ac[flags].mean()) if flags.any() else None,
        individual_draw_accuracy=ac.mean(1).tolist(),
    )


def model(m, stage):
    _, p, ok, sp = old(m)
    all_d = contrast(p)
    if stage == "fresh":
        q, e = cohort(m, "core", read(OUT / "design.json")["assigned"])
        d = contrast(q)[e]
    else:
        d = all_d[sp["test"] & ok]
    ref = load_arrays(V6 / "calibration" / (m + ".npz"))
    pop = load_arrays(OUT / "population" / (m + ".npz"))
    book = load_arrays(OUT / "observers" / (m + ".npz"))
    spec = read(OUT / "observers.json")["models"][m]
    cfg = spec["methods"][spec["choices"]["population"].split(".")[0]]
    u, v = [pop[cfg["basis_key"] + "_" + x] for x in ("u", "v")]
    gs = book["source_gain_scaled"]
    gt = book["target_gain_scaled"]
    part = book["parts"]
    source, target = split_views(d, part)
    x, y = split_views(all_d, part)
    train = torch.where(sp["train"] & ok)[0]
    rows = []
    available = len(train)
    r_word = spec["methods"][spec["choices"]["conventional"].split(".")[0]]["k"]
    for n in (12, 24, 48, available):
        fits = {key: ([], [], []) for key in ("word", "population")}
        for j in range(1 if n == available else 8):
            sample = (
                train[
                    torch.randperm(available, device=GPU, generator=rng(6100 + j))[:n]
                ]
                if n < available
                else train
            )
            for key in fits:
                if key == "word":
                    l, r = ridge(x[sample] / gs, y[sample] / gt, r_word)
                else:
                    l, r = learned_transport(
                        u, v, part, x[sample], y[sample], gs, gt, cfg["rank"]
                    )
                z = torch.einsum("frpi,pik->frpk", (source / gs).flatten(-2), l)
                pred = torch.einsum("frpk,pki->frpi", z, r).reshape_as(source) * gt
                res = measures(pred, target)
                for dest, vv in zip(
                    fits[key],
                    (
                        res["cos"],
                        res["energy"],
                        res["target"] + res["energy"] - 2 * res["dot"],
                    ),
                ):
                    dest.append(vv)
        for key, val in fits.items():
            rows.append(
                dict(
                    model=m,
                    cohort=stage,
                    method=key,
                    training_families=n,
                    training_neutrals=3,
                    **record(*val, 214),
                )
            )
    for n in (1, 2, 3):
        q, ix, inv = canonical(prob(ref["neutrals"][:n].mean(0)), WORDS)
        u, v, *_ = hard(q, 8, 501)
        u, v = u[inv], v[inv]
        oz = u / u.sum(0).sqrt()
        iz = v / v.sum(0).sqrt()
        projection = oz @ (oz.T @ d @ iz) @ iz.T
        c = cos(projection.flatten(2), d.flip(1).flatten(2)).mean(1)
        rows.append(
            dict(
                model=m,
                cohort=stage,
                method="co_dc8_same_cue",
                training_families=0,
                training_neutrals=n,
                **record(
                    [c],
                    [projection.square().mean((1, 2, 3))],
                    [(projection - d.flip(1)).square().mean((1, 2, 3))],
                    215,
                ),
            )
        )
    return rows


def run(args, device):
    stage = args[0] if args else "archive"
    rows = [r for m in MODELS for r in model(m, stage)]
    rows_csv("training_size_" + stage + ".csv", rows)
    put(
        OUT / ("efficiency_" + stage + ".json"),
        dict(
            device=device,
            rows=rows,
            design="Held families remain fixed. Each training-size point reports whole-family intervals after averaging eight development-only training subsets, or one complete panel.",
        ),
    )
