"""Select calibration operands on development and validation families exclusively."""

from .cohort import Family
from .design import CFG, PRIMARY
from .decoding import distances, unit
from .common import *


def text_data():
    data = load_arrays(OUT / "text/features.npz")
    meta = read(OUT / "text/features.json")
    return data, {tuple(k): i for i, k in enumerate(meta["rows"])}


def run(args, device):
    fs = read(DATA / "families.json")
    text, idx = text_data()
    fit = {}
    meta = {}
    for m in ("qwen", "phi"):
        dev = [Family(m, f) for f in fs[:8]]
        val = [Family(m, f) for f in fs[8:16]]
        devp = torch.stack([g.get() for g in dev])
        schedule = unit(upper(rdm(devp))).mean(0)
        delta = coarsen(devp).sqrt()
        dy = (delta[:, :, 0] - delta[:, :, 1]).flatten(0, 1).flatten(1)

        def xx(group):
            return torch.stack(
                [
                    text["predictor"][idx[g.f["id"], r, "AB"]]
                    - text["predictor"][idx[g.f["id"], r, "BA"]]
                    for g in group
                    for r in (0, 1)
                ]
            )

        x = xx(dev)
        scale = x.square().mean(0).sqrt().clamp_min(0.005)
        x = x / scale
        sv = torch.eye(len(x), device=GPU, dtype=torch.double)
        vx = xx(val) / scale
        pd = coarsen(torch.stack([g.get() for g in val])).sqrt()
        vy = (pd[:, :, 0] - pd[:, :, 1]).flatten(0, 1).flatten(1)
        coef = [x.T @ torch.linalg.solve(x @ x.T + l * sv, dy) for l in (0.1, 1.0, 10.0, 100.0)]
        loss = torch.stack([(vx @ w - vy).square().mean() for w in coef])
        sel = int(loss.argmin())
        z = torch.stack([distances(g.get()[1], g.get()[0]) for g in val])
        unit_scale = torch.stack([distances(*g.get()).mean() for g in dev]).median().clamp_min(1e-8)
        temperatures = unit_scale * tensor([0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1000.0])
        losses = torch.stack(
            [-(-z / t).log_softmax(-1).diagonal(dim1=-2, dim2=-1).mean() for t in temperatures]
        )
        temp = float(temperatures[losses.argmin()])
        info = read(OUT / "precision" / (m + "_P000.json"))
        fit.update({m + "_coef": coef[sel], m + "_scale": scale, m + "_schedule": schedule})
        radii = devp.mean((0, 1, 2))
        # Development-only community assignment on aligned response labels.
        menus = dev[0].meta["menus"]
        names = sorted({w for menu in menus for w in menu})
        matrix = torch.zeros(len(CORE), len(names), device=GPU, dtype=torch.double)
        ids = []
        for j, menu in enumerate(menus):
            ii = [names.index(w) for w in menu]
            matrix[j, ii] = radii[j, : len(ii)]
            ids.append(ii + [0] * (radii.shape[-1] - len(ii)))
        fit.update(
            {
                m + "_rect": tensor(ids, torch.long),
                m + "_communities": matrix.argmax(0),
                m + "_baseline": devp.mean((0, 1, 2)),
            }
        )
        pos = text["cue_similarity"][:8, :6]
        meta[m] = dict(
            development=len(dev),
            validation=len(val),
            natural_development=sum(g.eligible() for g in dev),
            natural_validation=sum(g.eligible() for g in val),
            seconds_per_core_row=float(
                tensor([g.meta["seconds"] / len(g.meta["rows"]) for g in dev]).median()
            ),
            peak_mib=max(g.meta["peak_mib"] for g in dev),
            temperature=temp,
            ridge=[0.1, 1.0, 10.0, 100.0][sel],
            precision=info,
            distinct_named_words=names,
            distant_threshold=float(pos.median()),
            validation_cross_entropy_nats=float(losses.min()),
            device=device,
        )
    checkpoint(OUT / "calibration/weights.npz", **fit)
    put(OUT / "calibration/fit.json", meta)
