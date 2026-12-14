"""Opposite-rewrite directed hidden-to-network regressions with unseen topics and cues."""

from .common import *
from .inference import delta
from persona_associations.graphs import residual


def parts(data, layer, train):
    v = read(OUT / "vocabulary.json")
    indices = tensor([v["targets"].index(c) for c in v["core"]], torch.long)
    subset = torch.arange(len(indices), device=GPU)
    subset = subset[subset % 3 != 0] if train else subset[subset % 3 == 0]
    y = residual(delta(data["logp"])[..., subset, :][..., indices[subset]]).flip([2])
    h = torch.nn.functional.normalize(data["cues"][..., layer, :, 0, :6][..., subset, :], dim=-1)
    features = torch.einsum("...ia,...jb->...ijab", h, h)
    features = delta(features)
    return y, features


def selectors(n):
    return ~torch.eye(n, dtype=torch.bool, device=GPU)


def fit(data):
    frozen = {}
    for layer in range(4):
        y, f = parts(data, layer, True)
        mask = selectors(y.shape[-1])
        target = y[..., mask].reshape(-1)
        for name, z in (("directed", f), ("symmetric", (f + f.transpose(-1, -2)) / 2)):
            x = z[..., mask, :, :].reshape(-1, 36)
            # Ridge operates on a fixed six-dimensional projected cue vector.
            frozen[f"geometry_{layer}_{name}"] = torch.linalg.solve(
                x.T @ x + 0.1 * torch.eye(36, device=GPU, dtype=x.dtype), x.T @ target
            )
    return frozen


def evaluate(data, weights):
    rows = []
    detailed = {}
    for layer in range(4):
        y, f = parts(data, layer, False)
        mask = selectors(y.shape[-1])
        target = y[..., mask]
        errs = {}
        for name, z in (("directed", f), ("symmetric", (f + f.transpose(-1, -2)) / 2)):
            x = z[..., mask, :, :].flatten(-2)
            pred = x @ weights[f"geometry_{layer}_{name}"]
            errs[name] = (target - pred).square().mean((1, 2, 3))
        cos = delta(data["cosine"][..., layer, ::3, ::3])[..., mask]
        denom = cos.square().sum((1, 2, 3)).sqrt() * target.square().sum((1, 2, 3)).sqrt()
        cosine_alignment = (cos * target).sum((1, 2, 3)) / denom.clamp_min(1e-14)
        base = target.square().mean((1, 2, 3))
        sym = (y + y.transpose(-1, -2)) / 2
        symfrac = (sym.square().sum((-1, -2)) / y.square().sum((-1, -2)).clamp_min(1e-18)).mean((1, 2))
        detailed[layer] = dict(
            zero=boot(base),
            directed_gain=boot(base - errs["directed"]),
            symmetric_gain=boot(base - errs["symmetric"]),
            directed_over_symmetric=boot(errs["symmetric"] - errs["directed"]),
            symmetric_energy=boot(symfrac),
            full_cosine_alignment=boot(cosine_alignment),
        )
        for fam, bb, dd, ss in zip(
            data["ids"], base.tolist(), errs["directed"].tolist(), errs["symmetric"].tolist()
        ):
            rows.append(dict(family=fam, layer=layer, zero=bb, directed=dd, symmetric=ss))
    return detailed, rows
