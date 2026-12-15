"""Observed-alphabet and conservative full-alphabet graph scores, in raw square-root coordinates."""

from .graph import *
from .statistics import estimate


def examine(m):
    fs, p, ok = load_cohort(m, "evaluation")
    ref = load_arrays(OUT / "calibration" / (m + ".npz"))
    fit = read(OUT / "calibration" / (m + ".json"))
    name = fit["choices"]["graph"].split(".")[0]
    op = ref["W_" + name]
    n = len(ref["a"])
    parts = ref["parts"]
    # Use unscaled transport on all response coordinates to define a full-alphabet statistic.
    # No neutral gain on an unknown completed response is assumed.
    bins = torch.stack([load_arrays(OUT / "core" / m / (f["id"] + ".npz"))["bins"] for f in fs])

    def reshape(z):
        return z.clamp_min(0).sqrt().reshape(len(fs), 2, 2, n, -1)

    named = reshape(p)
    tail = reshape(bins)
    obs = named[:, :, 0] - named[:, :, 1]
    coarse = tail[:, :, 0] - tail[:, :, 1]

    def spread(w, x):
        return torch.einsum("pts,frpsk->frptk", w, x[:, :, parts[:, 0]])

    def aligned(d):
        pred = spread(op, d)
        target = d.flip(1)[:, :, parts[:, 1]]
        return (pred * target).sum(-1).mean((1, 2, 3))

    def same_cue(law):
        z = law[..., :n].sqrt().reshape(-1, 2, 2, n, n)
        delta = z[:, :, 0] - z[:, :, 1]
        return (delta[:, 0] * delta[:, 1]).sum((-2, -1)) / n

    dev = load_arrays(OUT / "core" / m / "N000.npz")["p"]
    repeat = load_arrays(OUT / "precision" / m / "N000.npz")["alternate"]
    same_floor = max(1e-12, 4 * float((same_cue(dev) - same_cue(repeat)).abs().max()))
    same_score = same_cue(p)
    square = aligned(obs[..., :n])
    rect = aligned(obs)
    coarsened = rect + aligned(coarse)
    lo = torch.zeros_like(rect)
    hi = torch.zeros_like(rect)
    for sign, w in ((1, op.clamp_min(0)), (-1, (-op).clamp_min(0))):
        pos = spread(w, tail[:, :, 0])
        neg = spread(w, tail[:, :, 1])
        C = tail.flip(1)[:, :, 0, parts[:, 1]]
        D = tail.flip(1)[:, :, 1, parts[:, 1]]
        lower = -(pos * D + neg * C).sum(-1).mean((1, 2, 3))
        upper = (pos * C + neg * D).sum(-1).mean((1, 2, 3))
        lo += lower if sign > 0 else -upper
        hi += upper if sign > 0 else -lower
    lo += rect
    hi += rect
    assert (lo <= coarsened + 1e-12).all() and (hi >= coarsened - 1e-12).all()
    z = (p[..., :n].sum(-1)).mean(1)
    return dict(
        scale="Unscaled selected propagation operator in raw square-root coordinates; sum across response coordinates, average across directions, partitions and target cues.",
        same_cue_vector=dict(
            accuracy=estimate(accuracy(same_score[ok], same_floor)),
            margin=estimate(same_score[ok]),
            floor=same_floor,
        ),
        square=estimate(square[ok]),
        rectangle=estimate(rect[ok]),
        extra_named_contribution=estimate((rect - square)[ok]),
        coarse_bins=estimate(coarsened[ok]),
        lower=estimate(lo[ok]),
        upper=estimate(hi[ok]),
        assured_positive=int((lo[ok] > 0).sum()),
        assured_negative=int((hi[ok] < 0).sum()),
        conditional_n=int(ok.sum()),
        square_rectangle_sign_agreement=estimate((square[ok].sign() == rect[ok].sign()).double()),
        square_mass_by_cue=z[ok].mean(0).tolist(),
        square_mass_cue_quantiles=z[ok].mean(0).quantile(tensor([0, 0.25, 0.5, 0.75, 1])).tolist(),
    )


def run(args, device):
    put(OUT / "coverage.json", {m: examine(m) for m in CFG["models"]})
