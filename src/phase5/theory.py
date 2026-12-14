"""Exact binomial power and independent constructive tests of the partial-alphabet bounds."""

from .common import *


def run(args, device):
    rows = []
    for n in (64, 96, 112, 128, 144, 160):
        k = torch.arange(n + 1, device=GPU, dtype=torch.double)
        coef = torch.lgamma(tensor(n + 1)) - torch.lgamma(k + 1) - torch.lgamma(n - k + 1)

        def tail(p):
            return (
                (coef + k * tensor(p).log() + (n - k) * tensor(1 - p).log())
                .exp()
                .flip([0])
                .cumsum(0)
                .flip([0])
            )

        crit = int((tail(0.5) <= 0.0125).nonzero()[0])
        for p in (0.55, 0.60, 0.65, 0.70, 0.75):
            rows.append(
                dict(
                    n=n,
                    p=p,
                    critical_wins=crit,
                    statistical_power=float(tail(p)[crit]),
                    decision_power=float(tail(p)[max(crit, (3 * n + 4) // 5)]),
                )
            )
    gen = rng(121)
    mass = torch.rand(4096, 4, 7, device=GPU, generator=gen, dtype=torch.double)
    a, b, c, d = mass.sqrt().unbind(1)
    lo = -(a * d + b * c).sum(-1)
    hi = (a * c + b * d).sum(-1)

    def complete(index):
        law = torch.zeros(4096, 4, 7, 4, device=GPU, dtype=torch.double)
        for j, k in enumerate(index):
            law[:, j, :, k] = mass[:, j]
        return law

    def contribution(law):
        x, y, u, v = law.sqrt().unbind(1)
        return ((x - y) * (u - v)).sum((-2, -1))

    random = torch.rand(4096, 4, 7, 4, device=GPU, dtype=torch.double, generator=gen)
    inside = contribution(mass[..., None] * random / random.sum(-1, keepdim=True))
    errors = [
        float((contribution(complete(idx)) - end).abs().max())
        for idx, end in [([0, 1, 1, 0], lo), ([0, 1, 0, 1], hi)]
    ]
    assert max(errors) < 1e-12 and bool(((inside >= lo - 1e-13) & (inside <= hi + 1e-13)).all())
    put(
        OUT / "theory.json",
        dict(
            device=device,
            allocations=len(mass),
            bins=7,
            end_errors=errors,
            min_slack=float(torch.minimum(inside - lo, hi - inside).min()),
            power=rows,
        ),
    )
