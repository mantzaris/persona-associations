"""Whole-family intervals, discrete paired tests and prospective power on CUDA."""

from .common import *


def estimate(x, offset=0):
    x = x.double().flatten()
    n = len(x)
    if not n:
        return dict(n=0, mean=None, lo=None, hi=None, loo=None)
    ix = torch.randint(n, (CFG["bootstrap"], n), device=GPU, generator=generator(4300 + offset))
    ci = x[ix].mean(1).quantile(tensor([0.025, 0.975]))
    loo = (x.sum() - x) / (n - 1) if n > 1 else x
    return dict(
        n=n,
        mean=float(x.mean()),
        lo=float(ci[0]),
        hi=float(ci[1]),
        loo=[float(loo.min()), float(loo.max())],
    )


def sign_tail(diff):
    twice = (2 * diff).round().long()
    assert torch.allclose(twice.double(), 2 * diff) and int(twice.abs().max()) <= 2
    weights = twice[twice != 0].abs()
    # Under a random sign, each weight contributes either zero or itself to the positive mass.
    pmf = tensor([1.0])
    for w in weights.tolist():
        pmf = (torch.nn.functional.pad(pmf, (0, w)) + torch.nn.functional.pad(pmf, (w, 0))) / 2
    positive = int(twice.clamp_min(0).sum())
    return dict(
        p=float(pmf[positive:].sum().clamp_max(1)),
        positive=int((twice > 0).sum()),
        negative=int((twice < 0).sum()),
        ties=int((twice == 0).sum()),
        half_discordance=int((weights == 1).sum()),
        full_discordance=int((weights == 2).sum()),
    )


def holm(p):
    x = tensor(p)
    ix = x.argsort(stable=True)
    adjusted = (x[ix] * torch.arange(len(x), 0, -1, device=GPU)).cummax(0).values.clamp_max(1)
    out = x.clone()
    out[ix] = adjusted
    return out.tolist()


def validation_power(graph, baseline, null):
    """Conditional sensitivity from replaying validation triads, retaining paired dependence and ties."""
    d = torch.stack((graph - baseline, graph - null), 1)
    summaries = {
        k: dict(
            validation_gain=float(x.mean()),
            discordance=float((x != 0).double().mean()),
            half=float((x.abs() == 0.5).double().mean()),
        )
        for k, x in zip(("baseline", "null"), d.T)
    }
    g = generator(1682)
    n = CFG["evaluation"]
    idx = torch.randint(len(d), (10000, n), generator=g, device=GPU)
    sample = d[idx]
    # Exact tails for weight-one and weight-two signed outcomes using binomial survival functions.
    mass = torch.zeros(n + 1, n + 1, device=GPU, dtype=torch.double)
    mass[0, 0] = 1
    for j in range(1, n + 1):
        mass[j, :j] += 0.5 * mass[j - 1, :j]
        mass[j, 1 : j + 1] += 0.5 * mass[j - 1, :j]
    survival = torch.nn.functional.pad(mass.flip(1).cumsum(1).flip(1), (0, 1))

    def probabilities(x):
        twice = (2 * x).round().long()
        h = (twice.abs() == 1).sum(1)
        f = (twice.abs() == 2).sum(1)
        pos = twice.clamp_min(0).sum(1)
        i = torch.arange(n + 1, device=GPU)
        required = ((pos[:, None] - i + 1) // 2).clamp(0, n + 1)
        return (mass[h] * survival[f[:, None], required]).sum(1)

    tails = torch.stack([probabilities(x) for x in sample.unbind(2)], 1)
    accept = (tails <= 0.0125) & (sample.mean(1) >= CFG["practical_h2"])
    return dict(
        validation_n=len(d),
        assumed_eligible=n,
        paired=summaries,
        joint_conditional_power=float(accept.all(1).double().mean()),
        definition="Replays the empirical validation triads at n=160, first-step Holm .0125, both gains at least .03. Optimistic after model selection and unstable with a small validation cohort.",
    )


def power():
    # Effects are accuracy gains. The probabilities of +1 and -1 differ by the gain.
    tables = []
    g = generator(922)
    for n in (100, 144, 160, 192, 240, 320):
        k = torch.arange(n + 1, device=GPU, dtype=torch.double)
        tail = torch.full((n + 1, n + 1), 1.0, device=GPU, dtype=torch.double)
        for d in range(1, n + 1):
            j = k[: d + 1]
            pm = (
                torch.lgamma(tensor(d + 1))
                - torch.lgamma(j + 1)
                - torch.lgamma(d - j + 1)
                - d * tensor(2.0).log()
            ).exp()
            tail[d, : d + 1] = pm.flip(0).cumsum(0).flip(0)
        for discord in (0.12, 0.25, 0.4):
            for gain in (0.03, 0.06, 0.10):
                u = torch.rand(10000, n, device=GPU, generator=g, dtype=torch.double)
                wins = (u < (discord + gain) / 2).sum(1)
                ds = (u < discord).sum(1)
                ok = (tail[ds, wins] <= 0.0125) & ((2 * wins - ds) / n >= 0.03)
                tables.append(
                    dict(n=n, discordance=discord, gain=gain, power=float(ok.double().mean()))
                )
    return tables
