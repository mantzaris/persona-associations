"""Statistical units are complete topic pairs. All resampling and linear algebra are CUDA native."""

from .common import *


def stat(x):
    x = torch.as_tensor(x, dtype=torch.double, device=GPU).flatten()
    if len(x) == 0:
        return dict(
            n=0, mean=None, median=None, lo=None, hi=None, positive=None, sign_p=None, flip_p=None
        )
    gen = torch.Generator(device=GPU).manual_seed(SEED)
    idx = torch.randint(len(x), (10000, len(x)), device=GPU, generator=gen)
    ci = x[idx].mean(1).quantile(tensor([0.025, 0.975]))
    valid = x[x != 0]
    wins = (valid > 0).sum()
    if len(valid):
        k = torch.arange(int(wins), len(valid) + 1, dtype=torch.double, device=GPU)
        n = tensor(len(valid))
        logpmf = (
            torch.lgamma(n + 1)
            - torch.lgamma(k + 1)
            - torch.lgamma(n - k + 1)
            - n * torch.log(tensor(2.0))
        )
        signp = logpmf.exp().sum().clamp_max(1)
    else:
        signp = tensor(1.0)
    if len(x) <= 14:
        patterns = torch.arange(2 ** len(x), device=GPU)[:, None]
        flips = 2 * ((patterns >> torch.arange(len(x), device=GPU)) & 1) - 1
        flip = ((flips * x).sum(1) >= x.sum() - 1e-14).double().mean()
    else:
        flips = torch.randint(2, (16384, len(x)), device=GPU, generator=gen) * 2 - 1
        flip = (1 + ((flips * x).sum(1) >= x.sum() - 1e-14).sum()) / 16385
    leave = (x.sum() - x) / (len(x) - 1) if len(x) > 1 else x
    return dict(
        n=len(x),
        mean=float(x.mean()),
        median=float(x.quantile(0.5)),
        lo=float(ci[0]),
        hi=float(ci[1]),
        positive=float(((x > 0).double() + 0.5 * (x == 0)).mean()),
        sign_p=float(signp),
        flip_p=float(flip),
        leave_one_out_mean=[float(leave.min()), float(leave.max())],
    )


def holm(p):
    x = tensor(p)
    order = x.argsort(stable=True)
    m = len(p)
    adj = (x[order] * torch.arange(m, 0, -1, device=GPU)).cummax(0).values.clamp_max(1)
    result = torch.empty_like(adj)
    result[order] = adj
    return result.tolist()


def cosine(a, b):
    x = a.flatten()
    y = b.flatten()
    return (x @ y) / (x.norm() * y.norm()).clamp_min(1e-15)


def corr(a, b):
    return cosine(a - a.mean(), b - b.mean())


def coarsen(p):
    r = 1 - p.sum(-1, keepdim=True)
    assert r.min() >= -2e-12
    return torch.cat((p, r.clamp_min(0)), -1)


def h2(a, b):
    return ((coarsen(a).sqrt() - coarsen(b).sqrt()).square().sum(-1) / 2).mean()


def matching(a, b, c, d, dist):
    return dist(a, d) + dist(b, c) - dist(a, c) - dist(b, d)


def power():
    gen = torch.Generator(device=GPU).manual_seed(SEED + 89)
    records = []
    for n in (12, 16, 24, 32):
        k = torch.arange(n + 1, device=GPU, dtype=torch.double)
        logcomb = torch.lgamma(tensor(n + 1)) - torch.lgamma(k + 1) - torch.lgamma(n - k + 1)
        tails = (logcomb - n * torch.log(tensor(2.0))).exp().flip(0).cumsum(0).flip(0)
        critical = int((tails <= 0.05 / 6).nonzero()[0])
        for prob in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
            draws = torch.rand(12000, n, device=GPU, generator=gen) < prob
            lp = logcomb + k * torch.log(tensor(prob)) + (n - k) * torch.log(tensor(1 - prob))
            records.append(
                dict(
                    n=n,
                    positive_probability=prob,
                    holms_first_critical_wins=critical,
                    analytic=float(lp[critical:].exp().sum()),
                    simulated=float((draws.sum(1) >= critical).double().mean()),
                )
            )
    return records
