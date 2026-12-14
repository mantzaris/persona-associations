"""Sharp finite-observation bounds; every numerical operation uses the isolated GPU."""

from .common import *


def components(p, q):
    diff = p - q
    return diff.clamp_min(0).sum(-1), (-diff).clamp_min(0).sum(-1)


def measures(p, q, b=None, c=None):
    r = 1 - p.sum(-1)
    s = 1 - q.sum(-1)
    assert min(float(r.min()), float(s.min())) >= -2e-12
    # Below-machine-roundoff guards apply only after the conservation assertion.
    r = r.clamp_min(0)
    s = s.clamp_min(0)
    g, l = components(p, q)
    d = g + l
    aff = (p * q).sqrt().sum(-1)
    result = dict(
        tv=(d + (r - s).abs()) / 2,
        upper=(d + r + s) / 2,
        R=torch.minimum(g, l),
        H2=(1 - aff - (r * s).sqrt()).clamp_min(0),
        H2_upper=1 - aff,
        mass_p=1 - r,
        mass_q=1 - s,
    )
    if b is not None:
        assert c is not None and min(float(b.min()), float(c.min())) >= -2e-12
        assert (b.sum(-1) - r).abs().max() < 3e-12 and (c.sum(-1) - s).abs().max() < 3e-12
        result.update(
            prefix_tv=(d + (b - c).abs().sum(-1)) / 2,
            prefix_H2=(1 - aff - (b.clamp_min(0) * c.clamp_min(0)).sqrt().sum(-1)).clamp_min(0),
        )
    return result


def topk(p, k):
    z = p.sort(-1, descending=True).values
    tail = (1 - z.sum(-1)).clamp_min(0)
    kth = z[..., k - 1]
    next_ = z[..., k] if z.shape[-1] > k else torch.zeros_like(kth)
    return (kth > torch.maximum(next_, tail)), (kth > next_ + tail)


def compatible_strength(p, q, weights, b=None, c=None, lo=0.0, hi=1.0):
    estimate = ((p - q) * weights).sum(-1)
    if b is None:
        b = (1 - p.sum(-1))[..., None]
        c = (1 - q.sum(-1))[..., None]
    return estimate + (b * lo - c * hi).sum(-1), estimate + (b * hi - c * lo).sum(-1)


def theory(args, device):
    generator = torch.Generator(device=GPU).manual_seed(SEED)
    p = torch.rand((512, 18), generator=generator, device=GPU, dtype=torch.double)
    q = torch.rand((512, 18), generator=generator, device=GPU, dtype=torch.double)
    p = p / p.sum(1, keepdim=True)
    q = q / q.sum(1, keepdim=True)
    a, z = p[:, :6], q[:, :6]
    b, c = (p[:, 6:].reshape(-1, 4, 3).sum(-1), q[:, 6:].reshape(-1, 4, 3).sum(-1))
    m = measures(a, z, b, c)
    x = torch.cat((a, b), 1)
    y = torch.cat((z, c), 1)
    # Align the two residuals in one atom per cylinder, or place them in two disjoint atoms.
    xa = torch.cat((a, b, b * 0), 1)
    ya = torch.cat((z, b * 0, c), 1)
    errs = {
        "lower_tv": (m["prefix_tv"] - 0.5 * (x - y).abs().sum(1)).abs(),
        "upper_tv": (m["upper"] - 0.5 * (xa - ya).abs().sum(1)).abs(),
        "lower_H2": (m["prefix_H2"] - (1 - (x * y).sqrt().sum(1))).abs(),
        "upper_H2": (m["H2_upper"] - (1 - (xa * ya).sqrt().sum(1))).abs(),
        "R_identity": (m["R"] - ((a - z).abs().sum(1) - (a.sum(1) - z.sum(1)).abs()) / 2).abs(),
    }
    true = 0.5 * (p - q).abs().sum(1)
    assert (
        (m["tv"] <= m["prefix_tv"] + 1e-12).all()
        and (m["prefix_tv"] <= true + 1e-12).all()
        and (true <= m["upper"] + 1e-12).all()
    )
    w = torch.linspace(0, 1, 6, device=GPU, dtype=torch.double)
    low, high = compatible_strength(a, z, w, b, c)
    wa = torch.cat((w, torch.ones(4, device=GPU), torch.zeros(4, device=GPU)))
    wb = torch.cat((w, torch.zeros(4, device=GPU), torch.ones(4, device=GPU)))
    errs["upper_strength"] = (high - ((xa - ya) * wa).sum(1)).abs()
    errs["lower_strength"] = (low - ((xa - ya) * wb).sum(1)).abs()
    # Adversarial tails for top-k: allocate all residual to one new label, or to named k+1.
    for k in (1, 2, 3):
        fixed, opened = topk(a, k)
        v = a.sort(-1, descending=True).values
        tail = 1 - a.sum(-1)
        assert torch.equal(fixed, (v[:, k - 1] > v[:, k]) & (v[:, k - 1] > tail))
        assert torch.equal(opened, v[:, k - 1] > v[:, k] + tail)
    e = {k: float(v.max()) for k, v in errs.items()}
    assert max(e.values()) < 1e-12
    put(
        OUT / "theory_checks.json",
        dict(
            seed=SEED,
            examples=512,
            known_atoms=6,
            residual_regions=4,
            other_atoms_per_region=3,
            device=device["device"],
            maximum_absolute_errors=e,
            mean_plain_width=float((m["upper"] - m["tv"]).mean()),
            mean_refined_width=float((m["upper"] - m["prefix_tv"]).mean()),
        ),
    )
    print("512 constructive distributions and both extremal completions passed", e)
