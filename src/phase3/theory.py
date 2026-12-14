"""Coarsening identities and sharp identified intervals on a common named support."""

from .common import *


def closure(p):
    m = p.sum(-1, keepdim=True)
    return p / m.clamp_min(1e-300)


def tv_bounds(p, q):
    residual_p = (1 - p.sum(-1)).clamp_min(0)
    residual_q = (1 - q.sum(-1)).clamp_min(0)
    named = (p - q).abs().sum(-1)
    return (named + (residual_p - residual_q).abs()) / 2, (named + residual_p + residual_q) / 2


def hellinger_bounds(p, q):
    affinity = (p * q).sqrt().sum(-1)
    tail = ((1 - p.sum(-1)).clamp_min(0) * (1 - q.sum(-1)).clamp_min(0)).sqrt()
    return (1 - affinity - tail).clamp_min(0), (1 - affinity).clamp_min(0)


def leader_certificates(p):
    first, second = p.topk(2, dim=-1).values.unbind(-1)
    remaining = (1 - p.sum(-1)).clamp_min(0)
    fixed = (first > second) & (first > remaining)
    flexible = first - second > remaining
    return torch.stack((fixed, flexible), dim=-1)


def js(p, q):
    m = (p + q) / 2
    return (
        torch.special.xlogy(p, p / m.clamp_min(1e-300)).sum(-1)
        + torch.special.xlogy(q, q / m.clamp_min(1e-300)).sum(-1)
    ) / 2


def explain(p, q):
    # Shared complete-event array. Adding a candidate never reevaluates the existing logits.
    wp, wq = closure(p), closure(q)
    lp, lq = p.clamp_min(1e-300).log(), q.clamp_min(1e-300).log()
    conditional = wp.clamp_min(1e-300).log() - wq.clamp_min(1e-300).log()
    mass_term = (p.sum(-1).log() - q.sum(-1).log())[:, None]
    delta = lp - lq
    lo, hi = tv_bounds(p, q)
    hl, hu = hellinger_bounds(p, q)
    aug = lambda a: torch.cat((a, (1 - a.sum(-1, keepdim=True)).clamp_min(0)), -1)
    certificate = leader_certificates(torch.cat((p, q))).double().mean(0)
    return dict(
        fixed_event_leader_certified=float(certificate[0]),
        expanded_spelling_leader_certified=float(certificate[1]),
        log_identity_error=float((conditional - delta + mass_term).abs().max()),
        tv_lower_mean=float(lo.mean()),
        tv_upper_mean=float(hi.mean()),
        identified_width_mean=float((hi - lo).mean()),
        hellinger2_lower=float(hl.mean()),
        hellinger2_upper=float(hu.mean()),
        closure_only_rms=float(mass_term.square().mean().sqrt()),
        common_clr_rms=float((delta - delta.mean(-1, keepdim=True)).square().mean().sqrt()),
        js_with_other=float(js(aug(p), aug(q)).mean()),
        conditional_js=float(js(wp, wq).mean()),
    )


def synthetic():
    p = tensor([[0.2, 0.3]])
    q = tensor([[0.1, 0.2]])
    lo, hi = tv_bounds(p, q)
    reachlo = 0.5 * (tensor([0.2, 0.3, 0.5, 0]) - tensor([0.1, 0.2, 0.7, 0])).abs().sum()
    reachhi = 0.5 * (tensor([0.2, 0.3, 0.5, 0]) - tensor([0.1, 0.2, 0, 0.7])).abs().sum()
    assert abs(float(reachlo - lo)) < 1e-12 and abs(float(reachhi - hi)) < 1e-12
    hl, hu = hellinger_bounds(p, q)
    close = 1 - (tensor([0.2, 0.3, 0.5, 0]) * tensor([0.1, 0.2, 0.7, 0])).sqrt().sum()
    far = 1 - (tensor([0.2, 0.3, 0.5, 0]) * tensor([0.1, 0.2, 0, 0.7])).sqrt().sum()
    assert abs(float(close - hl)) < 1e-12 and abs(float(far - hu)) < 1e-12
    examples = tensor([[0.54, 0.14], [0.37, 0.33], [0.29, 0.20], [0.5, 0.5]])
    assert leader_certificates(examples).tolist() == [
        [True, True],
        [True, False],
        [False, False],
        [False, False],
    ]
    return dict(
        TV_lower=float(lo),
        TV_upper=float(hi),
        coincident_tail=float(reachlo),
        disjoint_tail=float(reachhi),
        H2_lower=float(hl),
        H2_upper=float(hu),
        H2_coincident=float(close),
        H2_disjoint=float(far),
    )
