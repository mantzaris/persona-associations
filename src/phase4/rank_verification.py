"""Enumerate adverse tail allocations on a probability lattice to validate the strict top-k criteria."""

from .common import *
from .theory import topk


def verify(device):
    total = 12
    masses = torch.arange(1, total + 1, device=GPU, dtype=torch.long)
    observed = torch.cartesian_prod(masses, masses, masses)
    observed = observed[
        (observed.sum(1) <= total)
        & (observed[:, 0] >= observed[:, 1])
        & (observed[:, 1] >= observed[:, 2])
    ]
    a = torch.arange(total + 1, device=GPU)
    allocations = torch.cartesian_prod(a, a, a, a)
    results = {}
    tested = 0
    for k in (1, 2):
        fixed_wins = open_wins = 0
        for tail in range(total + 1):
            p = observed[observed.sum(1) == total - tail]
            if not len(p):
                continue
            # Three named labels plus one novel label. All open-label extremizers fit on this support.
            extras = allocations[allocations.sum(1) == tail]
            full = torch.nn.functional.pad(p, (0, 1))[:, None, :] + extras[None, :, :]
            open_truth = (full[:, :, :k].amin(2) > full[:, :, k:].amax(2)).all(1)
            # Enumerate every split over two novel labels for the fixed registry.
            splits = torch.arange(tail + 1, device=GPU)
            hidden = torch.stack((splits, tail - splits), 1)
            worst = torch.maximum(p[:, k:].amax(1)[:, None], hidden.amax(1)[None, :])
            fixed_truth = (p[:, :k].amin(1)[:, None] > worst).all(1)
            # Use dyadic denominators for checking adversarial exact ties in the numerical instrument.
            # Add fixed mass to a permanently known leader to make a 16-unit law with the same integer tail.
            q = p.clone()
            q[:, 0] += 4
            expected_fixed, expected_open = topk(q.double() / 16, k)
            full[:, :, 0] += 4
            eq_open = (full[:, :, :k].amin(2) > full[:, :, k:].amax(2)).all(1)
            eq_fixed = (q[:, :k].amin(1)[:, None] > worst).all(1)
            assert torch.equal(expected_open, eq_open) and torch.equal(expected_fixed, eq_fixed)
            theoretical_f = (p[:, k - 1] > p[:, k]) & (p[:, k - 1] > tail)
            theoretical_o = p[:, k - 1] > p[:, k] + tail
            assert torch.equal(fixed_truth, theoretical_f) and torch.equal(open_truth, theoretical_o)
            fixed_wins += int(fixed_truth.sum())
            open_wins += int(open_truth.sum())
            tested += len(p) * (len(extras) + len(splits))
        assert 0 < open_wins <= fixed_wins < len(observed)
        results[str(k)] = dict(
            fixed_certified=fixed_wins, open_certified=open_wins, panels=len(observed)
        )
    put(
        OUT / "rank_verification.json",
        dict(
            device=device["device"],
            named_labels=3,
            integer_units=total,
            total_allocation_comparisons=tested,
            strict_ties=True,
            results=results,
        ),
    )
