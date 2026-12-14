"""GPU fixtures for the additive contrast, incomplete alphabets and anonymous recovery."""

import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from persona_associations.device import isolate


def test_recovery_contract():
    device = isolate()
    assert device["device_id"] == "02fceae24e39"
    from phase5.common import (
        tensor,
        torch,
        rdm,
        decomposition,
        matching,
        h2,
        bounds,
        GPU,
        rng,
    )
    from phase5.decoding import evaluate, solve_geometry, permutations, bit_interval

    p = torch.rand(2, 2, 5, 7, device=GPU, generator=rng(14), dtype=torch.double) / 20
    a, b, c, d = p.flatten(0, 1)
    assert abs(decomposition(p).sum() - matching(a, b, c, d, h2)) < 1e-14
    other = 1 - p.sum(-1, keepdim=True)
    l, u = bounds(p, other)
    assert l <= decomposition(p).sum() <= u
    obs = torch.rand(4, 5, 7, device=GPU, generator=rng(734), dtype=torch.double) / 20
    for s in (9, 11, 27):
        scores = evaluate(obs, obs, s, 0.01)
        assert scores["D1"] == scores["D2_exact"] == scores["D3_exact"] == 1
    assert evaluate(obs[:2], obs[:2], 7, 0.01)["D3_exact"] == 0.5
    zero = bit_interval(dict(mean=0.0, n=24), 40320)
    assert (
        zero["lo"] == 0
        and abs(zero["family_accuracy_interval"][1] - (1 - 0.025 ** (1 / 24))) < 1e-12
    )
    perfect = bit_interval(dict(mean=1.0, n=24), 2)
    assert abs(perfect["family_accuracy_interval"][0] - 0.025 ** (1 / 24)) < 1e-12
    assert len(
        solve_geometry(torch.eye(4, device=GPU), torch.eye(4, device=GPU))
    ) == len(permutations(4))


if __name__ == "__main__":
    test_recovery_contract()
    print("GPU recovery fixtures passed")
