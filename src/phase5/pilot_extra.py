"""Prospective H2 sensitivity simulation and additional checkpoint memory inventory."""

import json
from pathlib import Path
from .common import *
from .decoding import unit


def run(args, device):
    gen = rng(1182)
    out = []
    # Independent five-dimensional centered geometry features with a shared schedule.
    for n in (128, 160):
        for signal in (0.0, 0.05, 0.10, 0.20, 0.40):
            nsim = 400
            wins = 0
            mean = []
            for j in range(0, nsim, 40):
                x = torch.randn(40, n, 6, device=GPU, generator=gen, dtype=torch.double)
                e = torch.randn(x.shape, device=GPU, generator=gen, dtype=x.dtype)
                common = tensor([-0.2, 0.15, 0.05, -0.1, 0.2, -0.1])
                a = unit(x + common)
                b = unit(signal * x + (1 - signal**2) ** 0.5 * e + common)
                paired = (a * b).sum(-1)
                observed = paired.mean(1)
                # Test at the first Holm step, in sixteen balanced schedule strata.
                null = torch.zeros(40, 399, device=GPU, dtype=torch.double)
                for s in range(16):
                    li = torch.arange(s, n, 16, device=GPU)
                    k = len(li)
                    mat = a[:, li] @ b[:, li].transpose(-2, -1)
                    p = torch.rand(40, 399, k, device=GPU, generator=gen).argsort(-1)
                    null += (
                        mat[
                            torch.arange(40, device=GPU)[:, None, None], torch.arange(k, device=GPU), p
                        ].sum(-1)
                        / n
                    )
                pp = (1 + (null >= observed[:, None]).sum(1)) / 400
                from .inference import exact

                signs = tensor([exact(v)["p"] for v in paired])
                wins += int(((pp <= 0.0125) & (signs <= 0.0125) & (observed > 0)).sum())
                mean.extend(observed.tolist())
            out.append(
                dict(
                    n=n,
                    latent_signal=signal,
                    simulations=nsim,
                    permutations_each=399,
                    mean_r=float(tensor(mean).mean()),
                    decision_fraction=wins / nsim,
                )
            )
    rev = {}
    for path in [
        ROOT / ".local/models" / k for k in ("7B", "phi-review", "nemo", "qwen-review", "1.5B")
    ]:
        if not path.is_dir():
            continue
        shapes = []
        for f in sorted(path.glob("*.safetensors")):
            with f.open("rb") as fp:
                sz = int.from_bytes(fp.read(8), "little")
                header = json.loads(fp.read(sz))
            for k, v in header.items():
                if k != "__metadata__":
                    shapes.append(v["shape"])
        if shapes:
            nmax = max(map(len, shapes))
            n = tensor([s + [1] * (nmax - len(s)) for s in shapes], torch.long).prod(-1).sum()
            rev[path.name] = dict(
                stored_parameters=int(n),
                fp32_weight_MiB=float(n.double() * 4 / 2**20),
                files=len(list(path.glob("*.safetensors"))),
            )
    put(
        OUT / "calibration/design_sensitivity.json",
        dict(
            geometry_power=out,
            checkpoint_inventory=rev,
            note="Illustrative Gaussian correlations among centered RDM features; simulation does not require those features to form a Euclidean distance matrix. Two fixed writers and equal strata, no exclusion.",
            device=device,
        ),
    )
