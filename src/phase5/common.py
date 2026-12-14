"""Shared paths, pinned earlier instruments, and isolated CUDA tensor I/O."""

from phase3.common import (
    ROOT,
    GPU,
    read,
    put,
    tensor,
    torch,
    file_hash,
    checkpoint,
    load_arrays,
    write_rows,
    read_rows,
    dump_gz,
)
from phase4.common import CFG as ORIGINAL, digest
from phase4.statistics import coarsen, corr, cosine, h2, matching, holm

OUT = ROOT / "results/ada_associations_v5"
DATA = ROOT / "data/phase5"
CACHE = ROOT / ".local/phase5"
PREV = ROOT / "results/ada_associations_v4"
FIG = ROOT / "figures/phase5"
SEED = 529173
CORE = ORIGINAL["core"]
BASE = "07848489a85fb234f39bcad644b6cb89dead8dba"


def rng(offset=0):
    return torch.Generator(device=GPU).manual_seed(SEED + offset)


def tri(k):
    return torch.triu_indices(k, k, 1, device=GPU)


def rdm(p):
    z = coarsen(p).sqrt().flatten(-2)
    return (z.unsqueeze(-2) - z.unsqueeze(-3)).square().sum(-1) / (2 * p.shape[-2])


def upper(d):
    i, j = tri(d.shape[-1])
    return d[..., i, j]


def decomposition(p):
    """Input is two writers by two orders by cues by named responses."""
    z = coarsen(p).sqrt()
    return (z[0, 0] - z[0, 1]) * (z[1, 0] - z[1, 1]) / p.shape[-2]


def bounds(p, bins):
    named = decomposition(p)[..., :-1].sum()
    a, b, c, d = bins.clamp_min(0).sqrt().flatten(0, 1)
    return torch.stack(
        [named - (a * d + b * c).sum() / p.shape[-2], named + (a * c + b * d).sum() / p.shape[-2]]
    )
