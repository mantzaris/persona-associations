"""Shared storage, numerical precision and registered physical-device conventions."""

from phase5.common import (
    ROOT,
    GPU,
    tensor,
    torch,
    read,
    put,
    checkpoint,
    load_arrays,
    file_hash,
    digest,
)
from phase4.common import CFG as INSTRUMENT

DATA = ROOT / "data/phase6"
OUT = ROOT / "results/ada_associations_v6"
CACHE = ROOT / ".local/phase6"
FIG = ROOT / "figures/phase6"
CFG = read(ROOT / "configs/phase6.json")


def generator(offset=0):
    return torch.Generator(device=GPU).manual_seed(CFG["seed"] + offset)
