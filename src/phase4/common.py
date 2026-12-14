"""I/O and explicit device bindings shared with the earlier phases."""

import hashlib
import json
from pathlib import Path
import torch
from persona_associations.io import ROOT, atomic_json as put, file_hash, write_rows, read_rows
from phase2.blocks import checkpoint, load_arrays
from phase2.common import dump_gz
from phase3.common import tensor, read, GPU

OUT = ROOT / "results/ada_associations_v4"
PRIOR = ROOT / "results/ada_associations_v3"
DATA = ROOT / "data/phase4"
FIG = ROOT / "figures/phase4"
CACHE = ROOT / ".local/phase4"
CFG = read(ROOT / "configs/phase4.json")
SEED = CFG["seed"]


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def seed(label):
    return int(digest([SEED, label])[:12], 16)


def uid(i):
    return f"F{i:02}"


def families(split, name="qwen"):
    return [f for f in read(DATA / "families.json") if f["split"] == split][
        : ({"development": 4, "validation": 2, "evaluation": 8}[split] if name == "nemo" else 100)
    ]


def finite(x):
    return float(x) if torch.isfinite(x) else None
