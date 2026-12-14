import gzip
import io
import json
from pathlib import Path
import torch
from persona_associations.io import ROOT, atomic_json, file_hash, read_rows, write_rows
from phase2.blocks import checkpoint, load_arrays
from phase2.common import dump_gz

P2 = ROOT / "results/ada_associations_v2"
OUT = ROOT / "results/ada_associations_v3"
CACHE = ROOT / ".local/phase3"
FIG = ROOT / "figures/phase3"
GPU = "cuda:0"
SEED = 890713


def read(p):
    return json.loads(Path(p).read_text())


def put(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(p, data)


def tensor(x, dtype=torch.double):
    return torch.as_tensor(x, device=GPU, dtype=dtype)


def counts(items):
    labels = sorted(set(items))
    if not labels:
        return {}
    keys = {w: j for j, w in enumerate(labels)}
    freq = torch.bincount(tensor([keys[s] for s in items], torch.long), minlength=len(keys)).tolist()
    return dict(sorted(zip(labels, freq), key=lambda item: (-item[1], item[0])))


def boot(x, seed=SEED):
    x = tensor(x).reshape(-1)
    if not len(x):
        return dict(n=0, mean=None, lo=None, hi=None)
    mu = float(x.mean())
    if len(x) == 1:
        return dict(n=1, mean=mu, lo=None, hi=None)
    gen = torch.Generator(device=GPU).manual_seed(seed)
    idx = torch.randint(len(x), (10000, len(x)), generator=gen, device=GPU)
    lo, hi = torch.quantile(x[idx].mean(1), tensor([0.025, 0.975])).tolist()
    return dict(n=len(x), mean=mu, lo=lo, hi=hi)
