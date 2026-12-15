"""Phase 8 finite word instrument, family records and GPU statistics."""
from functools import lru_cache

from phase7.common import (ROOT, GPU, tensor, torch, read, put, checkpoint, load_arrays,
                           file_hash, digest, WORDS, MODELS, V6, D6, old, contrast, unit,
                           cluster, adjusted_rand, onehot, holm)
from phase7.common import OUT as V7, DATA as D7
from phase7.inference import cohort as prior_cohort
from persona_associations.io import write_rows, read_rows

OUT = ROOT / "results/ada_associations_v8"
DATA = ROOT / "data/phase8"
CACHE = ROOT / ".local/phase8"
SEED = 825073
BASE = "01f637fabc745a78ec1443326170505088119cbd"

def rng(i):
    return torch.Generator(device=GPU).manual_seed(SEED + i)

def eye(n):
    return torch.eye(n, device=GPU, dtype=torch.float64)

def arange(n):
    return torch.arange(n, device=GPU)

def interval(v, seed=0, draws=4096):
    v = v.flatten().double()
    if not len(v):
        return dict(n=0, mean=None, lo=None, hi=None)
    ii = torch.randint(len(v), (draws,len(v)), generator=rng(seed), device=GPU)
    bounds = v[ii].mean(-1).quantile(tensor([.025,.975]))
    return dict(n=len(v),mean=float(v.mean()),lo=float(bounds[0]),hi=float(bounds[1]))

def cos(x,y):
    return (x*y).sum(-1) / (x.norm(dim=-1)*y.norm(dim=-1)).clamp_min(1e-80)

def orient(x, eps=1e-9):
    return (x.masked_fill(x.abs() <= eps,0).sign()+1)/2

def table(name,rows):
    path=OUT/"tables"/(name+".csv")
    path.parent.mkdir(parents=True,exist_ok=True)
    write_rows(path,rows)

@lru_cache(maxsize=8)
def archive(model, phase):
    if phase == 6:
        fam,p,ok,_ = old(model)
    elif phase == 7:
        ids=read(V7/"design.json")["assigned"]
        p,ok=prior_cohort(model,"core",ids)
        roster={f["id"]:f for f in read(D7/"families.json")}
        fam=[roster[i] for i in ids]
    else:
        raise ValueError(phase)
    return fam,p[...,:64].contiguous(),ok

@lru_cache(maxsize=2)
def refs(model):
    return load_arrays(V6/"calibration"/(model+".npz"))

@lru_cache(maxsize=2)
def parts(model):
    return load_arrays(V7/"observers"/(model+".npz"))["parts"][:8]

def coordinates(words, mask="all"):
    cells=words[:,None]*64+words[None,:]
    diagonal=eye(len(words)).bool()
    if mask=="diag": return cells[diagonal]
    if mask=="off": return cells[~diagonal]
    assert mask=="all"
    return cells.flatten()

def margin(x,y):
    return cos(x,y).mean(1) if x.ndim==3 else cos(x,y)
