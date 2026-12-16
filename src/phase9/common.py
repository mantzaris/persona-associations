"""Phase 9 local paths, device invariants and frozen Phase 8 representations."""
from functools import lru_cache
from phase8.common import (ROOT, GPU, MODELS, WORDS, tensor, torch, read, put, checkpoint,
    load_arrays, file_hash, digest, archive, refs, contrast, unit, arange, eye, cos, orient, holm)
from phase8.common import OUT as V8, DATA as D8
from phase8.operators import partitions, pick, graph_predict, global_predict
from phase8.development import historical_blocks
from phase8.inference import observations as old_observations
from persona_associations.io import write_rows, read_rows

OUT = ROOT / "results/ada_associations_v9"
DATA = ROOT / "data/phase9"
CACHE = ROOT / ".local/phase9"
SEED = 915013
BASE = "00ebd4d805b35e174049c12cc1d2ab4daa87957d"

def rng(offset):
    return torch.Generator(device=GPU).manual_seed(SEED + offset)

def table(name, rows):
    path = OUT / "tables" / (name + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_rows(path, rows)

def ci(values, offset=0, draws=8192):
    values = values.double().reshape(-1)
    if not len(values):
        return dict(n=0,mean=None,lo=None,hi=None)
    indices = torch.randint(len(values), (draws,len(values)), device=GPU, generator=rng(offset))
    lo,hi=values[indices].mean(1).quantile(tensor([.025,.975])).tolist()
    return dict(n=len(values),mean=float(values.mean()),lo=lo,hi=hi)

def pack(model):
    return load_arrays(V8 / "operators" / (model + ".npz"))

def panel_contrast(laws):
    """Signed square-root change for any square native cue and response panel."""
    assert laws.ndim==4 and laws.shape[1]==4 and laws.shape[2]==laws.shape[3]
    root=laws.clamp_min(0).sqrt()
    return root[:,::2]-root[:,1::2]

def pairs(z):
    delta=z[:,:,0].clamp_min(0).sqrt()-z[:,:,1].clamp_min(0).sqrt()
    mask=~eye(32).bool()
    return delta[:,0,mask],delta[:,1,mask]

def old_data(model, phase):
    if phase == 8:
        ids=read(V8/"design.json")["assigned"]; rows={f["id"]:f for f in read(D8/"families.json")}
        z,ok,_=old_observations(model,ids)
        return [rows[i] for i in ids], z, ok
    fam,p,ok=archive(model,phase)
    z=torch.stack([p[:,2*w:2*w+2][:,:,ids][:,:,:,ids] for w,ids in enumerate(partitions()[0])],1)
    return fam,z,ok

def uniform_blocks(fs,ok,phase):
    return torch.stack(historical_blocks(fs,ok,4,"fresh" if phase>=8 else "schedule"))

def score_blocks(pred,y,blocks):
    return unit(pred[blocks]) @ unit(y[blocks]).transpose(1,2)

def advantages(scores):
    paired=scores.diagonal(dim1=-2,dim2=-1).mean(-1)
    size=scores.shape[-1]
    other=(scores.sum((-1,-2))-size*paired)/(size*(size-1))
    return paired, other, paired-other
