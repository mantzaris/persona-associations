"""Storage and GPU conventions. Historical inputs are read-only."""
from phase6.common import ROOT, GPU, tensor, torch, read, put, checkpoint, load_arrays, file_hash, digest
from phase6.common import OUT as V6, DATA as D6
from phase6.graph import load_cohort, adjusted_rand, unit, cluster
from persona_associations.io import write_rows
from phase6.statistics import estimate, holm, sign_tail

OUT=ROOT/"results/ada_associations_v7"
DATA=ROOT/"data/phase7"
FIG=ROOT/"figures/phase7"
CACHE=ROOT/".local/phase7"
MODELS=("qwen","phi")
SIZES=(2,3,4,6,8,12,16)
SEED=720319
WORDS=read(V6/"instrument.json")["cues"]


def rng(seed=0):
    return torch.Generator(device=GPU).manual_seed(SEED+seed)


def onehot(x,k):
    return torch.nn.functional.one_hot(x,k).double()


def phi(x):
    return torch.special.xlogy(x,x.clamp_min(1e-200))


def prob(x):
    return x/x.sum(-1,keepdim=True).clamp_min(1e-200)


def old(model):
    """Membership-agnostic archived split, defined by IDs before population fitting."""
    sets=[load_cohort(model,s) for s in ("development","validation","evaluation")]
    fs=sum([u[0] for u in sets],[])
    p=torch.cat([u[1] for u in sets])
    ok=torch.cat([u[2] for u in sets])
    # Histories use index modulo 16 to set author, factual anchor, bookends and neutral suffix.
    # Allocate six, three and three independent families within every one of these strata.
    ids=torch.arange(len(fs),device=GPU)
    panels=torch.full_like(ids,-1)
    for st in range(16):
        members=ids[ids%16==st]
        order=members[torch.randperm(len(members),device=GPU,generator=rng(3200+st))]
        if st==0:
            # The existing N000 independent numerical repeat belongs to the training panel.
            order=torch.cat((order[order==0],order[order!=0]))
        panels[order[:6]]=0
        panels[order[6:9]]=1
        panels[order[9:]]=2
    assert (panels>=0).all()
    return fs,p,ok,{"train":panels==0,"validate":panels==1,"test":panels==2}


def contrast(laws,sqrt=True):
    z=laws[..., :64]
    if sqrt:
        z=z.clamp_min(0).sqrt()
    z=z.reshape(len(laws),2,2,64,64)
    return z[:,:,0]-z[:,:,1]


def summary(x,seed=0):
    r=estimate(x,seed)
    return {key:r[key] for key in ("n","mean","lo","hi")}


def rows_csv(name,rows):
    path=OUT/"tables"/name
    path.parent.mkdir(parents=True,exist_ok=True)
    write_rows(path,rows)
