"""Exercise prospective scoring end-to-end with development IDs only."""
from .inference import *


def run(args,device):
    fs=read(DATA/"families.json")[:8]
    assert all(x["split"]=="pilot" for x in fs)
    out={}
    for m in MODELS:
        ids=[f["id"] for f in fs]
        r,rows,extra=evaluate(m,ids,fs,True)
        assert r["complete"]==2 and len(rows)==8 and len(extra["similarities"])==2
        assert all(torch.isfinite(v).all() for v in extra.values())
        out[m]=dict(eligible=r["eligible"],supplied_quartets=r["complete"],raw_matching_p=r["h1_p"],
                    numerical_tolerance=read(OUT/"precision"/m/"tolerance.json")["tolerance"],
                    finite=True,nuisance_balance=r["balance"])
    put(OUT/"pilot_score.json",dict(device=device,models=out,scope="End-to-end scoring exercise on the eight development families only. The 24-quartet minimum cannot be satisfied."))
