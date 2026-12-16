"""Compare frozen and reconstructed historical operands on the same physical GPU."""
from pathlib import Path
from unittest.mock import patch
from .common import *
from . import predictors

def run(args,device):
    baseline=Path(args[0]);checks={};forecasts={}
    for pattern in ("modes/*.npz","observers/*.npz","semantic.npz"):
        for old in baseline.glob(pattern):
            rel=old.relative_to(baseline);a=load_arrays(old);b=load_arrays(OUT/rel);assert set(a)==set(b)
            fields=[]
            for k,x in a.items():
                y=b[k];assert y.dtype==x.dtype and y.shape==x.shape
                if torch.equal(x,y):continue
                if not x.is_floating_point():raise AssertionError((rel,k))
                err=float((x-y).abs().max());fields.append(dict(field=k,max_absolute=err))
                assert torch.allclose(x,y,rtol=2e-8,atol=2e-9),(rel,k,err)
            checks[str(rel)]=dict(differing_fields=fields,byte_identical=file_hash(old)==file_hash(OUT/rel))
    for m in MODELS:
        _,x,_=predictors.xy_training(m);x=x.flatten(0,1)
        candidate,_=predictors.models(m,x)
        def archived(path):return load_arrays(baseline/path.relative_to(OUT))
        with patch.object(predictors,"load_arrays",archived):reference,_=predictors.models(m,x)
        metrics={k:float((h-reference[k]).abs().max()) for k,h in candidate.items()}
        assert max(metrics.values())<1e-8;forecasts[m]=metrics
    put(CACHE/"refit_comparison.json",dict(device=device,arrays=checks,functional_forecasts=forecasts,
        thresholds="All integer fields exact, floating rtol 2e-8 and atol 2e-9. Every prediction on both Phase 6 wordings within 1e-8. Downstream scoring then restores the preregistered operands byte for byte."))