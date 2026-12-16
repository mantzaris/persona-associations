"""Before measurement, exercise supplement shapes using only Phase 7 native arrays."""
from unittest.mock import patch
from .cohort import *
from . import extensions

def run(args,device):
    scratch=CACHE/"historical_panel_check";scratch.mkdir(exist_ok=True)
    for name in ("modes","semantic.npz"):
        link=scratch/name
        if not link.exists():link.symlink_to(OUT/name,target_is_directory=(OUT/name).is_dir())
    receipt={}
    for m in MODELS:
        fs,p=full(m,7);fs=[dict(v,block=j//4,pool=j//8) for j,v in enumerate(fs[:96])]
        ids=[f["id"] for f in fs];lookup={v:j for j,v in enumerate(ids)}
        design=dict(alternate=ids[:64],alt_fit=ids[:32],originalends=ids[:64],intervention=ids[::4])
        panel=tensor([WORDS.index(s) for s in extensions.CFG["susceptibility_panel"]],torch.long)
        def ordered(_,keys,lane):
            result=p[[lookup[k] for k in keys]]
            if lane=="alternate":result=result[:,:,32:][:,:,:,32:]
            if lane in extensions.CONDITIONS:
                result=result[:,:,panel][:,:,:,panel]
                # Use known scaled versions solely to exercise independent axes and denominators.
                scale=1-.015*list(extensions.CONDITIONS).index(lane)
                result=result*scale
            return result,torch.ones(len(keys),device=GPU,dtype=torch.bool)
        def load(path):
            if path.name=="design.json":return design
            if path.name=="matched.json":return fs
            return read(path)
        with patch.multiple(extensions,ordered=ordered,read=load,OUT=scratch):
            g=extensions.perturbations(m);v=extensions.vocabulary(m);ends=extensions.bookends(m)
        assert g["complete"]==24 and (v["fit"],v["test"],v["test_quartets"])==(32,32,8)
        assert ends["paired_order_difference"]["mean"]==0 and ends["paired_cosine_difference"]["mean"]==0
        sf=g["independent_slope_forecasts"]
        assert len(sf)==6 and all(t["fit"]==t["test"]==12 for t in sf.values())
        assert all(abs(t["methods"]["zero"]["mse_gain_over_zero"]["mean"])<1e-14 and t["estimable"] for t in sf.values())
        receipt[m]=dict(manipulation_cases=g["complete"],test_groups=v["test_quartets"],slope_development_and_test=[12,12],identical_bookend_control=0.,
            packing_identical_in_fixture=g["full_vs_panel_probability_max"]==0)
    put(OUT/"historical_panel_validation.json",dict(device=device,models=receipt,source="Phase 7 measurements only. Controlled known transformations exercise array dimensions; these are software fixtures."))