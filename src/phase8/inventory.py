"""Raw-attribution replay and compact same-information historical inventory."""
from phase7 import mechanisms
from .common import *


def run(args,device):
    records={}
    for m in MODELS:
        fs,p,ok=archive(m,7);p=p[ok]
        archived=read(V7/"mechanisms_fresh.json")["models"][m]
        base=mechanisms.prepare(refs(m),load_arrays(V7/"population"/(m+".npz")),8)
        par=archived["chosen_penalties"]["F_8"]
        factors=mechanisms.fitted(p.flatten(0,1),base,"F",par)
        result=mechanisms.attribution(p,factors)
        fraction=result["factors"]["edge_residual"]["covariance"]["mean"]/result["total_cross_wording"]["mean"]
        expected=archived["allocation"]
        assert abs(result["total_cross_wording"]["mean"]-expected["total_cross_wording"]["mean"])<1e-12
        assert abs(result["factors"]["edge_residual"]["covariance"]["mean"]-expected["factors"]["edge_residual"]["covariance"]["mean"])<1e-12
        summary={}
        for phase,root in ((6,V6),(7,V7)):
            for lane in ("core","within","lags","extension","reference","precision"):
                summary[f"phase{phase}_{lane}_files"]=len(list((root/lane/m).glob("*.npz")))
        records[m]=dict(fraction_individual_edge_residual=fraction,closure=result["max_conservation_error"],inventory=summary,
            source_authors=sorted({f["source"] for f in fs}),historical_neutral_references=4)
    put(OUT/"inventory.json",dict(device=device,models=records,
        instrument="Shared 64 cues and 64 named destinations, four native case/space forms followed by the assistant terminator. Phase 6 has 16 extra named destinations that are omitted from the common square. All analyses retain raw probability units. The 32 complementary bins refer to the actually measured menu.",
        history="Both historical core studies use independent Qwen/Phi rewrites, unchanged bookends, two factual anchors, native eligibility and an eight-exchange neutral suffix. Their author and anchor/suffix assignments depend on index modulo 16. Phase 7 has a separate vocabulary extension but no new multi-lag primary lane. Do not concatenate lag counts as independent families.",
        reference="Independent neutral matrices, tokenization/embedding, phase-specific observer factors, randomized networks and registered vocabulary partitions are available in the immutable Phase 6/7 calibration and observer records."))
