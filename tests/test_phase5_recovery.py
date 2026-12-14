"""GPU fixtures for the additive contrast, incomplete alphabets and anonymous recovery."""
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from persona_associations.device import isolate

def test_recovery_contract():
    device=isolate()
    assert device["device_id"]=="02fceae24e39"
    from phase5.common import tensor,torch,rdm,decomposition,matching,h2,bounds,GPU,rng
    from phase5.decoding import evaluate,solve_geometry,permutations
    p=torch.rand(2,2,5,7,device=GPU,generator=rng(14),dtype=torch.double)/20
    a,b,c,d=p.flatten(0,1)
    assert abs(decomposition(p).sum()-matching(a,b,c,d,h2))<1e-14
    other=1-p.sum(-1,keepdim=True)
    l,u=bounds(p,other)
    assert l<=decomposition(p).sum()<=u
    obs=torch.rand(4,5,7,device=GPU,generator=rng(734),dtype=torch.double)/20
    for s in (9,11,27):
        scores=evaluate(obs,obs,s,.01)
        assert scores["D1"]==scores["D2_exact"]==scores["D3_exact"]==1
    assert evaluate(obs[:2],obs[:2],7,.01)["D3_exact"]==.5
    assert len(solve_geometry(torch.eye(4,device=GPU),torch.eye(4,device=GPU)))==len(permutations(4))
