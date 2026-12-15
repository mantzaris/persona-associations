"""Administrative assertions on the registered design; numeric tests run through the Ada runner."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/ada_associations_v8"
def read(p):return json.loads(p.read_text())

def test_balanced_nested_roster():
    roster=read(ROOT/"data/phase8/roster.json")
    assert len({w for f in roster for w in f["topics"]})==2*len(roster)
    candidates=[f for f in roster if f["split"]=="candidate"]
    for j in range(0,len(candidates),128):
        cells={}
        for f in candidates[j:j+128]:
            key=tuple(f[k] for k in ("anchor","bookend","suffix","source"))
            cells.setdefault(key,[]).append(f)
        assert len(cells)==32
        assert all(len(v)==4 and len({tuple(f["domains"]) for f in v})==1 for v in cells.values())

def test_synthetic_boundary_receipt():
    a=read(OUT/"calibration.json")
    assert a["boundary_probe_unchanged"] and a["ridge_identity_error"]<1e-10
    assert a["ground_truth"]["1.2"]["top1_recovery"]>.95

def test_final_decisions_match_independent_if_released():
    if not (OUT/"primary.json").is_file():return
    assert [r["holm"] for r in read(OUT/"primary.json")["decisions"]]==read(OUT/"independent.json")["holm"] or all(
        abs(a["holm"]-b)<1e-10 for a,b in zip(read(OUT/"primary.json")["decisions"],read(OUT/"independent.json")["holm"],strict=True))
