"""Release boundary tests; the locked Ada calibration exercises numerical identities."""
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/ada_associations_v8"

def read(p):
    return json.loads(p.read_text())

class PhaseEightContracts(unittest.TestCase):
    def test_balanced_nested_roster(self):
        roster=read(ROOT/"data/phase8/roster.json")
        self.assertEqual(len({w for f in roster for w in f["topics"]}),2*len(roster))
        candidates=[f for f in roster if f["split"]=="candidate"]
        for j in range(0,len(candidates),128):
            cells={}
            for f in candidates[j:j+128]:
                key=tuple(f[k] for k in ("anchor","bookend","suffix","source"))
                cells.setdefault(key,[]).append(f)
            self.assertEqual(len(cells),32)
            for v in cells.values():
                self.assertEqual(len(v),4)
                self.assertEqual(len({tuple(f["domains"]) for f in v}),1)

    def test_synthetic_boundary_receipt(self):
        a=read(OUT/"calibration.json")
        self.assertTrue(a["boundary_probe_unchanged"])
        self.assertLess(a["ridge_identity_error"],1e-10)
        self.assertGreater(a["ground_truth"]["1.2"]["top1_recovery"],.95)

    @unittest.skipUnless((OUT/"primary.json").is_file(),"Confirmatory cohort has not been scored")
    def test_final_decisions_match_independent(self):
        primary=read(OUT/"primary.json")["decisions"]
        other=read(OUT/"independent.json")["holm"]
        self.assertEqual(len(primary),len(other))
        for a,b in zip(primary,other,strict=True):
            self.assertAlmostEqual(a["holm"],b,places=10)
