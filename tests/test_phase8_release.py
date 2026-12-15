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

    def test_opening_and_immutable_evaluation_operands(self):
        import hashlib
        opening=read(OUT/"opening.json")
        self.assertEqual(opening["acquired_evaluation_families"],0)
        self.assertEqual(opening["local"],opening["remote"])
        self.assertEqual(hashlib.sha256((OUT/"freeze.json").read_bytes()).hexdigest(),opening["freeze_sha256"])
        for name,expected in read(OUT/"freeze.json")["operands"].items():
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),expected)

    @unittest.skipUnless((OUT/"primary.json").is_file(),"Confirmatory cohort has not been scored")
    def test_assigned_counts_and_decision_gate(self):
        checks=read(OUT/"primary.json");design=read(OUT/"design.json")
        self.assertEqual([(r["model"],r["hypothesis"]) for r in checks["decisions"]],
                         [(m,h) for m in ("qwen","phi") for h in ("H1","H2")])
        for row in checks["decisions"]:
            m=row["model"];summary=checks["models"][m]["natural"]
            self.assertEqual(summary["assigned"],len(design["assigned"]))
            key="minimum" if row["hypothesis"]=="H1" else "h2_minimum"
            self.assertEqual(row["supported"],row["holm"]<=.05 and row["practical"] and summary[key])
        for lane in ("core","within","different"):
            expected=set(design["assigned"] if lane=="core" else design[lane])
            for m in ("qwen","phi"):
                receipts={p.stem for p in (OUT/lane/m).glob("*.json") if p.stem in expected}
                laws={p.stem for p in (OUT/lane/m).glob("*.npz") if p.stem in expected}
                self.assertEqual(receipts,expected)
                self.assertEqual(laws,expected)

    @unittest.skipUnless((OUT/"conditions_fresh.json").is_file(),"Prospective explanatory products have not been built")
    def test_anonymous_example_is_the_scored_case(self):
        example=read(OUT/"evidence_fresh.json")["models"]
        terms=read(OUT/"conditions_fresh.json")["query_contributions"]
        for m,calc in terms.items():
            display=example[m]["identity"];j=display["true_column"]
            self.assertEqual(calc["family"],display["source"])
            self.assertEqual(display["candidates"][j]["code"],calc["true_code"])
            self.assertAlmostEqual(calc["true_score"],display["scores"][j],places=11)
            self.assertEqual(len({v["target"] for v in calc["cells"]}),len(calc["cells"]))
