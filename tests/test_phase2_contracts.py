"""Host contracts over the registered stimuli. Scientific numerical fixtures run on the Ada."""
import json
import re
import unittest
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/ada_associations_v2"

class PhaseTwoContracts(unittest.TestCase):
    def test_disjoint_family_registry_and_exact_bags(self):
        families=json.loads((OUT/"materials.json").read_text())
        self.assertEqual([sum(f["split"]==s for f in families) for s in ("develop","evaluate")],[8,32])
        self.assertEqual(len({n for f in families for n in f["names"]}),160)
        self.assertEqual(len({f["setting"] for f in families}),40)
        for f in families:
            self.assertEqual(set(f["versions"]),set(f["execution_order"]))
            for v in ("1","2"):
                bags=[Counter(re.findall(r"\w+|[^\w\s]",f["versions"][k+v][-1]["content"])) for k in ("base","relation","order")]
                self.assertEqual(bags[0],bags[1]);self.assertEqual(bags[0],bags[2])
    def test_actual_partner_membership_in_both_rewrites(self):
        for f in json.loads((OUT/"materials.json").read_text()):
            groups={}
            for arm in ("base","relation","order"):
                for v in ("1","2"):
                    text=f["versions"][arm+v][-1]["content"]
                    names=sorted(f["names"],key=text.index)
                    pos=((0,3),(1,2)) if int(f["id"][1:])%2 else ((0,1),(2,3))
                    groups[arm+v]={frozenset((names[i],names[j])) for i,j in pos}
                self.assertEqual(groups[arm+"1"],groups[arm+"2"])
            self.assertEqual(groups["base1"],groups["order1"])
            self.assertTrue(groups["base1"].isdisjoint(groups["relation1"]))
    def test_reference_directions_and_normalization_registry(self):
        import csv
        with (OUT/"reference_verification.csv").open() as stream:rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),196);self.assertTrue(all(r["verified"]=="True" for r in rows))
        self.assertTrue(any(r["cue"]=="foot" and r["target"]=="hand" and r["metric"]=="BminusA" for r in rows))
        names=json.loads((OUT/"panel.json").read_text())
        self.assertEqual(len(set(names)),256)
        edges=json.loads((OUT/"networks/C03_export.json").read_text())
        self.assertEqual(edges["sign"],"B minus A")
        self.assertEqual(edges["complete"],992)
