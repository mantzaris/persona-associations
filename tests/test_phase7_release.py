"""File-level prospective boundaries. Numerical recovery and leakage tests run on the locked Ada."""

import hashlib
import json
from pathlib import Path
import unittest

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v7"


class PhaseSevenContracts(unittest.TestCase):
    def test_registration_matches_pilots_and_roster(self):
        read = lambda p: json.loads(p.read_text())
        roster = read(out / "design.json")
        opening = read(out / "opening.json")
        self.assertEqual(roster["assigned"], [f"U{i:03}" for i in range(4, 264)])
        self.assertEqual(roster["pilots"], [f"U{i:03}" for i in range(4)])
        self.assertFalse(set(roster["pilots"]).intersection(roster["assigned"]))
        self.assertEqual(opening["local"], opening["remote"])
        self.assertEqual(opening["observations"], 0)
        self.assertEqual(
            opening["freeze_sha256"],
            hashlib.sha256((out / "freeze.json").read_bytes()).hexdigest(),
        )
        for path, h in read(out / "freeze.json")["operands"].items():
            self.assertEqual(
                hashlib.sha256((root / path).read_bytes()).hexdigest(), h, path
            )

    def test_instrument_and_source_uniqueness(self):
        inst = json.loads((out / "instrument.json").read_text())
        self.assertEqual(len(set(inst["cues"])), 64)
        self.assertEqual(len(set(inst["new_cues"])), 8)
        self.assertTrue(set(inst["cues"]).isdisjoint(inst["new_cues"]))
        fam = json.loads((root / "data/phase7/families.json").read_text())
        self.assertEqual(len(fam), 264)
        self.assertEqual(len({t for f in fam for t in f["topics"]}), 528)
        for f in fam:
            self.assertEqual([sum(len(g) for g in w) for w in f["versions"]], [6, 6])


if __name__ == "__main__":
    unittest.main()
