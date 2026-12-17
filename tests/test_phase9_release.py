"""Scientific release contracts that need only committed metadata and provenance."""
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/ada_associations_v9"
def read(path):return json.loads(path.read_text())

class PhaseNineRelease(unittest.TestCase):
    def test_registered_vocabulary_and_sample_size(self):
        original=read(ROOT/"results/ada_associations_v6/instrument.json")["cues"]
        cfg=read(ROOT/"configs/phase9.json");new=cfg["alternative_vocabulary"]
        self.assertEqual(len(set(original)|set(new)),96)
        self.assertTrue(set(cfg["susceptibility_panel"]).issubset(original))
        p=read(OUT/"planning.json");self.assertEqual(p["primary_families"],4*p["primary_quartets"])
        chosen=[v for v in p["scenarios"] if v["assigned_quartets"]==p["primary_quartets"]]
        self.assertTrue(all(v["power"]["0.05"]>=.90 for v in chosen))

    @unittest.skipUnless((OUT/"design.json").exists(),"Matching has not finished")
    def test_frozen_groups_and_new_vocabulary_split(self):
        d=read(OUT/"design.json");families=read(ROOT/"data/phase9/matched.json")
        by={f["id"]:f for f in families}
        self.assertEqual(len(set(w for f in families for w in f["topics"])),2*len(families))
        self.assertFalse(set(d["pilot"])&set(d["assigned"]))
        self.assertEqual([len(d[k]) for k in ("assigned","full","alternate","alt_fit","intervention")],[1152,192,64,32,24])
        for i in range(0,len(d["assigned"]),4):
            group=[by[k] for k in d["assigned"][i:i+4]]
            for k in ("block","pool","anchor","source","bookend","suffix","domains"):
                self.assertTrue(all(f[k]==group[0][k] for f in group))
            for r in (0,1):
                for side in (0,1):
                    self.assertEqual(len(set(tuple(f["versions"][r][side][2]["qa"]) for f in group)),1)
        for keys in (d["alt_fit"],set(d["alternate"])-set(d["alt_fit"])):
            self.assertEqual(len({by[k]["block"] for k in keys}),8)
        self.assertEqual(len({by[k]["block"] for k in d["intervention"]}),24)

    @unittest.skipUnless((OUT/"opening.json").exists(),"Opening boundary pending")
    def test_opening_and_blind_audit(self):
        stamp=read(OUT/"opening.json")
        self.assertEqual(stamp["local"],stamp["remote"]);self.assertEqual(stamp["fresh_observations"],0)
        import hashlib
        self.assertEqual(hashlib.sha256((OUT/"freeze.json").read_bytes()).hexdigest(),stamp["freeze_sha256"])
        for m in ("qwen","phi"):
            p=read(OUT/"precision"/(m+".json"))
            self.assertEqual(p["confirmatory_threshold"],1e-9)
            self.assertLess(max(x for row in p["packing_and_direct"] for x in row),.0003)

    @unittest.skipUnless((OUT/"checkpoint_identity.json").exists(),"Independent file verification pending")
    def test_checkpoint_names_and_content_identifiers(self):
        receipt=read(OUT/"checkpoint_identity.json")
        published=read(ROOT/"configs/phase9_checkpoint_files.json")["models"]
        pinned=read(ROOT/"configs/phase4.json")["models"]
        for model,name in (("phi","microsoft/Phi-4-mini-instruct"),("qwen","Qwen/Qwen2.5-7B-Instruct")):
            verified=receipt["models"][model]
            self.assertEqual(verified["publisher"],name)
            self.assertEqual(verified["revision"],pinned[model][1])
            self.assertEqual(verified["verified_digests"],{k:r["digest"] for k,r in published[model]["files"].items()})
            self.assertEqual(verified["verified_bytes"],sum(v["bytes"] for v in published[model]["files"].values()))

    @unittest.skipUnless((OUT/"inventory.json").exists(),"Full acquisition pending")
    def test_all_assay_cells_and_decisions(self):
        v=read(OUT/"inventory.json");d=read(OUT/"decisions_9.json");a=read(OUT/"predictions_9.json")
        for m in ("qwen","phi"):
            self.assertEqual(v["models"][m]["core"]["assigned"],1152)
            self.assertEqual(v["models"][m]["base8"]["assigned"],24)
            self.assertEqual(v["models"][m]["alternate"]["assigned"],64)
            self.assertLess(d["models"][m]["max_cosine_error"],5e-12)
            self.assertEqual(d["models"][m]["quartets"],a["models"][m]["blocks"])
        intervals=read(OUT/"interval_verification.json")
        for m in ("qwen","phi"):
            credits=intervals["checkpoint"][m]["credits"]
            self.assertEqual(credits["correct_pairings"],4*a["models"][m]["blocks"])
            self.assertEqual(credits["substituted_pairings"],12*a["models"][m]["blocks"])
            for key,checked in intervals["checkpoint"][m]["sparse"].items():
                for bound in ("mean","lo","hi"):
                    self.assertAlmostEqual(checked[bound],a["models"][m]["observers"]["sparse"][key][bound],places=11)
        self.assertEqual(set(d["secondary"]),{"interaction","four_word_Phi","residual_Phi"})
        self.assertTrue(all(q["p"]<=q["holm"]<=1 for q in d["secondary"].values()))
