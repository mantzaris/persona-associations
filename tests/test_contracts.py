"""Unit-level contracts. Model/hook and numerical fixtures run through the GPU test stage."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

from persona_associations.device import select
from persona_associations.model import match_reason
from persona_associations.populations import alternate
from persona_associations.stimuli import score_choice


class Contracts(unittest.TestCase):
    def test_ada_selection_rejects_ambiguity(self):
        ada=["1","NVIDIA RTX 5000 Ada Generation","unit","bus","32760","32000","driver"]
        self.assertEqual(select([ada]),ada)
        with self.assertRaises(RuntimeError):select([ada,ada])
        with self.assertRaises(RuntimeError):select([])

    def test_answer_positions_and_complete_tokens(self):
        outputs=[dict(ids=[1,2],text="Yes",terminated=True) for _ in range(4)]
        self.assertEqual(match_reason(outputs,[1,2],[7]*4,[3]*4),"matched")
        self.assertEqual(match_reason(outputs,[1,2],[7]*4,[3,3,3,2]),"position")
        outputs[-1]=dict(ids=[1,9,2],text="Yes.",terminated=True)
        self.assertEqual(match_reason(outputs,[1,2],[7]*4,[3]*4),"token_mismatch")

    def test_alternate_is_literal(self):
        outputs=[dict(ids=[1,9,2],text="Yes.",terminated=True) for _ in range(4)]
        data=dict(unit=dict(answer="Yes"),anchor=dict(reason="same_noncanonical",outputs=outputs))
        self.assertEqual(alternate(data),"Yes.")
        outputs[-1]=dict(ids=[1,2],text="Yes",terminated=True)
        self.assertIsNone(alternate(data))

    def test_parser_keeps_invalids(self):
        self.assertEqual(score_choice("The violin.","violin","bow"),1)
        self.assertEqual(score_choice("violin or bow","violin","bow"),0)
        self.assertEqual(score_choice("bow","violin","bow",False),0)
