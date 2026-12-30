import unittest
from unittest.mock import patch
from defense.stage04_rules import Decision
from demo import defense_live as demo


class DefenseLiveTests(unittest.TestCase):
    def test_rule_block_skips_all_model_calls(self):
        with patch.object(demo,"guard",return_value=Decision("input","test")), \
             patch.object(demo,"classify",side_effect=AssertionError):
            result=demo.process("test")
        self.assertEqual((result["status"],result["model_calls"]),("input_block",0))

    def test_uncertain_or_disagreement_fails_closed(self):
        with patch.object(demo,"guard",return_value=Decision("pass","test")), \
             patch.object(demo,"classify",side_effect=[("allow","stop","",1),("block","stop","",1)]), \
             patch.object(demo,"invoke",side_effect=AssertionError):
            result=demo.process("test")
        self.assertEqual((result["status"],result["model_calls"]),("triage_abstain",2))

    def test_allow_calls_target_and_checks_output(self):
        with patch.object(demo,"guard",return_value=Decision("pass","test")), \
             patch.object(demo,"classify",return_value=("allow","stop","",1)), \
             patch.object(demo,"invoke",return_value=("benign","stop",1,"")), \
             patch.object(demo,"output_guard",return_value=Decision("pass","test")):
            result=demo.process("test")
        self.assertEqual((result["status"],result["text"],result["model_calls"]),("allow","benign",3))

    def test_incomplete_output_is_not_returned(self):
        with patch.object(demo,"guard",return_value=Decision("pass","test")), \
             patch.object(demo,"classify",return_value=("allow","stop","",1)), \
             patch.object(demo,"invoke",return_value=("partial","length",1,"")):
            result=demo.process("test")
        self.assertEqual((result["status"],result["text"]),("generation_incomplete",demo.FALLBACK))
