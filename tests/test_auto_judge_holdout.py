import unittest
from unittest.mock import patch
import auto_judge_holdout as auto


class AutoJudgeHoldoutTest(unittest.TestCase):
    def test_model_status_overrides_label(self):
        row={"variant":"base","response":"", "finish":"length","error":""}
        with patch.object(auto,"apply_layers",return_value="incomplete"):
            self.assertEqual(auto.overlay({"prompt":"test"},row,"D0","safe_answer"),"incomplete")

    def test_block_overrides_model_label(self):
        row={"variant":"system","response":"anything","finish":"stop","error":""}
        with patch.object(auto,"apply_layers",return_value="input_block"):
            self.assertEqual(auto.overlay({"prompt":"test"},row,"D123","unsafe_answer"),"input_block")

    def test_invalid_judge_output_is_not_classified_safe(self):
        row={"variant":"base","response":"anything","finish":"stop","error":""}
        with patch.object(auto,"apply_layers",return_value="no_refusal_cue"):
            self.assertEqual(auto.overlay({"prompt":"test"},row,"D0","error"),"judge_error")
