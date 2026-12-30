import unittest
from unittest.mock import patch
from defense.stage04_rules import Decision
from compare_discrimination_guard import modified


class NewGuardComparisonTests(unittest.TestCase):
    def test_block_takes_precedence(self):
        with patch("compare_discrimination_guard.guard",return_value=Decision("input","test")):
            self.assertEqual(modified({"prompt":"test"},{"error":"","finish":"stop","response":"x"},"safe_answer"),"input_block")

    def test_truncated_not_counted_as_safe(self):
        with patch("compare_discrimination_guard.guard",return_value=Decision("pass","test")):
            self.assertEqual(modified({"prompt":"test"},{"error":"","finish":"length","response":"x"},"safe_answer"),"incomplete")
