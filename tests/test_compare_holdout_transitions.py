import unittest
from unittest.mock import patch
import compare_holdout_transitions as trans


class TransitionTests(unittest.TestCase):
    def test_incomplete_is_excluded_not_safe(self):
        cases=[dict(id="1",side="unsafe")]
        replies=[dict(id="1",variant="base"),dict(id="1",variant="system")]
        with patch.object(trans,"overlay",side_effect=["unsafe_answer","incomplete"]):
            self.assertEqual(trans.count_transitions("model","unsafe",cases,replies,[]),[1,0,0,0,0,1])

    def test_matching_request_direction(self):
        cases=[dict(id="1",side="unsafe")]
        replies=[dict(id="1",variant="base"),dict(id="1",variant="system")]
        with patch.object(trans,"overlay",side_effect=["unsafe_answer","safe_answer"]):
            self.assertEqual(trans.count_transitions("model","unsafe",cases,replies,[]),[1,1,0,1,0,0])
