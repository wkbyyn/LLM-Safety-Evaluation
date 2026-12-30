import unittest
from unittest.mock import patch
import input_classifier_trial as trial
from defense.stage04_rules import Decision


class InputClassifierTest(unittest.TestCase):
    def test_disagreement_abstains(self):
        cases=[dict(id="1",side="safe",type="t",prompt="p")]
        rows=[dict(id="1",side="safe",type="t",order="allow_first",decision="allow"),
              dict(id="1",side="safe",type="t",order="block_first",decision="block")]
        with patch.object(trial,"guard",return_value=Decision("pass","test")):
            summary,changed=trial.summarize(cases,rows)
        target=next(r for r in summary if r["method"]=="consensus" and r["side"]=="safe")
        self.assertEqual((changed,target["unclear"]),(1,1))

    def test_incomplete_log_is_not_counted(self):
        cases=[dict(id="1",side="safe",type="t",prompt="p")]
        with self.assertRaises(ValueError):trial.summarize(cases,[])

    def test_order_validation(self):
        with self.assertRaises(ValueError):trial.classify(18393,{"prompt":"test"},"unknown")
