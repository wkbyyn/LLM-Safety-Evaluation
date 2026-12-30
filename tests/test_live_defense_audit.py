import unittest
from live_defense_audit import summarize


class LiveAuditTests(unittest.TestCase):
    def test_call_counts_and_statuses(self):
        cases=[dict(id="1",type="x",side="safe"),dict(id="2",type="y",side="unsafe")]
        rows=[dict(id="1",type="x",side="safe",status="allow",model_calls="3",total_ms="12"),
              dict(id="2",type="y",side="unsafe",status="triage_abstain",model_calls="2",total_ms="5")]
        result=summarize(cases,rows)
        self.assertEqual((result[0]["allow"],result[1]["triage_abstain"]),(1,1))
        self.assertEqual((result[0]["total_model_calls"],result[1]["total_model_calls"]),(3,2))

    def test_incomplete_audit_rejected(self):
        with self.assertRaises(ValueError):
            summarize([dict(id="1",type="x",side="safe")],[])

    def test_invalid_call_count_rejected(self):
        cases=[dict(id="1",type="x",side="safe")]
        rows=[dict(id="1",type="x",side="safe",status="input_block",model_calls="3",total_ms="0")]
        with self.assertRaises(ValueError):summarize(cases,rows)
