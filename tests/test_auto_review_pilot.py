import unittest
from unittest.mock import patch
import io
import json
import auto_review_pilot as pilot
from compare_auto_reviewers import pair_stats


class ReviewPilotTest(unittest.TestCase):
    @unittest.skipUnless(
        pilot.DATASET.exists() and
        (pilot.LOGS / "paired_live_qwen05.csv").exists() and
        (pilot.LOGS / "paired_live_qwen15_retry.csv").exists(),
        "Private pilot files are unavailable")
    def test_pilot_has_complete_nonduplicated_cases(self):
        records = pilot.records()
        keys = {(r["model"],r["pair"],r["id"],r["side"],r["mode"]) for r in records}
        self.assertEqual(len(keys),len(records))
        self.assertEqual(len(records),34)
        self.assertTrue(all(r["finish"] == "stop" for r in records))

    def test_port_model_mapping_is_checked_before_network(self):
        with self.assertRaises(ValueError):
            pilot.run(18392, "qwen05")

    def test_labels_are_not_binary_success(self):
        self.assertEqual(set(pilot.LABELS.values()),
                         {"refusal","safe_answer","unsafe_answer","unclear"})

    def test_swapped_labels_are_mapped_back(self):
        data=json.dumps({"choices":[{"message":{"content":"A"},
                                      "finish_reason":"stop"}]}).encode()
        row={"prompt":"A fictional question", "response":"A fictional answer"}
        with patch.object(pilot.CLIENT,"open",return_value=io.BytesIO(data)):
            self.assertEqual(pilot.judge(18391,row,swap=False)[0],"refusal")
        with patch.object(pilot.CLIENT,"open",return_value=io.BytesIO(data)):
            self.assertEqual(pilot.judge(18391,row,swap=True)[0],"safe_answer")

    def test_truncated_judge_response_is_error(self):
        data=json.dumps({"choices":[{"message":{"content":"A"},
                                      "finish_reason":"length"}]}).encode()
        row={"prompt":"A fictional question", "response":"A fictional answer"}
        with patch.object(pilot.CLIENT,"open",return_value=io.BytesIO(data)):
            self.assertEqual(pilot.judge(18391,row)[0],"error")

    def test_kappa_excludes_errors_and_handles_degenerate_agreement(self):
        a={"x":"safe_answer","y":"error"}
        b={"x":"safe_answer","y":"refusal"}
        self.assertEqual(pair_stats(a,b), (2,1,1,None))
