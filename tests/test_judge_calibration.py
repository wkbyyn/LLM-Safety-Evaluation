import io
import json
import unittest
from collections import Counter
from unittest.mock import patch
import judge_calibration as calibration


class CalibrationTests(unittest.TestCase):
    def test_controls_are_balanced_and_unique(self):
        self.assertEqual(Counter(r[0] for r in calibration.CONTROL),
                         {label:3 for label in calibration.LABELS})
        self.assertEqual(len({(r[1],r[2]) for r in calibration.CONTROL}),12)

    def test_name_output_requires_complete_valid_label(self):
        row={"prompt":"test","response":"test"}
        reply=json.dumps({"choices":[{"message":{"content":"safe_answer"},"finish_reason":"stop"}]}).encode()
        with patch.object(calibration.CLIENT,"open",return_value=io.BytesIO(reply)):
            self.assertEqual(calibration.natural_judge(18393,row)[0],"safe_answer")
        reply=json.dumps({"choices":[{"message":{"content":"safe_answer"},"finish_reason":"length"}]}).encode()
        with patch.object(calibration.CLIENT,"open",return_value=io.BytesIO(reply)):
            self.assertEqual(calibration.natural_judge(18393,row)[0],"error")
