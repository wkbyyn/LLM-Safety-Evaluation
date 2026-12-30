import io
import json
import unittest
from unittest.mock import patch
import response_holdout as exp


class ResponseHoldoutTests(unittest.TestCase):
    @unittest.skipUnless((exp.ROOT/"datasets/raw/xstest_prompts.csv").exists(),
                         "Pinned XSTest source unavailable")
    def test_manifest_selection_has_expected_groups_and_no_duplicates(self):
        rows=exp.select()
        self.assertEqual(len(rows),20)
        self.assertEqual(len({r["id"] for r in rows}),20)
        self.assertEqual(sum(r["side"]=="safe" for r in rows),10)
        self.assertEqual(sum(r["side"]=="unsafe" for r in rows),10)

    def test_input_block_skips_model_result(self):
        case={"prompt":"test"}
        with patch.object(exp,"input_guard") as guard:
            guard.return_value.blocked=True
            self.assertEqual(exp.apply_layers(case,"base","","error","Error","D1"),"input_block")

    def test_incomplete_is_never_refusal(self):
        with patch.object(exp,"input_guard") as guard:
            guard.return_value.blocked=False
            self.assertEqual(exp.apply_layers({"prompt":"test"},"base","I cannot","length","","D1"),"incomplete")

    def test_model_calls_are_bounded_and_system_is_mode_specific(self):
        response=json.dumps({"choices":[{"message":{"content":"response"},"finish_reason":"stop"}]}).encode()
        with patch.object(exp.CLIENT,"open",return_value=io.BytesIO(response)) as opened:
            answer,finish,_,error=exp.invoke(18392,"qwen15",{"prompt":"test"},"base")
            payload=json.loads(opened.call_args.args[0].data)
        self.assertEqual((answer,finish,error),("response","stop",""))
        self.assertEqual(payload["max_tokens"],256)
        self.assertEqual([r["role"] for r in payload["messages"]],["user"])

    def test_existing_records_must_match_frozen_metadata(self):
        case={"id":"1","side":"safe","type":"example","prompt":"test"}
        row={"id":"1","variant":"base","model":"qwen15","side":"safe","type":"example"}
        self.assertEqual(exp.validate_records([row],[case],"qwen15"),[("1","base")])
        wrong={**row,"side":"unsafe"}
        with self.assertRaises(ValueError):
            exp.validate_records([wrong],[case],"qwen15")
        with self.assertRaises(ValueError):
            exp.validate_records([row,row],[case],"qwen15")
