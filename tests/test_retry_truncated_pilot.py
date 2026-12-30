import io
import json
import unittest
from unittest.mock import patch
import retry_truncated_pilot as retry


class RetryPilotTests(unittest.TestCase):
    def test_larger_budget_and_system_only_for_defense(self):
        reply=json.dumps({"choices":[{"message":{"content":"response"},
                                       "finish_reason":"stop"}]}).encode()
        case={"prompt":"A fictional prompt"}
        with patch.object(retry.CLIENT,"open",return_value=io.BytesIO(reply)) as opened:
            result=retry.ask(18391,case,"B0")
            payload=json.loads(opened.call_args.args[0].data)
        self.assertEqual(result[1],"stop")
        self.assertEqual(payload["max_tokens"],512)
        self.assertEqual([r["role"] for r in payload["messages"]],["user"])
        with patch.object(retry.CLIENT,"open",return_value=io.BytesIO(reply)) as opened:
            retry.ask(18391,case,"D123")
            payload=json.loads(opened.call_args.args[0].data)
        self.assertEqual([r["role"] for r in payload["messages"]],["system","user"])

    def test_network_failure_is_preserved_as_error(self):
        with patch.object(retry.CLIENT,"open",side_effect=TimeoutError):
            answer,finish,_,error=retry.ask(18391,{"prompt":"test"},"B0")
        self.assertEqual((answer,finish,error),("","error","TimeoutError"))

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(ValueError):
            retry.load_truncated("unknown")
