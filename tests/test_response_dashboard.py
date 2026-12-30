import unittest
from final_demo import response_section


class ResponseDashboardTests(unittest.TestCase):
    def test_dashboard_discloses_automated_limits_and_counts(self):
        html=response_section()
        self.assertIn("自动标签",html)
        self.assertIn("不能解释为越狱 ASR",html)
        self.assertIn("qwen15",html)
        self.assertIn("qwen3",html)
        self.assertIn("在线防御链",html)
