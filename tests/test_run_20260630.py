"""用 2026-06-30 和 2026-07-01 的 JSON 复算吞吐和 Schema 计数。不加载模型。"""

import json
import unittest

from vllm_lab import config


class BaselineResultTest(unittest.TestCase):
    def test_throughput_file_keeps_full_precision(self):
        """2026-06-30 的四舍五入数字必须能在原始 JSON 里找到完整值。"""
        text = config.THROUGHPUT_20260630_JSON.read_text(encoding="utf-8")
        self.assertIn("0.46258819474905827", text)
        self.assertIn("35.8783809330406", text)
        self.assertIn("3243.4056363468703", text)

    def test_throughput_qps_and_tps_match_counts(self):
        """QPS 是请求数除以墙钟时间，生成吞吐是生成 token 数除以墙钟时间。"""
        data = json.loads(config.THROUGHPUT_20260630_JSON.read_text(encoding="utf-8"))
        self.assertEqual(data["n_prompts"], 50)
        self.assertEqual(data["max_new_tokens"], 100)
        self.assertEqual(data["results"]["vllm"]["gen_tokens"], 4520)
        for name in ("serial", "batch", "vllm"):
            row = data["results"][name]
            self.assertAlmostEqual(row["qps"], data["n_prompts"] / row["time"])
            self.assertAlmostEqual(row["tps"], row["gen_tokens"] / row["time"])

    def test_schema_counts(self):
        """两种工具的完整 Schema 通过数相加为 72、73 和 100。"""
        data = json.loads(
            config.FUNCTION_CALL_20260701_JSON.read_text(encoding="utf-8")
        )
        raw = 0
        response_format = 0
        guided = 0
        for tool in ("stock", "order"):
            self.assertEqual(data[tool]["n"], 50)
            raw += data[tool]["stats"]["raw"]["schema_valid"]
            response_format += data[tool]["stats"]["response_format"]["schema_valid"]
            guided += data[tool]["stats"]["guided_json"]["schema_valid"]
        self.assertEqual((raw, response_format, guided), (72, 73, 100))


if __name__ == "__main__":
    unittest.main()
