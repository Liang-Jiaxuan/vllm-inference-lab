"""用假数据检查多轮吞吐的均值和波动。不加载模型。"""

import statistics
import unittest

from vllm_lab.bench_throughput import summarize_rounds


class ThroughputSummaryTest(unittest.TestCase):
    def test_mean_std_and_rates_come_from_rounds(self):
        """均值、样本标准差、QPS 和 token/s 都由各轮原始时间复算。"""
        rounds = [
            {"time": 2.0, "gen_tokens": 100},
            {"time": 4.0, "gen_tokens": 100},
            {"time": 6.0, "gen_tokens": 120},
        ]
        summary = summarize_rounds(rounds, n_prompts=10)
        times = [2.0, 4.0, 6.0]
        self.assertEqual(summary["time_mean"], statistics.mean(times))
        self.assertEqual(summary["time_std"], statistics.stdev(times))
        self.assertEqual(summary["time_min"], 2.0)
        self.assertEqual(summary["time_max"], 6.0)
        self.assertEqual(summary["gen_tokens"], [100, 100, 120])
        self.assertAlmostEqual(summary["qps_mean"], statistics.mean([5.0, 2.5, 10 / 6]))
        self.assertAlmostEqual(
            summary["tps_mean"], statistics.mean([50.0, 25.0, 20.0])
        )

    def test_one_round_cannot_compute_sample_std(self):
        """只有一轮时不能计算样本标准差。"""
        with self.assertRaises(ValueError):
            summarize_rounds([{"time": 1.0, "gen_tokens": 10}], n_prompts=10)


if __name__ == "__main__":
    unittest.main()
