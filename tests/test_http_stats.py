"""用假数据检查 HTTP 并发汇总。不加载模型。"""

import statistics
import unittest

from vllm_lab.http_stats import percentile, summarize_latencies, summarize_rounds


class HttpStatsTest(unittest.TestCase):
    def test_percentile_interpolates(self):
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(percentile(values, 0.0), 1.0)
        self.assertEqual(percentile(values, 1.0), 4.0)
        self.assertEqual(percentile(values, 0.5), 2.5)

    def test_latency_summary_uses_success_samples(self):
        latencies = [0.4, 0.1, 0.3, 0.2]
        summary = summarize_latencies(latencies)
        self.assertEqual(summary["latency_mean"], statistics.mean(latencies))
        self.assertEqual(summary["latency_min"], 0.1)
        self.assertEqual(summary["latency_max"], 0.4)
        self.assertEqual(summary["latency_p50"], percentile(latencies, 0.50))
        self.assertEqual(summary["latency_p95"], percentile(latencies, 0.95))

    def test_round_summary_means_qps_from_each_round(self):
        rounds = [
            {
                "time": 2.0,
                "ok": 10,
                "errors": 0,
                "gen_tokens": 100,
                "latency_p95": 0.4,
            },
            {
                "time": 4.0,
                "ok": 10,
                "errors": 0,
                "gen_tokens": 80,
                "latency_p95": 0.8,
            },
            {
                "time": 5.0,
                "ok": 8,
                "errors": 2,
                "gen_tokens": 70,
                "latency_p95": 1.0,
            },
        ]
        summary = summarize_rounds(rounds, n_prompts=10)
        self.assertEqual(summary["time_mean"], statistics.mean([2.0, 4.0, 5.0]))
        self.assertEqual(summary["time_std"], statistics.stdev([2.0, 4.0, 5.0]))
        self.assertAlmostEqual(
            summary["qps_mean"], statistics.mean([5.0, 2.5, 1.6])
        )
        self.assertAlmostEqual(
            summary["tps_mean"], statistics.mean([50.0, 20.0, 14.0])
        )
        self.assertEqual(summary["latency_p95_mean"], statistics.mean([0.4, 0.8, 1.0]))
        self.assertEqual(summary["ok"], [10, 10, 8])
        self.assertEqual(summary["errors"], [0, 0, 2])

    def test_one_round_cannot_compute_sample_std(self):
        with self.assertRaises(ValueError):
            summarize_rounds(
                [{
                    "time": 1.0,
                    "ok": 10,
                    "errors": 0,
                    "gen_tokens": 10,
                    "latency_p95": 0.2,
                }],
                n_prompts=10,
            )


if __name__ == "__main__":
    unittest.main()
