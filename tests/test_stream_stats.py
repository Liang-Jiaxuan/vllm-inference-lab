"""用假数据检查流式延迟汇总。不加载模型。"""

import statistics
import unittest

from vllm_lab.http_stats import percentile
from vllm_lab.stream_stats import (
    summarize_metric,
    summarize_stream_round,
    summarize_stream_rounds,
    time_per_output_token,
)


class StreamStatsTest(unittest.TestCase):
    def test_tpot_uses_tokens_after_the_first(self):
        self.assertEqual(time_per_output_token(1.0, 0.2, 5), 0.2)
        self.assertIsNone(time_per_output_token(1.0, 0.2, 1))
        self.assertIsNone(time_per_output_token(1.0, 0.2, 0))

    def test_metric_summary_matches_percentile(self):
        values = [0.4, 0.1, 0.3, 0.2]
        summary = summarize_metric(values)
        self.assertEqual(summary["mean"], statistics.mean(values))
        self.assertEqual(summary["min"], 0.1)
        self.assertEqual(summary["max"], 0.4)
        self.assertEqual(summary["p50"], percentile(values, 0.50))
        self.assertEqual(summary["p95"], percentile(values, 0.95))

    def test_round_summary_skips_failed_requests(self):
        records = [
            {"ok": True, "ttft": 0.1, "e2e": 1.0, "tpot": 0.09},
            {"ok": False, "ttft": None, "e2e": 0.2, "tpot": None},
            {"ok": True, "ttft": 0.3, "e2e": 1.4, "tpot": 0.11},
        ]
        summary = summarize_stream_round(records)
        self.assertEqual(summary["ttft"]["mean"], statistics.mean([0.1, 0.3]))
        self.assertEqual(summary["e2e"]["max"], 1.4)
        self.assertEqual(summary["tpot"]["mean"], statistics.mean([0.09, 0.11]))

    def test_round_means_use_each_round(self):
        rounds = [
            {
                "time": 2.0,
                "ok": 10,
                "errors": 0,
                "gen_tokens": 100,
                "ttft": {"mean": 0.10, "p95": 0.20},
                "e2e": {"mean": 1.00, "p95": 1.20},
                "tpot": {"mean": 0.05},
            },
            {
                "time": 4.0,
                "ok": 10,
                "errors": 0,
                "gen_tokens": 80,
                "ttft": {"mean": 0.30, "p95": 0.40},
                "e2e": {"mean": 2.00, "p95": 2.40},
                "tpot": {"mean": 0.07},
            },
            {
                "time": 5.0,
                "ok": 8,
                "errors": 2,
                "gen_tokens": 70,
                "ttft": {"mean": 0.50, "p95": 0.60},
                "e2e": {"mean": 3.00, "p95": 3.60},
                "tpot": {"mean": 0.09},
            },
        ]
        summary = summarize_stream_rounds(rounds)
        self.assertEqual(summary["time_mean"], statistics.mean([2.0, 4.0, 5.0]))
        self.assertEqual(summary["time_std"], statistics.stdev([2.0, 4.0, 5.0]))
        self.assertAlmostEqual(summary["qps_mean"], statistics.mean([5.0, 2.5, 1.6]))
        self.assertAlmostEqual(summary["tps_mean"], statistics.mean([50.0, 20.0, 14.0]))
        self.assertEqual(summary["ttft_p95_mean"], statistics.mean([0.20, 0.40, 0.60]))
        self.assertEqual(summary["tpot_mean"], statistics.mean([0.05, 0.07, 0.09]))
        self.assertEqual(summary["ok"], [10, 10, 8])
        self.assertEqual(summary["errors"], [0, 0, 2])

    def test_one_round_cannot_compute_sample_std(self):
        with self.assertRaises(ValueError):
            summarize_stream_rounds(
                [{
                    "time": 1.0,
                    "ok": 10,
                    "errors": 0,
                    "gen_tokens": 10,
                    "ttft": {"mean": 0.1, "p95": 0.2},
                    "e2e": {"mean": 1.0, "p95": 1.2},
                    "tpot": {"mean": 0.05},
                }]
            )


if __name__ == "__main__":
    unittest.main()
