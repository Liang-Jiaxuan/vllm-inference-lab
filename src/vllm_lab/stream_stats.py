"""流式延迟的汇总。不调用模型。"""

from __future__ import annotations

import statistics

from vllm_lab.http_stats import percentile


def time_per_output_token(e2e: float, ttft: float, completion_tokens: int) -> float | None:
    """首 token 之后，每个后续生成 token 的平均时间。不足 2 个 token 时不能计算。"""
    if completion_tokens < 2:
        return None
    return (e2e - ttft) / (completion_tokens - 1)


def summarize_metric(values: list[float]) -> dict:
    if not values:
        raise ValueError("没有延迟样本")
    return {
        "mean": statistics.mean(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "min": min(values),
        "max": max(values),
    }


def summarize_stream_round(records: list[dict]) -> dict:
    ok_records = [row for row in records if row["ok"]]
    if not ok_records:
        raise ValueError("这一轮没有成功请求")
    ttft_values = [row["ttft"] for row in ok_records]
    e2e_values = [row["e2e"] for row in ok_records]
    tpot_values = [row["tpot"] for row in ok_records if row["tpot"] is not None]
    summary = {
        "ttft": summarize_metric(ttft_values),
        "e2e": summarize_metric(e2e_values),
    }
    if tpot_values:
        summary["tpot"] = summarize_metric(tpot_values)
    else:
        summary["tpot"] = None
    return summary


def summarize_stream_rounds(rounds: list[dict]) -> dict:
    """由各轮墙钟和该轮分位数计算均值与样本标准差。"""
    if len(rounds) < 2:
        raise ValueError("至少两轮才能计算样本标准差")
    times = [row["time"] for row in rounds]
    qps_values = [row["ok"] / row["time"] for row in rounds]
    tps_values = [row["gen_tokens"] / row["time"] for row in rounds]
    ttft_p95_values = [row["ttft"]["p95"] for row in rounds]
    e2e_p95_values = [row["e2e"]["p95"] for row in rounds]
    tpot_mean_values = [row["tpot"]["mean"] for row in rounds]
    ttft_mean_values = [row["ttft"]["mean"] for row in rounds]
    e2e_mean_values = [row["e2e"]["mean"] for row in rounds]
    return {
        "time_mean": statistics.mean(times),
        "time_std": statistics.stdev(times),
        "time_min": min(times),
        "time_max": max(times),
        "qps_mean": statistics.mean(qps_values),
        "qps_std": statistics.stdev(qps_values),
        "tps_mean": statistics.mean(tps_values),
        "tps_std": statistics.stdev(tps_values),
        "ttft_mean": statistics.mean(ttft_mean_values),
        "ttft_std": statistics.stdev(ttft_mean_values),
        "ttft_p95_mean": statistics.mean(ttft_p95_values),
        "ttft_p95_std": statistics.stdev(ttft_p95_values),
        "e2e_mean": statistics.mean(e2e_mean_values),
        "e2e_std": statistics.stdev(e2e_mean_values),
        "e2e_p95_mean": statistics.mean(e2e_p95_values),
        "e2e_p95_std": statistics.stdev(e2e_p95_values),
        "tpot_mean": statistics.mean(tpot_mean_values),
        "tpot_std": statistics.stdev(tpot_mean_values),
        "ok": [row["ok"] for row in rounds],
        "errors": [row["errors"] for row in rounds],
        "gen_tokens": [row["gen_tokens"] for row in rounds],
    }
