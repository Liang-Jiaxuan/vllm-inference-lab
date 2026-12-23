"""HTTP 并发测量的汇总。不调用模型。"""

from __future__ import annotations

import statistics


def percentile(values: list[float], p: float) -> float:
    """线性插值分位数。p 取 0 到 1。空列表不能计算。"""
    if not values:
        raise ValueError("空列表不能计算分位数")
    if p < 0 or p > 1:
        raise ValueError("分位数必须在 0 到 1 之间")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * p
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    weight = index - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def summarize_latencies(latencies: list[float]) -> dict:
    if not latencies:
        raise ValueError("没有延迟样本")
    return {
        "latency_mean": statistics.mean(latencies),
        "latency_p50": percentile(latencies, 0.50),
        "latency_p95": percentile(latencies, 0.95),
        "latency_p99": percentile(latencies, 0.99),
        "latency_min": min(latencies),
        "latency_max": max(latencies),
    }


def summarize_rounds(rounds: list[dict], n_prompts: int) -> dict:
    """由各轮墙钟、成功数和生成 token 计算均值与波动。"""
    if len(rounds) < 2:
        raise ValueError("至少两轮才能计算样本标准差")
    times = [row["time"] for row in rounds]
    qps_values = [row["ok"] / row["time"] for row in rounds]
    tps_values = [row["gen_tokens"] / row["time"] for row in rounds]
    p95_values = [row["latency_p95"] for row in rounds]
    return {
        "n_prompts": n_prompts,
        "time_mean": statistics.mean(times),
        "time_std": statistics.stdev(times),
        "time_min": min(times),
        "time_max": max(times),
        "qps_mean": statistics.mean(qps_values),
        "qps_std": statistics.stdev(qps_values),
        "tps_mean": statistics.mean(tps_values),
        "tps_std": statistics.stdev(tps_values),
        "latency_p95_mean": statistics.mean(p95_values),
        "ok": [row["ok"] for row in rounds],
        "errors": [row["errors"] for row in rounds],
        "gen_tokens": [row["gen_tokens"] for row in rounds],
    }
