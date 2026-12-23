"""
流式延迟测量：对已启动的 vLLM OpenAI 服务发 stream chat 请求。

复用离线吞吐的 50 条 Prompt。temperature=0，max_tokens=100，
repetition_penalty=1.0。先预热，再按并发 1 串行跑 5 轮。
结果写到 data/runs/<日期>/<时间戳>/http_stream_results.json。

使用方式（需先启动 vLLM server，在仓库根目录执行）：
  PYTHONPATH=src python -m vllm_lab.bench_stream
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI

from vllm_lab.bench_throughput import PROMPTS
from vllm_lab.config import SERVED_MODEL_NAME, new_run_dir
from vllm_lab.stream_stats import summarize_stream_round, summarize_stream_rounds, time_per_output_token

BASE_URL = "http://localhost:8000/v1"
N_PROMPTS = 50
MAX_TOKENS = 100
TEMPERATURE = 0
REPETITION_PENALTY = 1.0
CONCURRENCY = 1
ROUNDS = 5
WARMUP_REQUESTS = 4
REQUEST_TIMEOUT = 120.0


def make_client() -> OpenAI:
    return OpenAI(api_key="EMPTY", base_url=BASE_URL, timeout=REQUEST_TIMEOUT)


def run_one(client: OpenAI, prompt: str) -> dict:
    t0 = time.perf_counter()
    ttft = None
    parts: list[str] = []
    usage = None
    content_chunks = 0
    try:
        stream = client.chat.completions.create(
            model=SERVED_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"repetition_penalty": REPETITION_PENALTY},
        )
        for chunk in stream:
            now = time.perf_counter()
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None) or ""
            if content:
                content_chunks += 1
                if ttft is None:
                    ttft = now - t0
                parts.append(content)
        e2e = time.perf_counter() - t0
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        if ttft is None:
            raise RuntimeError("流式响应没有非空 content")
        if completion_tokens is None:
            raise RuntimeError("流式响应没有 usage.completion_tokens")
        tpot = time_per_output_token(e2e, ttft, completion_tokens)
        return {
            "ok": True,
            "ttft": ttft,
            "e2e": e2e,
            "tpot": tpot,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "content_chunks": content_chunks,
            "output": "".join(parts),
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "ttft": ttft,
            "e2e": time.perf_counter() - t0,
            "tpot": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "content_chunks": content_chunks,
            "output": "".join(parts),
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_round(client: OpenAI) -> dict:
    records = []
    t0 = time.perf_counter()
    for prompt in PROMPTS:
        records.append(run_one(client, prompt))
    wall = time.perf_counter() - t0
    ok_records = [row for row in records if row["ok"]]
    gen_tokens = sum(row["completion_tokens"] or 0 for row in ok_records)
    summary = {
        "concurrency": CONCURRENCY,
        "time": wall,
        "ok": len(ok_records),
        "errors": N_PROMPTS - len(ok_records),
        "qps": (len(ok_records) / wall) if wall else 0.0,
        "gen_tokens": gen_tokens,
        "tps": (gen_tokens / wall) if wall else 0.0,
        "requests": records,
    }
    if ok_records:
        summary.update(summarize_stream_round(records))
    return summary


def warmup(client: OpenAI) -> None:
    for prompt in PROMPTS[:WARMUP_REQUESTS]:
        result = run_one(client, prompt)
        if not result["ok"]:
            raise SystemExit(f"预热失败：{result['error']}")


def default_out_path() -> Path:
    return new_run_dir() / "http_stream_results.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None, help="结果保存路径。省略时写入新的时间戳目录。")
    args = parser.parse_args()

    client = make_client()
    models = client.models.list()
    served = [item.id for item in models.data]
    if SERVED_MODEL_NAME not in served:
        raise SystemExit(f"服务上没有 {SERVED_MODEL_NAME}，当前是 {served}")

    print(f"warmup {WARMUP_REQUESTS} requests")
    warmup(client)

    print(f"concurrency={CONCURRENCY}")
    rounds = []
    for index in range(ROUNDS):
        row = run_round(client)
        rounds.append(row)
        print(
            f"  round {index + 1}/{ROUNDS}  {row['time']:.6f}s  "
            f"ok {row['ok']}/{N_PROMPTS}  "
            f"ttft_p95 {row['ttft']['p95']:.6f}s  "
            f"tpot_mean {row['tpot']['mean']:.6f}s"
        )
    summary = summarize_stream_rounds(rounds)

    payload = {
        "base_url": BASE_URL,
        "model": SERVED_MODEL_NAME,
        "n_prompts": N_PROMPTS,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "repetition_penalty": REPETITION_PENALTY,
        "stream": True,
        "stream_options": {"include_usage": True},
        "concurrency": CONCURRENCY,
        "rounds": ROUNDS,
        "warmup_requests": WARMUP_REQUESTS,
        "clock": "time.perf_counter",
        "ttft_definition": "request start to first non-empty content delta",
        "e2e_definition": "request start to stream end",
        "tpot_definition": "(e2e - ttft) / (completion_tokens - 1)",
        "percentile_method": "linear interpolation, index (n-1)*p",
        "qps_definition": "ok / time, then mean of per-round qps",
        "round_results": rounds,
        **summary,
    }

    out_path = Path(args.out) if args.out else default_out_path()
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
