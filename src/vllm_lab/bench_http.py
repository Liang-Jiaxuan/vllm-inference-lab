"""
HTTP 并发测量：对已启动的 vLLM OpenAI 服务发 chat 请求。

复用离线吞吐的 50 条 Prompt。temperature=0，max_tokens=100，
repetition_penalty=1.0。先预热，再按并发 1、4、8、16 各跑 5 轮。
结果写到 data/runs/<日期>/<时间戳>/http_concurrency_results.json。

使用方式（需先启动 vLLM server，在仓库根目录执行）：
  PYTHONPATH=src python -m vllm_lab.bench_http
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI

from vllm_lab.bench_throughput import PROMPTS
from vllm_lab.config import SERVED_MODEL_NAME, new_run_dir
from vllm_lab.http_stats import summarize_latencies, summarize_rounds

BASE_URL = "http://localhost:8000/v1"
N_PROMPTS = 50
MAX_TOKENS = 100
TEMPERATURE = 0
REPETITION_PENALTY = 1.0
CONCURRENCY_LEVELS = (1, 4, 8, 16)
ROUNDS = 5
WARMUP_REQUESTS = 4
REQUEST_TIMEOUT = 120.0


def make_client() -> OpenAI:
    return OpenAI(api_key="EMPTY", base_url=BASE_URL, timeout=REQUEST_TIMEOUT)


def run_one(client: OpenAI, prompt: str) -> dict:
    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=SERVED_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            extra_body={"repetition_penalty": REPETITION_PENALTY},
        )
        latency = time.perf_counter() - t0
        usage = resp.usage
        text = ""
        if resp.choices and resp.choices[0].message:
            text = resp.choices[0].message.content or ""
        return {
            "ok": True,
            "latency": latency,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "output": text,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "latency": time.perf_counter() - t0,
            "prompt_tokens": None,
            "completion_tokens": None,
            "output": "",
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_round(client: OpenAI, concurrency: int) -> dict:
    records = [None] * N_PROMPTS
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(run_one, client, prompt): index
            for index, prompt in enumerate(PROMPTS)
        }
        for future in as_completed(futures):
            records[futures[future]] = future.result()
    wall = time.perf_counter() - t0
    ok_records = [row for row in records if row["ok"]]
    latencies = [row["latency"] for row in ok_records]
    gen_tokens = sum(row["completion_tokens"] or 0 for row in ok_records)
    summary = {
        "concurrency": concurrency,
        "time": wall,
        "ok": len(ok_records),
        "errors": N_PROMPTS - len(ok_records),
        "qps": (len(ok_records) / wall) if wall else 0.0,
        "gen_tokens": gen_tokens,
        "tps": (gen_tokens / wall) if wall else 0.0,
        "requests": records,
    }
    if latencies:
        summary.update(summarize_latencies(latencies))
    return summary


def warmup(client: OpenAI) -> None:
    for prompt in PROMPTS[:WARMUP_REQUESTS]:
        result = run_one(client, prompt)
        if not result["ok"]:
            raise SystemExit(f"预热失败：{result['error']}")


def default_out_path() -> Path:
    return new_run_dir() / "http_concurrency_results.json"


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

    by_level = {}
    for concurrency in CONCURRENCY_LEVELS:
        print(f"concurrency={concurrency}")
        rounds = []
        for index in range(ROUNDS):
            row = run_round(client, concurrency)
            rounds.append(row)
            print(
                f"  round {index + 1}/{ROUNDS}  {row['time']:.6f}s  "
                f"ok {row['ok']}/{N_PROMPTS}  qps {row['qps']:.6f}"
            )
        summary = summarize_rounds(rounds, N_PROMPTS)
        by_level[str(concurrency)] = {
            "concurrency": concurrency,
            "rounds": rounds,
            **summary,
        }

    payload = {
        "base_url": BASE_URL,
        "model": SERVED_MODEL_NAME,
        "n_prompts": N_PROMPTS,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "repetition_penalty": REPETITION_PENALTY,
        "concurrency_levels": list(CONCURRENCY_LEVELS),
        "rounds": ROUNDS,
        "warmup_requests": WARMUP_REQUESTS,
        "clock": "time.perf_counter",
        "percentile_method": "linear interpolation, index (n-1)*p",
        "qps_definition": "ok / time, then mean of per-round qps",
        "results": by_level,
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
