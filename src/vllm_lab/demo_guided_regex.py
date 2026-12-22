"""
guided_regex：输出必须匹配指定正则。

两个任务：
  - 日期：匹配 \\d{4}-\\d{2}-\\d{2}
  - 股票代码：匹配 \\d{6}

格式通过之后，再核对日期是不是日历日期、代码是不是输入里的代码。

使用方式（需先启动 vLLM server，在仓库根目录执行）：
  PYTHONPATH=src python -m vllm_lab.demo_guided_regex
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI

from vllm_lab.config import new_run_dir
from vllm_lab.semantics import check_regex_date, check_regex_stock

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
MODEL = "qwen2.5-0.5b"

# ── 任务 1：日期标准化 ────────────────────────────────────────────────
DATE_REGEX = r"\d{4}-\d{2}-\d{2}"
DATE_SYSTEM = "你是日期抽取助手。从用户输入中抽取日期，严格用 YYYY-MM-DD 格式输出，不输出任何其他文字。"
DATE_CASES = [
    {"user": "2024年5月12日", "expected": "2024-05-12"},
    {"user": "2023/12/1 下午开会", "expected": "2023-12-01"},
    {"user": "三月三号我去北京", "expected": None},
    {"user": "2024.11.30 是截止日期", "expected": "2024-11-30"},
    {"user": "明天（假设今天是2026-05-11）", "expected": "2026-05-12"},
    {"user": "2024 年 10 月的第一天", "expected": "2024-10-01"},
]

# ── 任务 2：股票代码抽取 ──────────────────────────────────────────────
STOCK_REGEX = r"\d{6}"
STOCK_SYSTEM = "你是股票代码抽取助手。从用户输入中找到 A 股代码（6 位数字），直接输出代码，不输出任何其他文字。"
STOCK_CASES = [
    {"user": "帮我查 600000 浦发银行", "expected": "600000"},
    {"user": "code: 000001 平安银行", "expected": "000001"},
    {"user": "茅台的代码是 600519", "expected": "600519"},
    {"user": "六零零五一九", "expected": "600519"},
    {"user": "股票代码：300750（宁德时代）", "expected": "300750"},
]


def run_generate(system: str, user: str, regex: str | None = None,
                 repetition_penalty: float | None = None) -> tuple[str, float]:
    t0 = time.time()
    extra = {}
    if regex:
        extra["guided_regex"] = regex
    if repetition_penalty is not None:
        extra["repetition_penalty"] = repetition_penalty
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0,
        max_tokens=30,
        extra_body=extra,
    )
    return resp.choices[0].message.content.strip(), time.time() - t0


def matches(pattern: str, text: str) -> bool:
    return bool(re.fullmatch(pattern, text))


def run_section(title: str, system: str, regex: str, cases: list[dict],
                kind: str, repetition_penalty: float | None = None) -> dict:
    print("=" * 70)
    print(f"  {title}")
    print(f"  正则: {regex}")
    if repetition_penalty is not None:
        print(f"  repetition_penalty={repetition_penalty}")
    print("=" * 70)
    raw_ok = 0
    guided_ok = 0
    raw_calendar_or_expected = 0
    guided_calendar_or_expected = 0
    records = []
    print(f"\n{'输入':<35}{'裸 prompt':<25}{'guided_regex':<15}")
    print("-" * 75)
    for case in cases:
        user = case["user"]
        expected = case["expected"]
        raw_out, raw_dt = run_generate(
            system, user, repetition_penalty=repetition_penalty,
        )
        guided_out, guided_dt = run_generate(
            system, user, regex, repetition_penalty=repetition_penalty,
        )
        if kind == "date":
            raw_sem = check_regex_date(raw_out, expected)
            guided_sem = check_regex_date(guided_out, expected)
            raw_extra_ok = raw_sem["calendar_ok"] and (
                raw_sem["expected_ok"] is not False
            )
            guided_extra_ok = guided_sem["calendar_ok"] and (
                guided_sem["expected_ok"] is not False
            )
        else:
            raw_sem = check_regex_stock(user, raw_out, expected)
            guided_sem = check_regex_stock(user, guided_out, expected)
            raw_extra_ok = raw_sem["expected_ok"] is not False
            guided_extra_ok = guided_sem["expected_ok"] is not False
        raw_match = matches(regex, raw_out)
        guided_match = matches(regex, guided_out)
        if raw_match:
            raw_ok += 1
        if guided_match:
            guided_ok += 1
        if raw_match and raw_extra_ok:
            raw_calendar_or_expected += 1
        if guided_match and guided_extra_ok:
            guided_calendar_or_expected += 1
        flag_raw = "✓" if raw_match else "✗"
        flag_guided = "✓" if guided_match else "✗"
        raw_disp = raw_out[:22] + "…" if len(raw_out) > 22 else raw_out
        print(f"{user:<33}  {flag_raw} {raw_disp:<20}  {flag_guided} {guided_out}")
        records.append({
            "user": user,
            "expected": expected,
            "raw": {
                "output": raw_out,
                "latency": raw_dt,
                "format_ok": raw_match,
                "semantic": raw_sem,
            },
            "guided_regex": {
                "output": guided_out,
                "latency": guided_dt,
                "format_ok": guided_match,
                "semantic": guided_sem,
            },
        })
    n = len(cases)
    print("-" * 75)
    print(f"格式合法率：裸 prompt {raw_ok}/{n} ({100*raw_ok/n:.0f}%)  |  "
          f"guided_regex {guided_ok}/{n} ({100*guided_ok/n:.0f}%)")
    print(f"格式合法且语义核对通过：裸 prompt {raw_calendar_or_expected}/{n}  |  "
          f"guided_regex {guided_calendar_or_expected}/{n}\n")
    return {
        "n": n,
        "regex": regex,
        "stats": {
            "raw": {
                "format_ok": raw_ok,
                "format_and_semantic_ok": raw_calendar_or_expected,
            },
            "guided_regex": {
                "format_ok": guided_ok,
                "format_and_semantic_ok": guided_calendar_or_expected,
            },
        },
        "cases": records,
    }


def default_out_path() -> str:
    return str(new_run_dir() / "guided_regex_results.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None,
                        help="结果保存路径。省略时写入 data/runs/<日期>/<时间戳>/")
    parser.add_argument("--repetition-penalty", type=float, default=None,
                        help="传给服务的 repetition_penalty。省略时不传，由服务默认值决定。")
    args = parser.parse_args()

    date_result = run_section(
        "任务 1：日期标准化 → YYYY-MM-DD",
        DATE_SYSTEM, DATE_REGEX, DATE_CASES, "date",
        repetition_penalty=args.repetition_penalty,
    )
    stock_result = run_section(
        "任务 2：A 股代码抽取 → 6 位数字",
        STOCK_SYSTEM, STOCK_REGEX, STOCK_CASES, "stock",
        repetition_penalty=args.repetition_penalty,
    )

    print("=" * 70)
    print("  格式合法只说明输出匹配正则。日期还要是日历日期，代码还要等于输入里的代码。")
    print("=" * 70)

    out_path = args.out or default_out_path()
    if not os.path.isabs(out_path):
        out_path = os.path.join(os.getcwd(), out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    payload = {
        "temperature": 0,
        "max_tokens": 30,
        "repetition_penalty": args.repetition_penalty,
        "date": date_result,
        "stock": stock_result,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n详细结果已保存：{out_path}")


if __name__ == "__main__":
    main()
