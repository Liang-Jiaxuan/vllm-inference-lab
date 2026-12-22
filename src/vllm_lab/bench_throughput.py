"""
吞吐对比：transformers 串行 / transformers batch=8 / vLLM 批处理

50 个长短混合的问答 prompt，每条最多生成 100 个 token。
加载和预热不计入墙钟。每条路线先预热，再在计时前后做 CUDA 同步，重复 5 轮。
结果写均值、样本标准差、最小和最大。另外每条路线再跑 1 轮不同步计时，不并进均值。
柱状图用 5 轮均值，写到 data/runs/<日期>/<时间戳>/throughput_comparison.png。

使用方式（先停掉 vLLM server，在仓库根目录运行）：
  PYTHONPATH=src python -m vllm_lab.bench_throughput
"""

import gc
import json
import statistics
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from vllm_lab.config import new_run_dir, require_model_path

# ── 配置 ──────────────────────────────────────────────────────────────
MODEL_PATH = ""
N_PROMPTS = 50
MAX_NEW_TOKENS = 100
BATCH_SIZE = 8
ROUNDS = 5

# ── 测试 prompts（长短混合，模拟真实业务）────────────────────────────
SHORT_QUESTIONS = [
    "什么是股票？", "什么是基金？", "什么是ETF？", "什么是债券？", "什么是期权？",
    "什么是熊市？", "什么是牛市？", "什么是PE？", "什么是ROE？", "什么是毛利率？",
]
MEDIUM_QUESTIONS = [
    "解释一下价值投资和趋势投资的区别。",
    "什么情况下应该止损？",
    "为什么会出现股市崩盘？",
    "沪深300和中证500有什么区别？",
    "什么是量化交易？",
    "基金定投的优势是什么？",
    "股票回购对股价有什么影响？",
    "可转债有哪些特点？",
    "如何判断一家公司是否值得投资？",
    "什么是做市商制度？",
]
LONG_QUESTIONS = [
    "请详细介绍一下巴菲特的投资理念及其核心原则，并举例说明。",
    "解释下现金流折现（DCF）估值法的基本步骤、使用的参数以及它的局限性。",
    "比较A股和美股在交易制度、监管环境、投资者结构等方面的主要差异。",
    "什么是技术分析？它和基本面分析有什么区别？两种方法各自的适用场景是什么？",
    "详细解释资产配置的核心思想，常见的几种配置模型，以及如何根据个人风险偏好调整。",
]
PROMPTS = (SHORT_QUESTIONS * 3 + MEDIUM_QUESTIONS * 1 + LONG_QUESTIONS * 2)[:N_PROMPTS]
assert len(PROMPTS) == N_PROMPTS


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def jsonable_config(cfg) -> dict:
    raw = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    out = {}
    for key, value in raw.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        elif isinstance(value, (list, tuple)):
            out[key] = list(value)
    return out


def summarize_rounds(rounds: list[dict], n_prompts: int) -> dict:
    """由各轮墙钟时间和生成 token 数计算均值与波动。"""
    if len(rounds) < 2:
        raise ValueError("至少两轮才能计算样本标准差")
    times = [row["time"] for row in rounds]
    qps_values = [n_prompts / row["time"] for row in rounds]
    tps_values = [row["gen_tokens"] / row["time"] for row in rounds]
    return {
        "rounds": rounds,
        "time_mean": statistics.mean(times),
        "time_std": statistics.stdev(times),
        "time_min": min(times),
        "time_max": max(times),
        "qps_mean": statistics.mean(qps_values),
        "qps_std": statistics.stdev(qps_values),
        "tps_mean": statistics.mean(tps_values),
        "tps_std": statistics.stdev(tps_values),
        "gen_tokens": [row["gen_tokens"] for row in rounds],
    }


def timed_call(fn, sync: bool):
    if sync:
        cuda_sync()
    t0 = time.perf_counter()
    result = fn()
    if sync:
        cuda_sync()
    return time.perf_counter() - t0, result


# ══════════════════════════════════════════════════════════════════════
#                     模式 A+B: transformers
# ══════════════════════════════════════════════════════════════════════

def bench_transformers(prompts: list[str]) -> tuple[dict, dict, dict]:
    print("\n" + "=" * 70)
    print("  加载 transformers Qwen2.5-0.5B-Instruct")
    print("=" * 70)
    from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float16, device_map="cuda",
    )
    model.eval()

    gen_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
        pad_token_id=tokenizer.pad_token_id,
    )
    effective_config, _ = model._prepare_generation_config(gen_config)
    generation_record = {
        "model_generation_config": jsonable_config(model.generation_config),
        "passed_generation_config": jsonable_config(gen_config),
        "effective_generation_config": jsonable_config(effective_config),
    }

    def make_prompt(q: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False, add_generation_prompt=True,
        )

    chat_prompts = [make_prompt(q) for q in prompts]

    def run_serial(items: list[str]) -> int:
        total_tokens = 0
        for p in items:
            inputs = tokenizer(p, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = model.generate(**inputs, generation_config=gen_config)
            gen_ids = out[0, inputs["input_ids"].shape[1]:]
            total_tokens += len(gen_ids)
        return total_tokens

    def run_batch(items: list[str]) -> int:
        tokenizer.padding_side = "left"
        total_tokens = 0
        for i in range(0, len(items), BATCH_SIZE):
            batch = items[i:i + BATCH_SIZE]
            enc = tokenizer(batch, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                out = model.generate(**enc, generation_config=gen_config)
            gen_ids = out[:, enc["input_ids"].shape[1]:]
            for row in gen_ids:
                total_tokens += (row != tokenizer.pad_token_id).sum().item()
        return total_tokens

    print("\n[A] 预热：串行 1 条，不计时")
    run_serial(chat_prompts[:1])
    print(f"[B] 预热：batch={BATCH_SIZE} 的第一批，不计时")
    run_batch(chat_prompts[:BATCH_SIZE])

    serial_rounds = []
    print("\n[A] transformers 串行，同步计时 5 轮...")
    for i in range(ROUNDS):
        dt, gen_tokens = timed_call(lambda: run_serial(chat_prompts), sync=True)
        serial_rounds.append({"time": dt, "gen_tokens": gen_tokens})
        print(f"    第 {i+1}/{ROUNDS} 轮  {dt:.6f}s  tokens {gen_tokens}")

    batch_rounds = []
    print(f"\n[B] transformers batch={BATCH_SIZE}，同步计时 5 轮...")
    for i in range(ROUNDS):
        dt, gen_tokens = timed_call(lambda: run_batch(chat_prompts), sync=True)
        batch_rounds.append({"time": dt, "gen_tokens": gen_tokens})
        print(f"    第 {i+1}/{ROUNDS} 轮  {dt:.6f}s  tokens {gen_tokens}")

    print("\n不同步计时各 1 轮，不并进均值...")
    serial_unsync_dt, serial_unsync_tokens = timed_call(
        lambda: run_serial(chat_prompts), sync=False
    )
    batch_unsync_dt, batch_unsync_tokens = timed_call(
        lambda: run_batch(chat_prompts), sync=False
    )

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    synced = {
        "serial": summarize_rounds(serial_rounds, len(prompts)),
        "batch": summarize_rounds(batch_rounds, len(prompts)),
    }
    unsynced = {
        "serial": {"time": serial_unsync_dt, "gen_tokens": serial_unsync_tokens},
        "batch": {"time": batch_unsync_dt, "gen_tokens": batch_unsync_tokens},
    }
    return synced, unsynced, generation_record


# ══════════════════════════════════════════════════════════════════════
#                     模式 C: vLLM
# ══════════════════════════════════════════════════════════════════════

def bench_vllm(prompts: list[str]) -> tuple[dict, dict]:
    print("\n" + "=" * 70)
    print("  加载 vLLM Qwen2.5-0.5B-Instruct")
    print("=" * 70)
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=MODEL_PATH,
        max_model_len=2048,
        gpu_memory_utilization=0.6,
        dtype="float16",
        enforce_eager=True,
    )
    tokenizer = llm.get_tokenizer()

    chat_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False, add_generation_prompt=True,
        )
        for q in prompts
    ]
    sampling = SamplingParams(temperature=0, max_tokens=MAX_NEW_TOKENS)

    def run_vllm() -> int:
        outputs = llm.generate(chat_prompts, sampling)
        return sum(len(o.outputs[0].token_ids) for o in outputs)

    print("\n[C] 预热：vLLM 跑完整 50 条，不计时")
    run_vllm()

    rounds = []
    print("[C] vLLM 批处理，同步计时 5 轮...")
    for i in range(ROUNDS):
        dt, gen_tokens = timed_call(run_vllm, sync=True)
        rounds.append({"time": dt, "gen_tokens": gen_tokens})
        print(f"    第 {i+1}/{ROUNDS} 轮  {dt:.6f}s  tokens {gen_tokens}")

    print("不同步计时 1 轮，不并进均值...")
    unsync_dt, unsync_tokens = timed_call(run_vllm, sync=False)

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    return (
        summarize_rounds(rounds, len(prompts)),
        {"time": unsync_dt, "gen_tokens": unsync_tokens},
    )


# ══════════════════════════════════════════════════════════════════════
#                     绘图 + 报告
# ══════════════════════════════════════════════════════════════════════

def plot_results(r: dict, out_path: str):
    modes = ["transformers\nserial", f"transformers\nbatch={BATCH_SIZE}", "vLLM\ncontinuous\nbatching"]
    times = [r["serial"]["time_mean"], r["batch"]["time_mean"], r["vllm"]["time_mean"]]
    qps = [r["serial"]["qps_mean"], r["batch"]["qps_mean"], r["vllm"]["qps_mean"]]
    tps = [r["serial"]["tps_mean"], r["batch"]["tps_mean"], r["vllm"]["tps_mean"]]
    colors = ["#aab7c4", "#82b1ff", "#69f0ae"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    plt.rcParams["axes.unicode_minus"] = False

    bars = axes[0].bar(modes, times, color=colors)
    axes[0].set_ylabel("Time (seconds)")
    axes[0].set_title(f"Mean Time for {N_PROMPTS} Requests")
    for b, v in zip(bars, times):
        axes[0].text(b.get_x() + b.get_width()/2, v, f"{v:.1f}s",
                     ha="center", va="bottom")

    bars = axes[1].bar(modes, qps, color=colors)
    axes[1].set_ylabel("QPS (requests/sec)")
    axes[1].set_title("Mean Requests Per Second")
    for b, v in zip(bars, qps):
        axes[1].text(b.get_x() + b.get_width()/2, v, f"{v:.1f}",
                     ha="center", va="bottom")

    bars = axes[2].bar(modes, tps, color=colors)
    axes[2].set_ylabel("Tokens / sec (generated)")
    axes[2].set_title("Mean Generation Throughput (tokens/sec)")
    for b, v in zip(bars, tps):
        axes[2].text(b.get_x() + b.get_width()/2, v, f"{v:.0f}",
                     ha="center", va="bottom")

    plt.suptitle("vLLM vs Transformers: 5-round mean (Qwen2.5-0.5B, RTX 3080 16GB)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\n柱状图已保存：{out_path}")


def main():
    global MODEL_PATH
    MODEL_PATH = require_model_path()
    print("=" * 70)
    print(f"  Throughput Benchmark  |  {N_PROMPTS} prompts × max {MAX_NEW_TOKENS} new tokens")
    print(f"  rounds={ROUNDS}  cuda_synchronize=True")
    print("=" * 70)

    tf, tf_unsync, generation_record = bench_transformers(PROMPTS)
    vl, vl_unsync = bench_vllm(PROMPTS)
    results = {**tf, "vllm": vl}
    unsynced = {**tf_unsync, "vllm": vl_unsync}

    print("\n" + "=" * 70)
    print("  5 轮同步计时汇总")
    print("=" * 70)
    print(f"{'模式':<30}{'均值秒':<14}{'标准差':<14}{'QPS均值':<12}{'tokens/s均值'}")
    print("-" * 80)
    name_map = {"serial": "[A] transformers 串行",
                "batch":  f"[B] transformers batch={BATCH_SIZE}",
                "vllm":   "[C] vLLM 批处理"}
    for k in ["serial", "batch", "vllm"]:
        row = results[k]
        print(f"{name_map[k]:<28}{row['time_mean']:>8.4f}     "
              f"{row['time_std']:>8.4f}     {row['qps_mean']:>6.2f}     "
              f"{row['tps_mean']:>8.1f}")

    out_dir = new_run_dir()
    json_path = str(out_dir / "throughput_results.json")
    png_path = str(out_dir / "throughput_comparison.png")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "n_prompts": N_PROMPTS,
            "max_new_tokens": MAX_NEW_TOKENS,
            "batch_size": BATCH_SIZE,
            "rounds": ROUNDS,
            "cuda_synchronize": True,
            "clock": "time.perf_counter",
            "warmup": {
                "serial_prompts": 1,
                "batch_size": BATCH_SIZE,
                "vllm_prompts": N_PROMPTS,
            },
            "transformers_generation": generation_record,
            "vllm_sampling": {
                "temperature": 0,
                "max_tokens": MAX_NEW_TOKENS,
            },
            "results": results,
            "unsynced_once": unsynced,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nJSON 结果保存：{json_path}")

    plot_results(results, png_path)

    print("\n" + "=" * 70)
    print("  本次 QPS 比（用 5 轮 QPS 均值）：")
    print(f"    vLLM / 串行 = {results['vllm']['qps_mean'] / results['serial']['qps_mean']}")
    print(f"    vLLM / batch = {results['vllm']['qps_mean'] / results['batch']['qps_mean']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
