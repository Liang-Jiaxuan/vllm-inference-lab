"""仓库路径。模型目录只从环境变量读取。"""

import os
import time
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = DATA_DIR / "runs"
RUN_20260630_DIR = RUNS_DIR / "20260630-20260701" / "20260630"
RUN_20260701_DIR = RUNS_DIR / "20260630-20260701" / "20260701"

THROUGHPUT_20260630_JSON = RUN_20260630_DIR / "throughput_results.json"
FUNCTION_CALL_20260701_JSON = RUN_20260701_DIR / "function_call_results.json"
THROUGHPUT_20260630_PNG = RUN_20260630_DIR / "throughput_comparison.png"

MODEL_PATH = os.environ.get("VLLM_LAB_MODEL", "")
SERVED_MODEL_NAME = "qwen2.5-0.5b"


def run_output_dir(when: time.struct_time) -> Path:
    """一次测量的外层是日期，内层是写出时间。"""
    day = time.strftime("%Y%m%d", when)
    stamp = time.strftime("%Y%m%dT%H%M%S", when)
    return RUNS_DIR / day / stamp


def new_run_dir() -> Path:
    """新建本次写出目录。同名目录已存在时退出，不覆盖。"""
    out_dir = run_output_dir(time.localtime())
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        out_dir.mkdir(exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"结果目录已存在，不覆盖：{out_dir}") from None
    return out_dir


def require_model_path() -> str:
    """返回模型目录。未设置环境变量时退出，不回退到任何本机路径。"""
    if not MODEL_PATH or not Path(MODEL_PATH).is_dir():
        raise SystemExit(
            "请设置 VLLM_LAB_MODEL 为 Qwen2.5-0.5B-Instruct 模型目录"
        )
    return MODEL_PATH
