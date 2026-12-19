"""检查包能否导入，以及路径是否指向本仓库。"""

import time
import unittest

import vllm_lab
from vllm_lab import config


class SkeletonTest(unittest.TestCase):
    def test_version(self):
        """版本号为 0.0.0。"""
        self.assertEqual(vllm_lab.__version__, "0.0.0")

    def test_paths_point_at_this_repo(self):
        """项目根目录和各次运行结果都在本仓库内。"""
        self.assertTrue((config.PROJECT_ROOT / "pyproject.toml").is_file())
        self.assertEqual(
            config.RUN_20260630_DIR,
            config.RUNS_DIR / "20260630-20260701" / "20260630",
        )
        self.assertEqual(
            config.RUN_20260701_DIR,
            config.RUNS_DIR / "20260630-20260701" / "20260701",
        )
        self.assertTrue(config.THROUGHPUT_20260630_JSON.is_file())
        self.assertTrue(config.FUNCTION_CALL_20260701_JSON.is_file())
        self.assertTrue(config.THROUGHPUT_20260630_PNG.is_file())
        self.assertEqual(config.SERVED_MODEL_NAME, "qwen2.5-0.5b")

    def test_run_output_dir_nests_stamp_under_day(self):
        """同一次测量的写出目录落在当天目录下。"""
        when = time.strptime("2026-12-18 18:33:38", "%Y-%m-%d %H:%M:%S")
        self.assertEqual(
            config.run_output_dir(when),
            config.RUNS_DIR / "20261218" / "20261218T183338",
        )


if __name__ == "__main__":
    unittest.main()
