"""用假数据检查语义核对规则。不加载模型。"""

import unittest

from vllm_lab.semantics import (
    check_order_params,
    check_regex_date,
    check_regex_stock,
    check_stock_params,
    is_calendar_date,
    phones_in_text,
    semantic_ok,
)


class SemanticsTest(unittest.TestCase):
    def test_phone_digit_drop_is_not_a_match(self):
        """18900001111 少一位后，语义核对失败。"""
        checks = check_order_params(
            "7 本笔记本，18900001111",
            {"user_phone": "1890001111"},
        )
        self.assertTrue(checks["phone_checked"])
        self.assertFalse(checks["phone_match"])
        self.assertFalse(semantic_ok(checks))

    def test_phone_keeps_original_digits(self):
        checks = check_order_params(
            "7 本笔记本，18900001111",
            {"user_phone": "18900001111", "delivery_date": "2026-05-14"},
        )
        self.assertTrue(checks["phone_match"])
        self.assertTrue(checks["date_calendar_ok"])
        self.assertTrue(semantic_ok(checks))

    def test_hyphenated_phone_in_user_text(self):
        self.assertEqual(phones_in_text("订 1 个 iPad，手机 138-1234-5678"), ["13812345678"])

    def test_wrong_stock_code_can_still_be_six_digits(self):
        checks = check_stock_params(
            "帮我查 600000 浦发银行",
            {"symbol": "600300", "market": "SH", "date": "2026-05-12"},
        )
        self.assertTrue(checks["symbol_checked"])
        self.assertFalse(checks["symbol_match"])
        self.assertTrue(checks["market_match"])

    def test_market_must_follow_symbol_prefix(self):
        checks = check_stock_params(
            "帮我查 000001 收盘价，然后帮我判断是否该买入",
            {"symbol": "000001", "market": "SH"},
        )
        self.assertTrue(checks["symbol_match"])
        self.assertTrue(checks["market_checked"])
        self.assertFalse(checks["market_match"])

    def test_regex_date_format_is_not_calendar_date(self):
        self.assertFalse(is_calendar_date("0331-00-00"))
        checks = check_regex_date("0331-00-00", None)
        self.assertTrue(checks["format_ok"])
        self.assertFalse(checks["calendar_ok"])

    def test_regex_stock_must_equal_code_in_user_text(self):
        checks = check_regex_stock("帮我查 600000 浦发银行", "600300", "600000")
        self.assertTrue(checks["format_ok"])
        self.assertFalse(checks["expected_ok"])


if __name__ == "__main__":
    unittest.main()
