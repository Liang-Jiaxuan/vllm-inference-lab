"""工具参数和正则输出的语义核对。不调用模型。"""

from __future__ import annotations

import re
from datetime import datetime

PHONE_RE = re.compile(r"1[3-9]\d{9}")
STOCK_CODE_RE = re.compile(r"\d{6}")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def normalize_phone_text(text: str) -> str:
    return re.sub(r"[\s\-]", "", text)


def phones_in_text(text: str) -> list[str]:
    found = PHONE_RE.findall(normalize_phone_text(text))
    unique = []
    for item in found:
        if item not in unique:
            unique.append(item)
    return unique


def stock_codes_in_text(text: str) -> list[str]:
    found = STOCK_CODE_RE.findall(text)
    unique = []
    for item in found:
        if item not in unique:
            unique.append(item)
    return unique


def is_calendar_date(text: str) -> bool:
    if not isinstance(text, str) or not DATE_RE.fullmatch(text):
        return False
    try:
        datetime.strptime(text, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def expected_market(symbol: str) -> str | None:
    if not isinstance(symbol, str) or not STOCK_CODE_RE.fullmatch(symbol):
        return None
    if symbol.startswith("6"):
        return "SH"
    if symbol.startswith(("0", "3")):
        return "SZ"
    if symbol.startswith(("8", "4")):
        return "BJ"
    return None


def check_stock_params(user: str, parsed: dict | None) -> dict:
    result = {
        "symbol_checked": False,
        "symbol_match": None,
        "market_checked": False,
        "market_match": None,
        "date_checked": False,
        "date_calendar_ok": None,
    }
    if not isinstance(parsed, dict):
        return result

    codes = stock_codes_in_text(user)
    symbol = parsed.get("symbol")
    if len(codes) == 1 and isinstance(symbol, str):
        result["symbol_checked"] = True
        result["symbol_match"] = symbol == codes[0]

    market = parsed.get("market")
    expected = expected_market(symbol) if isinstance(symbol, str) else None
    if expected is not None and isinstance(market, str):
        result["market_checked"] = True
        result["market_match"] = market == expected

    date = parsed.get("date")
    if isinstance(date, str):
        result["date_checked"] = True
        result["date_calendar_ok"] = is_calendar_date(date)
    return result


def check_order_params(user: str, parsed: dict | None) -> dict:
    result = {
        "phone_checked": False,
        "phone_match": None,
        "date_checked": False,
        "date_calendar_ok": None,
    }
    if not isinstance(parsed, dict):
        return result

    phones = phones_in_text(user)
    phone = parsed.get("user_phone")
    if len(phones) == 1 and isinstance(phone, str):
        result["phone_checked"] = True
        result["phone_match"] = normalize_phone_text(phone) == phones[0]

    date = parsed.get("delivery_date")
    if isinstance(date, str):
        result["date_checked"] = True
        result["date_calendar_ok"] = is_calendar_date(date)
    return result


def check_regex_date(output: str, expected: str | None) -> dict:
    format_ok = bool(DATE_RE.fullmatch(output))
    calendar_ok = is_calendar_date(output)
    expected_ok = None if expected is None else output == expected
    return {
        "format_ok": format_ok,
        "calendar_ok": calendar_ok,
        "expected_checked": expected is not None,
        "expected_ok": expected_ok,
    }


def check_regex_stock(user: str, output: str, expected: str | None) -> dict:
    format_ok = bool(STOCK_CODE_RE.fullmatch(output))
    codes = stock_codes_in_text(user)
    if expected is None and len(codes) == 1:
        expected = codes[0]
    expected_ok = None if expected is None else output == expected
    return {
        "format_ok": format_ok,
        "expected_checked": expected is not None,
        "expected_ok": expected_ok,
    }


def semantic_ok(checks: dict) -> bool:
    """已执行的核对全部通过时为真。没有可核对项时也为真。"""
    for key, value in checks.items():
        if key.endswith("_checked"):
            continue
        if key.endswith("_match") or key.endswith("_ok"):
            if value is False:
                return False
    return True
