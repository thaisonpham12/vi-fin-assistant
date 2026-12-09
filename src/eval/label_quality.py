"""Parse giá trị hóa đơn (tiền, ngày, giờ) và kiểm tra nhất quán nhãn.

Dùng cho cả nhãn (MC-OCR: TIMESTAMP, TOTAL_COST ở dạng chữ) lẫn dự đoán của mô hình.
Nguyên tắc: không sửa tay nhãn; chỉ chuẩn hóa, kiểm tra tự động và gắn cờ.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from vision.schema import Receipt
from vision.textnorm import normalize_text

__all__ = [
    "LabelCheck",
    "check_receipt",
    "normalize_text",
    "parse_date",
    "parse_quantity",
    "parse_time",
    "parse_vnd",
]

_CURRENCY_RE = re.compile(r"^(vnđ|vnd|đ)|(vnđ|vnd|đồng|đ|d)$")
_NUMBER_RE = re.compile(r"^[-+]?\d[\d.,]*$")
_SPACE_IN_NUM_RE = re.compile(r"(?<=\d) (?=\d{3}\b)")

_DATE_PATTERNS = [
    # yyyy-mm-dd
    (re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)"), ("y", "m", "d")),
    # dd/mm/yyyy, dd-mm-yyyy, dd.mm.yyyy
    (re.compile(r"(?<!\d)(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?!\d)"), ("d", "m", "y")),
    # "ngày 06 tháng 07 năm 2021"
    (re.compile(r"ngày\s*(\d{1,2})\s*tháng\s*(\d{1,2})\s*năm\s*(\d{4})"), ("d", "m", "y")),
    # dd/mm/yy (chỉ / hoặc -, tránh nhầm giờ dạng 11.28.05)
    (re.compile(r"(?<![\d.])(\d{1,2})[-/](\d{1,2})[-/](\d{2})(?![\d/])"), ("d", "m", "y")),
]
_TIME_PATTERNS = [
    re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)"),
    re.compile(r"(?<!\d)(\d{1,2})h(\d{2})(?!\d)"),
    # 11.28.05 — không được là một phần của ngày dd.mm.yyyy
    re.compile(r"(?<![\d./])(\d{1,2})\.(\d{2})\.(\d{2})(?![\d./])"),
]
# Dạng dễ nhầm với ngày/số ("15.56", "16-26-28") chỉ chấp nhận khi là toàn bộ chuỗi
_TIME_FULL_PATTERNS = [
    re.compile(r"(\d{1,2})\.(\d{2})"),
    re.compile(r"(\d{1,2})-(\d{2})(?:-(\d{2}))?"),
]

MONEY_FIELDS = ("subtotal", "discount", "total", "paid", "change")


@dataclass
class LabelCheck:
    """Kết quả kiểm tra một hóa đơn."""

    receipt_id: str
    passed: bool
    failures: list[str] = field(default_factory=list)  # vd. ["items_sum"]
    n_checks: int = 0  # số luật đủ dữ liệu để kiểm tra (0 = pass "rỗng")


def _clean_number(value: str | int | float | None) -> str | None:
    """Chuẩn hóa chuỗi số: bỏ đơn vị tiền, khoảng trắng phân nhóm nghìn."""
    if value is None:
        return None
    if isinstance(value, int | float):
        return repr(value)
    text = normalize_text(str(value)).replace("₫", "đ")
    text = _SPACE_IN_NUM_RE.sub("", text)
    text = _CURRENCY_RE.sub("", text.replace(" ", "")).strip()
    return text if _NUMBER_RE.match(text) else None


def parse_vnd(value: str | int | float | None) -> float | None:
    """Chuyển chuỗi tiền kiểu VN ('43.800', '1,234,000đ', '99 999') thành số; None nếu lỗi.

    Dấu '.' hoặc ',' theo sau bởi nhóm 3 chữ số được coi là phân cách nghìn.
    """
    text = _clean_number(value)
    if text is None:
        return None
    sign = -1.0 if text.startswith("-") else 1.0
    body = text.lstrip("+-")
    seps = {c for c in body if c in ".,"}
    if not seps:
        return sign * float(body)
    if len(seps) == 2:
        last = max(body.rfind("."), body.rfind(","))
        int_part, dec_part = body[:last], body[last + 1 :]
        int_digits = re.sub(r"[.,]", "", int_part)
        if len(dec_part) in (1, 2) and int_digits:
            return sign * float(f"{int_digits}.{dec_part}")
        return sign * float(re.sub(r"[.,]", "", body))
    parts = body.split(seps.pop())
    if 1 <= len(parts[0]) <= 3 and all(len(p) == 3 for p in parts[1:]):
        return sign * float("".join(parts))
    if len(parts) == 2 and parts[0] and parts[1]:
        return sign * float(f"{parts[0]}.{parts[1]}")
    return None


def parse_quantity(value: str | int | float | None) -> float | None:
    """Parse số lượng: một dấu phân cách duy nhất là dấu thập phân ('0.952', '1,5')."""
    text = _clean_number(value)
    if text is None:
        return None
    body = text.lstrip("+-")
    if body.count(".") + body.count(",") == 1:
        return float(text.replace(",", "."))
    return parse_vnd(text)


def parse_date(value: str | None) -> str | None:
    """Chuẩn hóa ngày về ISO 'YYYY-MM-DD'; None nếu không tìm thấy ngày hợp lệ."""
    if not value:
        return None
    text = normalize_text(value)
    for pattern, order in _DATE_PATTERNS:
        for m in pattern.finditer(text):
            parts = dict(zip(order, (int(g) for g in m.groups()), strict=True))
            year = parts["y"] + 2000 if parts["y"] < 100 else parts["y"]
            try:
                return date(year, parts["m"], parts["d"]).isoformat()
            except ValueError:
                continue  # vd "2020-07-53" trong "09/08/2020-07-53": thử khớp khác
    return None


def parse_time(value: str | None) -> str | None:
    """Chuẩn hóa giờ về 'HH:MM'; None nếu không tìm thấy giờ hợp lệ."""
    if not value:
        return None
    text = normalize_text(value)
    matches = (p.search(text) for p in _TIME_PATTERNS)
    full_matches = (p.fullmatch(text) for p in _TIME_FULL_PATTERNS)
    for m in (*matches, *full_matches):
        if m:
            hour, minute = int(m.group(1)), int(m.group(2))
            if hour < 24 and minute < 60:
                return f"{hour:02d}:{minute:02d}"
            return None
    return None


def _close(a: float, b: float, rel: float = 0.01, abs_tol: float = 1.0) -> bool:
    """So sánh số tiền có dung sai (làm tròn, hàng cân ký)."""
    return abs(a - b) <= max(abs_tol, rel * abs(b))


def check_receipt(receipt_id: str, receipt: Receipt) -> LabelCheck:
    """Kiểm tra nhất quán số học và định dạng của một hóa đơn (schema chuẩn).

    Luật (chỉ chạy khi đủ dữ liệu):
    - unparseable:<field>: trường tiền có giá trị nhưng không parse được
    - bad_date / bad_time: có giá trị nhưng không parse được
    - item_math: đơn giá × SL ≠ thành tiền (ở ít nhất một mặt hàng)
    - items_sum: tổng thành tiền ≠ tổng (cho phép trừ giảm giá hoặc khớp subtotal)
    - change: tiền khách đưa − tổng ≠ tiền trả lại (bỏ qua khi paid == total mà có
      tiền thừa: nghĩa của "Tiền khách trả" mơ hồ)
    Giảm giá dạng phần trăm ("20%") không được coi là số tiền.
    """
    failures: list[str] = []
    n_checks = 0

    money: dict[str, float | None] = {}
    for name in MONEY_FIELDS:
        raw = getattr(receipt, name)
        if name == "discount" and raw is not None and "%" in raw:
            raw = None  # giảm giá theo %: không phải số tiền, bỏ qua
        money[name] = parse_vnd(raw)
        if raw is not None:
            n_checks += 1
            if money[name] is None:
                failures.append(f"unparseable:{name}")

    if receipt.date is not None:
        n_checks += 1
        if parse_date(receipt.date) is None:
            failures.append("bad_date")
    if receipt.time is not None:
        n_checks += 1
        if parse_time(receipt.time) is None:
            failures.append("bad_time")

    amounts: list[float | None] = []
    item_math_ok = True
    for item in receipt.items:
        qty, price = parse_quantity(item.quantity), parse_vnd(item.unit_price)
        amount = parse_vnd(item.amount)
        amounts.append(amount)
        if qty is not None and price is not None and amount is not None:
            n_checks += 1
            item_math_ok &= _close(qty * price, amount)
    if not item_math_ok:
        failures.append("item_math")

    total = money["total"]
    if amounts and all(a is not None for a in amounts) and total is not None:
        n_checks += 1
        items_sum = sum(a for a in amounts if a is not None)
        discount = abs(money["discount"] or 0.0)
        subtotal = money["subtotal"]
        if not (
            _close(items_sum, total)
            or _close(items_sum - discount, total)
            or (subtotal is not None and _close(items_sum, subtotal))
        ):
            failures.append("items_sum")

    paid, change = money["paid"], money["change"]
    # paid == total mà vẫn có tiền thừa: "Tiền khách trả" mang nghĩa *số phải trả*
    # (kiểu VinMart, thiếu "Tiền mặt") -> mơ hồ, không kiểm tra được
    ambiguous_paid = paid is not None and total is not None and _close(paid, total)
    if (
        paid is not None
        and total is not None
        and change is not None
        and not (ambiguous_paid and change > 0)
    ):
        n_checks += 1
        if not _close(paid - total, change):
            failures.append("change")

    return LabelCheck(receipt_id, passed=not failures, failures=failures, n_checks=n_checks)
