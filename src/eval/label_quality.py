"""Kiểm tra chất lượng nhãn receipt (nhãn gốc có lỗi OCR).

Nguyên tắc: không sửa tay nhãn. Chỉ chuẩn hóa, kiểm tra nhất quán tự động,
gắn cờ mẫu lỗi để loại khỏi tập test-clean và đo tỉ lệ nhiễu.
Stub: chưa cài đặt logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from vision.schema import Receipt


@dataclass
class LabelCheck:
    """Kết quả kiểm tra một hóa đơn."""

    receipt_id: str
    passed: bool
    failures: list[str] = field(default_factory=list)  # vd. ["sum_items_ne_total"]


def normalize_text(value: str) -> str:
    """Unicode NFC, gộp khoảng trắng, lowercase — dùng trước khi so khớp chuỗi."""
    raise NotImplementedError


def parse_vnd(value: str) -> float | None:
    """Chuyển chuỗi tiền kiểu VN ('43.800', '1,234,000đ') thành số; None nếu không parse được."""
    raise NotImplementedError


def parse_date(value: str) -> str | None:
    """Chuẩn hóa ngày về ISO 'YYYY-MM-DD'; None nếu không hợp lệ."""
    raise NotImplementedError


def check_receipt(receipt_id: str, receipt: Receipt) -> LabelCheck:
    """Kiểm tra nhất quán số học và định dạng của một hóa đơn (đã canonicalize).

    Các luật dự kiến: đơn giá × SL = thành tiền; tổng mặt hàng − giảm giá = tổng tiền;
    tiền khách trả − tổng = tiền trả lại; ngày/giờ hợp lệ; số tiền parse được.
    """
    raise NotImplementedError
