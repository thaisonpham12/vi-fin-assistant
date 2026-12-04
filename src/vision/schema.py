"""Schema chuẩn cho hóa đơn và chuyển nhãn thô (khóa tự do) về schema này.

Nhãn gốc có ~1.679 khóa khác nhau (đồng nghĩa, khác vị trí dấu, mặt hàng trải
phẳng "Số lượng 1", ...). Bảng ánh xạ nằm ở configs/receipt_schema.yaml.
Chỉ đổi tên trường; giá trị giữ nguyên dạng chuỗi gốc (parse số/ngày nằm ở
eval.label_quality). Stub: chưa cài đặt logic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

DEFAULT_KEY_MAP = Path(__file__).resolve().parents[2] / "configs" / "receipt_schema.yaml"


class LineItem(BaseModel):
    """Một mặt hàng trên hóa đơn (giá trị là chuỗi gốc, chưa parse)."""

    name: str | None = None
    quantity: str | None = None
    unit_price: str | None = None
    amount: str | None = None


class Receipt(BaseModel):
    """Hóa đơn theo schema chuẩn — đầu ra của vision và đầu vào của eval/agent."""

    store_name: str | None = None
    address: str | None = None
    phone: str | None = None
    date: str | None = None
    time: str | None = None
    invoice_no: str | None = None
    items: list[LineItem] = Field(default_factory=list)
    subtotal: str | None = None
    discount: str | None = None
    total: str | None = None
    paid: str | None = None
    change: str | None = None


def load_key_map(path: str | Path = DEFAULT_KEY_MAP) -> dict[str, Any]:
    """Đọc bảng ánh xạ khóa từ YAML."""
    raise NotImplementedError


def normalize_key(key: str) -> tuple[str, int | None]:
    """Chuẩn hóa khóa thô; trả về (khóa gốc, chỉ số mặt hàng nếu có hậu tố số).

    Gồm: NFC, strip, thống nhất vị trí dấu thanh ("hoá" -> "hóa"), tách hậu tố số.
    Vd. "Số hoá đơn" -> ("Số hóa đơn", None); "Thành tiền 2" -> ("Thành tiền", 2).
    """
    raise NotImplementedError


def canonicalize(raw: dict[str, Any], key_map: dict[str, Any] | None = None) -> Receipt:
    """Chuyển dict nhãn thô thành `Receipt` theo bảng ánh xạ (ưu tiên khóa đứng trước)."""
    raise NotImplementedError


def unmapped_keys(raw: dict[str, Any], key_map: dict[str, Any] | None = None) -> list[str]:
    """Liệt kê khóa thô không được ánh xạ — để đo độ phủ và mở rộng bảng."""
    raise NotImplementedError
