"""Schema chuẩn cho hóa đơn — đầu ra của vision và đầu vào của eval/agent.

Dự đoán giữ dạng chuỗi như in trên hóa đơn; parse số/ngày nằm ở eval.label_quality.
Nhãn người gán của MC-OCR 2021 chỉ phủ 4 trường: SELLER -> store_name,
ADDRESS -> address, TIMESTAMP -> date/time, TOTAL_COST -> total (vision.mcocr chuyển
sang dạng chuẩn: ngày ISO, giờ HH:MM, tiền số nguyên). Các trường còn lại chưa có
ground truth.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

# Trường có ground truth trong MC-OCR (dùng để tính metric vision)
MCOCR_FIELDS = ("store_name", "address", "date", "time", "total")


class LineItem(BaseModel):
    """Một mặt hàng trên hóa đơn (giá trị là chuỗi gốc, chưa parse)."""

    name: str | None = None
    quantity: str | None = None
    unit_price: str | None = None
    amount: str | None = None

    def is_empty(self) -> bool:
        """True nếu không có trường nào có giá trị."""
        return all(v is None for v in self.model_dump().values())


class Receipt(BaseModel):
    """Hóa đơn theo schema chuẩn."""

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
