"""Receipt extraction bằng vision-language model (fine-tune LoRA).

Đầu ra theo schema chuẩn `vision.schema.Receipt`. Stub: chưa cài đặt logic mô hình.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vision.schema import Receipt


class ReceiptExtractor:
    """Bọc VLM + LoRA adapter để biến ảnh hóa đơn thành `Receipt`."""

    def __init__(self, model_name: str, adapter_path: str | Path | None = None) -> None:
        """Lưu cấu hình; việc load weight được trì hoãn tới `load()`."""
        self.model_name = model_name
        self.adapter_path = adapter_path
        self.model: Any = None

    def load(self) -> None:
        """Load base model, processor và LoRA adapter (nếu có)."""
        raise NotImplementedError

    def extract(self, image: Any) -> Receipt:
        """Trích xuất trường từ một ảnh (PIL.Image hoặc đường dẫn)."""
        raise NotImplementedError
