"""Receipt VQA bằng vision-language model (fine-tune LoRA trên ReceiptVQA).

API chính: `ReceiptVQA.answer(image, question) -> str`. Agent gọi hàm này như một tool.
`extract_fields` hỏi lần lượt từng trường MC-OCR để ghép thành `Receipt` (dùng cho Field F1).
Stub: chưa cài đặt logic mô hình (`load`, `answer`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vision.schema import MCOCR_FIELDS, Receipt

# Câu hỏi mặc định cho từng trường; chỉnh trên dev, không chỉnh trên test
FIELD_QUESTIONS: dict[str, str] = {
    "store_name": "Tên cửa hàng trên hóa đơn là gì?",
    "address": "Địa chỉ của cửa hàng là gì?",
    "date": "Hóa đơn được in vào ngày nào?",
    "time": "Hóa đơn được in lúc mấy giờ?",
    "total": "Hóa đơn này có tổng tiền cần trả là bao nhiêu?",
}


class ReceiptVQA:
    """Bọc VLM + LoRA adapter để trả lời câu hỏi về một ảnh hóa đơn."""

    def __init__(self, model_name: str, adapter_path: str | Path | None = None) -> None:
        """Lưu cấu hình; việc load weight được trì hoãn tới `load()`."""
        self.model_name = model_name
        self.adapter_path = adapter_path
        self.model: Any = None

    def load(self) -> None:
        """Load base model, processor và LoRA adapter (nếu có)."""
        raise NotImplementedError

    def answer(self, image: Any, question: str) -> str:
        """Trả lời một câu hỏi về ảnh hóa đơn (PIL.Image hoặc đường dẫn)."""
        raise NotImplementedError

    def extract_fields(self, image: Any, questions: dict[str, str] | None = None) -> Receipt:
        """Hỏi lần lượt từng trường MC-OCR rồi ghép thành `Receipt`; câu trả lời rỗng -> None."""
        questions = questions or FIELD_QUESTIONS
        values = {}
        for field_name in MCOCR_FIELDS:
            reply = self.answer(image, questions[field_name]).strip()
            values[field_name] = reply or None
        return Receipt(**values)
