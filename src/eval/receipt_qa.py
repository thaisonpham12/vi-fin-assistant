"""Sinh tập câu hỏi–đáp (VQA eval) từ nhãn trích xuất có sẵn bằng template.

Quy tắc:
- Chỉ sinh trên split test, tách theo hóa đơn (không rò rỉ sang train).
- Đáp án luôn tính bằng code từ ground truth, không do LLM sinh.
- Câu hỏi tính toán chỉ sinh cho hóa đơn qua `label_quality.check_receipt`.
- (Tùy chọn) LLM được diễn đạt lại câu hỏi; đáp án giữ nguyên.
Stub: chưa cài đặt logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from vision.schema import Receipt


class QuestionType(StrEnum):
    """Loại câu hỏi, dùng để báo cáo metric theo nhóm."""

    LOOKUP = "lookup"  # cửa hàng, ngày mua, ...
    ARITHMETIC = "arithmetic"  # số mặt hàng, tiền trả lại, ...
    COMPARISON = "comparison"  # mặt hàng đắt nhất, ...
    RAG = "rag"  # kết hợp quy định pháp lý (cho agent)


@dataclass
class ReceiptQA:
    """Một cặp hỏi–đáp gắn với một hóa đơn."""

    receipt_id: str
    question: str
    answer: str
    qtype: QuestionType
    source_fields: tuple[str, ...]  # các trường schema chuẩn dùng để tính đáp án


def generate_qa(receipt_id: str, receipt: Receipt, seed: int = 0) -> list[ReceiptQA]:
    """Sinh các câu hỏi template cho một hóa đơn theo schema chuẩn."""
    raise NotImplementedError


def build_qa_set(dataset: Any, split: str = "test", seed: int = 0) -> list[ReceiptQA]:
    """Sinh toàn bộ tập QA cho một split; bỏ qua hóa đơn không qua kiểm tra nhãn."""
    raise NotImplementedError
