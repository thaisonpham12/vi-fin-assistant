"""Vision module: hỏi–đáp trên ảnh hóa đơn tiếng Việt (receipt VQA)."""

from vision.data import ReceiptVQADataset, VQASample, check_integrity
from vision.schema import MCOCR_FIELDS, LineItem, Receipt
from vision.vqa import FIELD_QUESTIONS, ReceiptVQA

__all__ = [
    "FIELD_QUESTIONS",
    "MCOCR_FIELDS",
    "LineItem",
    "Receipt",
    "ReceiptVQA",
    "ReceiptVQADataset",
    "VQASample",
    "check_integrity",
]
