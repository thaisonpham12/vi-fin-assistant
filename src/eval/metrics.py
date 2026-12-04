"""Metric đánh giá. Stub: chưa cài đặt logic."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def field_f1(pred: dict[str, Any], gold: dict[str, Any]) -> float:
    """F1 trên các cặp (field, value) đã chuẩn hóa giữa dự đoán và nhãn."""
    raise NotImplementedError


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Tỉ lệ tài liệu liên quan xuất hiện trong top-k kết quả."""
    raise NotImplementedError
