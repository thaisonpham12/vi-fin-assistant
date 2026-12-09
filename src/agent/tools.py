"""Các tool agent có thể gọi. Stub: chưa cài đặt logic."""

from __future__ import annotations

from typing import Any


def ask_receipt(image: Any, question: str) -> str:
    """Tool: hỏi vision module (VLM receipt VQA) một câu về ảnh hóa đơn."""
    raise NotImplementedError


def search_regulations(query: str, k: int = 5) -> list[dict[str, Any]]:
    """Tool: gọi RAG để tìm điều khoản pháp lý liên quan."""
    raise NotImplementedError
