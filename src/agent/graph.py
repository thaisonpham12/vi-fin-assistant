"""Định nghĩa state và đồ thị LangGraph cho trợ lý tài chính.

Stub: chưa cài đặt logic.
"""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    """State truyền giữa các node của đồ thị."""

    messages: list[dict[str, Any]]
    image: Any
    receipt: dict[str, Any] | None
    retrieved: list[dict[str, Any]]
    answer: str | None


def build_agent(config: dict[str, Any] | None = None) -> Any:
    """Dựng và compile đồ thị LangGraph (router → vision/rag/tools → answer)."""
    raise NotImplementedError
