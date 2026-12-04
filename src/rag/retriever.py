"""Hybrid retriever kết hợp BM25 (sparse) và bge-m3 + FAISS (dense).

Stub: chưa cài đặt logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """Một chunk văn bản trong corpus."""

    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


class HybridRetriever:
    """Truy hồi bằng cách hợp nhất điểm BM25 và dense (vd. Reciprocal Rank Fusion)."""

    def __init__(self, embed_model: str = "BAAI/bge-m3", alpha: float = 0.5) -> None:
        """`alpha` là trọng số cho dense khi trộn điểm."""
        self.embed_model = embed_model
        self.alpha = alpha

    def index(self, docs: list[Document]) -> None:
        """Xây BM25 index và FAISS index cho danh sách chunk."""
        raise NotImplementedError

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        """Trả về top-k chunk liên quan nhất với `query`."""
        raise NotImplementedError
