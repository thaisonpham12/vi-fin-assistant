"""Các tool agent gọi; backend (VLM, retriever) được tiêm vào qua `Tools`, không global.

- `ask_receipt`: hỏi VLM (vision.vqa.ReceiptVQA hoặc bất kỳ đối tượng có `.answer(image, q)`).
- `search_regulations`: gọi retriever (rag.HybridRetriever hoặc đối tượng có `.retrieve`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class VQABackend(Protocol):
    """Thứ trả lời câu hỏi về ảnh hóa đơn."""

    def answer(self, image: Any, question: str) -> str: ...


class RetrieverBackend(Protocol):
    """Thứ truy hồi đoạn văn bản pháp lý."""

    def retrieve(self, query: str, k: int = 5) -> list[Any]: ...


@dataclass
class Tools:
    """Backend cho các tool; thiếu backend thì tool báo lỗi rõ ràng."""

    vqa: VQABackend | None = None
    retriever: RetrieverBackend | None = None

    def ask_receipt(self, image: Any, question: str) -> str:
        """Tool: hỏi VLM một câu về ảnh hóa đơn."""
        if self.vqa is None:
            raise RuntimeError("Chưa cấu hình VLM (cần GPU)")
        if image is None:
            raise ValueError("Câu hỏi về hóa đơn cần ảnh")
        return self.vqa.answer(image, question)

    def search_regulations(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        """Tool: tìm điều luật liên quan; trả dict (doc_name, text, article_id, score)."""
        if self.retriever is None:
            raise RuntimeError("Chưa nạp index RAG (scripts/build_rag_index.py)")
        docs = self.retriever.retrieve(query, k=k)
        return [
            {
                "doc_name": d.metadata.get("doc_name", ""),
                "article_id": d.metadata.get("article_id"),
                "text": d.text,
                "score": d.score,
            }
            for d in docs
        ]
