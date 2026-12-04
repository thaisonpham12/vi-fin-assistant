"""RAG module: chunking, hybrid retrieval (BM25 + bge-m3) trên corpus pháp lý."""

from rag.retriever import Document, HybridRetriever

__all__ = ["Document", "HybridRetriever"]
