"""Smoke test cho rag module."""

import pytest

from rag import Document, HybridRetriever


def test_retriever_stub() -> None:
    retriever = HybridRetriever()
    assert retriever.embed_model == "BAAI/bge-m3"
    with pytest.raises(NotImplementedError):
        retriever.index([Document(doc_id="1", text="Điều 1.")])
    with pytest.raises(NotImplementedError):
        retriever.retrieve("thuế thu nhập cá nhân")
