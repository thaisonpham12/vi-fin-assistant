"""Test rag: chia đoạn, BM25, RRF, gộp về điều luật, tập đánh giá. Văn bản tự đặt."""

import numpy as np
import pytest

from rag import Document, HybridRetriever
from rag.corpus import Article, build_eval_set, chunk_articles, split_text
from rag.retriever import BM25Index, rrf, tokenize

ARTICLES = [
    Article(0, "Luật Thử A", "Điều 1. Thuế suất mặt hàng thử nghiệm là mười phần trăm."),
    Article(1, "Luật Thử B", "Điều 2. Người bán phải xuất chứng từ cho người mua.\nKhoản 2."),
    Article(2, "Luật Thử C", "Điều 3. Phạt tiền khi vượt đèn đỏ tại giao lộ."),
]


def test_tokenize_lowercase_nfc() -> None:
    assert tokenize("Thuế  GTGT, 10%") == ["thuế", "gtgt", "10"]


def test_split_text_respects_max_chars() -> None:
    text = "\n".join(["Câu thử nghiệm số một. " * 10] * 5)
    parts = split_text(text, max_chars=120)
    assert all(len(p) <= 120 for p in parts)
    assert "".join(parts).replace("\n", "").replace(" ", "") == text.replace("\n", "").replace(
        " ", ""
    )


def test_chunks_carry_doc_name() -> None:
    chunks = chunk_articles(ARTICLES, max_chars=1200)
    assert [c.article_id for c in chunks] == [0, 1, 2]
    assert chunks[1].text.startswith("Luật Thử B\n")


def test_bm25_ranks_matching_doc_first() -> None:
    idx = BM25Index([c.text for c in chunk_articles(ARTICLES)])
    assert idx.search("phạt vượt đèn đỏ", 3)[0] == 2
    assert idx.search("qwerty zxcv", 3) == []


def test_rrf_combines_rankings() -> None:
    fused = rrf([[1, 2, 3], [3, 1, 2]], k=60)
    assert fused[0][0] == 1


def test_retriever_bm25_and_hybrid() -> None:
    chunks = chunk_articles(ARTICLES)
    r = HybridRetriever(chunks)
    docs = r.retrieve("chứng từ cho người mua", k=2)
    assert isinstance(docs[0], Document)
    assert docs[0].metadata["article_id"] == 1
    emb = np.eye(3, 4, dtype=np.float32)  # embedding giả: đoạn i ~ trục i
    r2 = HybridRetriever(chunks, emb)
    ranked = r2.rank_chunks("phạt", "hybrid", query_vec=np.array([0, 0, 1, 0], np.float32))
    assert r2.rank_articles(ranked)[0] == 2
    with pytest.raises(ValueError):
        r.rank_chunks("x", "dense")


def test_eval_set_deterministic_and_duplicates() -> None:
    qa = [{"question": "Câu hỏi thử?", "question_type": "factual"}]
    rows = [
        {"article_content": "Nội dung A", "generated_qa_pairs": qa},
        {"article_content": "nội  dung a", "generated_qa_pairs": qa},  # trùng sau chuẩn hóa
        {"article_content": "Nội dung B", "generated_qa_pairs": qa + qa},
    ]
    a = build_eval_set(rows, n_dev=2, n_test=2, seed=1)
    assert a == build_eval_set(rows, n_dev=2, n_test=2, seed=1)
    assert [q.split for q in a] == ["dev", "dev", "test", "test"]
    by_id = {q.qid: q for q in a}
    if "0-0" in by_id:
        assert by_id["0-0"].relevant == (0, 1)
