"""Truy hồi lai: BM25 (sparse) + bge-m3 (dense, FAISS), hợp nhất bằng Reciprocal Rank Fusion.

- BM25: tách âm tiết tiếng Việt (chữ thường, NFC, \\w+), rank_bm25.BM25Okapi.
- Dense: sentence-transformers bge-m3, vector chuẩn hóa, FAISS IndexFlatIP (cosine).
  Embedding corpus tính một lần (scripts/build_rag_index.py) rồi nạp lại từ .npy.
- RRF: score(d) = sum_r 1 / (k + rank_r(d)); retriever trả đoạn, `rank_articles` gộp về điều.
Thư viện nặng chỉ import khi dùng, để module import được khi chưa cài extra `rag`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["BM25Index", "DenseIndex", "Document", "HybridRetriever", "rrf", "tokenize"]

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tách âm tiết cho BM25: NFC, chữ thường, chuỗi chữ/số."""
    return _TOKEN_RE.findall(unicodedata.normalize("NFC", text).lower())


@dataclass
class Document:
    """Một đoạn văn bản trả về cho agent."""

    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


def rrf(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion các danh sách id (đã xếp hạng); trả (id, điểm) giảm dần."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, 1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


class BM25Index:
    """BM25 (Okapi, idf kiểu Lucene luôn dương) tính sẵn thành ma trận thưa term x văn bản.

    Điểm truy vấn = tổng các hàng của từ trong truy vấn: nhanh hơn rank_bm25 hàng trăm lần.
    """

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        from scipy.sparse import csr_matrix

        vocab: dict[str, int] = {}
        rows, cols, tfs = [], [], []
        lengths = np.zeros(len(texts), dtype=np.float32)
        for d, text in enumerate(texts):
            toks = tokenize(text)
            lengths[d] = len(toks)
            counts: dict[int, int] = {}
            for t in toks:
                tid = vocab.setdefault(t, len(vocab))
                counts[tid] = counts.get(tid, 0) + 1
            rows.extend(counts)
            cols.extend([d] * len(counts))
            tfs.extend(counts.values())
        tf = np.asarray(tfs, dtype=np.float32)
        rows_a, cols_a = np.asarray(rows), np.asarray(cols)
        n_docs = len(texts)
        df = np.bincount(rows_a, minlength=len(vocab)).astype(np.float32)
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * lengths[cols_a] / max(1.0, float(lengths.mean())))
        weights = idf[rows_a] * tf * (k1 + 1) / (tf + norm)
        self.vocab = vocab
        self.matrix = csr_matrix((weights, (rows_a, cols_a)), shape=(len(vocab), n_docs))

    def scores(self, query: str) -> np.ndarray:
        """Điểm BM25 của mọi văn bản (từ lặp trong truy vấn được cộng nhiều lần)."""
        counts: dict[int, int] = {}
        for t in tokenize(query):
            if (tid := self.vocab.get(t)) is not None:
                counts[tid] = counts.get(tid, 0) + 1
        if not counts:
            return np.zeros(self.matrix.shape[1], dtype=np.float32)
        ids = list(counts)
        w = np.asarray([counts[i] for i in ids], dtype=np.float32)
        return np.asarray(self.matrix[ids].T @ w).ravel()

    def search(self, query: str, k: int) -> list[int]:
        """Id top-k theo điểm BM25 (bỏ văn bản điểm 0)."""
        scores = self.scores(query)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [int(i) for i in top if scores[i] > 0]


class DenseIndex:
    """FAISS inner-product trên embedding đã chuẩn hóa; encoder nạp lười."""

    def __init__(
        self,
        embeddings: np.ndarray,
        model_name: str = "BAAI/bge-m3",
        device: str | None = None,
        max_seq_length: int = 512,
    ) -> None:
        import faiss

        emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        self.model_name = model_name
        self.device = device
        self.max_seq_length = max_seq_length
        self._model: Any = None

    @property
    def model(self) -> Any:
        """SentenceTransformer, nạp ở lần dùng đầu."""
        if self._model is None:
            self._model = load_encoder(self.model_name, self.device, self.max_seq_length)
        return self._model

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Embedding chuẩn hóa (float32)."""
        return encode(self.model, texts, batch_size)

    def search_vectors(self, vectors: np.ndarray, k: int) -> list[list[int]]:
        """Top-k id cho từng vector truy vấn."""
        _, idx = self.index.search(np.ascontiguousarray(vectors, dtype=np.float32), k)
        return [[int(i) for i in row if i >= 0] for row in idx]

    def search(self, query: str, k: int) -> list[int]:
        """Top-k id cho một câu truy vấn."""
        return self.search_vectors(self.encode([query]), k)[0]


def load_encoder(model_name: str, device: str | None = None, max_seq_length: int = 512) -> Any:
    """SentenceTransformer với độ dài tối đa cố định (cắt đoạn dài để chạy nhanh)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    return model


def encode(model: Any, texts: Sequence[str], batch_size: int = 32, progress: bool = False) -> Any:
    """Embedding chuẩn hóa L2, float32."""
    emb = model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=progress,
    )
    return emb.astype(np.float32)


class HybridRetriever:
    """BM25 + dense + RRF trên các đoạn (chunk) của corpus."""

    def __init__(
        self,
        chunks: Sequence[Any],
        embeddings: np.ndarray | None = None,
        embed_model: str = "BAAI/bge-m3",
        rrf_k: int = 60,
        candidates: int = 100,
        device: str | None = None,
    ) -> None:
        """`chunks`: đối tượng có `.text`, `.article_id`, `.doc_name`.

        Không có `embeddings` thì chỉ chạy BM25.
        """
        self.chunks = list(chunks)
        self.embed_model = embed_model
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.bm25 = BM25Index([c.text for c in self.chunks])
        self.dense = DenseIndex(embeddings, embed_model, device) if embeddings is not None else None

    @classmethod
    def from_dir(cls, index_dir: str | Path, **kwargs: Any) -> HybridRetriever:
        """Nạp từ thư mục do scripts/build_rag_index.py tạo (chunks.jsonl + embeddings.npy)."""
        import json

        from rag.corpus import Chunk

        index_dir = Path(index_dir)
        with (index_dir / "chunks.jsonl").open(encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        emb_path = index_dir / "embeddings.npy"
        emb = np.load(emb_path, allow_pickle=False) if emb_path.exists() else None
        return cls(chunks, emb, **kwargs)

    def rank_chunks(
        self, query: str, mode: str = "hybrid", query_vec: np.ndarray | None = None
    ) -> list[int]:
        """Xếp hạng id đoạn theo `mode` ∈ {bm25, dense, hybrid}."""
        n = self.candidates
        if mode == "bm25":
            return self.bm25.search(query, n)
        if self.dense is None:
            raise ValueError("Chưa có embedding: chỉ dùng được mode='bm25'")
        dense = (
            self.dense.search_vectors(query_vec[None, :], n)[0]
            if query_vec is not None
            else self.dense.search(query, n)
        )
        if mode == "dense":
            return dense
        if mode == "hybrid":
            return [i for i, _ in rrf([self.bm25.search(query, n), dense], self.rrf_k)]
        raise ValueError(f"mode không hợp lệ: {mode}")

    def rank_articles(self, chunk_ids: Sequence[int]) -> list[int]:
        """Gộp xếp hạng đoạn về điều luật (giữ hạng đoạn tốt nhất của mỗi điều)."""
        seen: dict[int, None] = {}
        for i in chunk_ids:
            seen.setdefault(self.chunks[i].article_id, None)
        return list(seen)

    def retrieve(self, query: str, k: int = 5, mode: str | None = None) -> list[Document]:
        """Top-k đoạn (mỗi điều luật tối đa một đoạn) cho agent.

        `mode` mặc định: hybrid nếu có embedding, không thì bm25.
        """
        mode = mode or ("hybrid" if self.dense is not None else "bm25")
        out: list[Document] = []
        used: set[int] = set()
        for rank, i in enumerate(self.rank_chunks(query, mode), 1):
            c = self.chunks[i]
            if c.article_id in used:
                continue
            used.add(c.article_id)
            meta = {"article_id": c.article_id, "doc_name": c.doc_name, "rank": rank}
            out.append(Document(str(c.chunk_id), c.text, meta, 1.0 / rank))
            if len(out) == k:
                break
        return out
