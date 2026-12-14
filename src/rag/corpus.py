"""Corpus pháp lý cho RAG: đọc điều luật, chia đoạn (chunk), tạo tập câu hỏi đánh giá cố định.

Nguồn: `thangvip/vietnamese-legal-qa` (mỗi dòng = một điều luật + các cặp hỏi–đáp sinh sẵn).
- Đơn vị liên quan khi đánh giá là **điều luật** (article); retriever trả đoạn, rồi gộp về
  điều (điểm của điều = điểm đoạn tốt nhất).
- Các điều có nội dung trùng nhau đều được tính là đúng cho câu hỏi sinh từ một trong số đó.
- Tập đánh giá: lấy mẫu câu hỏi theo seed, chia dev/test cố định; file sinh vào data/processed/
  (không commit), sha256 ghi trong configs/rag.yaml.
"""

from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

__all__ = ["Article", "Chunk", "EvalQuestion", "build_eval_set", "chunk_articles", "split_text"]

_ARTICLE_NO_RE = re.compile(r"\bđiều\s+\d+", re.IGNORECASE)


@dataclass(frozen=True)
class Article:
    """Một điều luật."""

    article_id: int  # số dòng trong dataset
    doc_name: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """Một đoạn của điều luật; `text` đã gắn tên văn bản ở đầu để BM25/dense đều thấy."""

    chunk_id: int
    article_id: int
    doc_name: str
    text: str


@dataclass(frozen=True)
class EvalQuestion:
    """Câu hỏi đánh giá retrieval + các điều luật đúng."""

    qid: str
    split: str
    question: str
    question_type: str
    relevant: tuple[int, ...]
    cites_article_no: bool  # câu hỏi có ghi "Điều N" (dễ cho BM25)


def load_articles(rows: Any) -> list[Article]:
    """Từ dataset HF (hoặc list dict) có `doc_name`, `article_content`."""
    return [
        Article(i, r["doc_name"].strip(), r["article_content"].strip()) for i, r in enumerate(rows)
    ]


def split_text(text: str, max_chars: int = 1200) -> list[str]:
    """Chia theo đoạn xuống dòng, gộp đoạn ngắn tới `max_chars`; đoạn quá dài cắt theo câu/ký tự."""
    pieces: list[str] = []
    for para in (p.strip() for p in text.split("\n")):
        if not para:
            continue
        while len(para) > max_chars:
            cut = para.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > max_chars // 2 else max_chars
            pieces.append(para[:cut].strip())
            para = para[cut:].strip()
        if para:
            pieces.append(para)
    chunks: list[str] = []
    cur = ""
    for piece in pieces:
        if cur and len(cur) + 1 + len(piece) > max_chars:
            chunks.append(cur)
            cur = piece
        else:
            cur = f"{cur}\n{piece}" if cur else piece
    if cur:
        chunks.append(cur)
    return chunks


def chunk_articles(articles: list[Article], max_chars: int = 1200) -> list[Chunk]:
    """Chia mọi điều thành đoạn; mỗi đoạn có tên văn bản ở dòng đầu."""
    out: list[Chunk] = []
    for a in articles:
        for piece in split_text(a.text, max_chars):
            out.append(Chunk(len(out), a.article_id, a.doc_name, f"{a.doc_name}\n{piece}"))
    return out


def _content_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def build_eval_set(rows: Any, n_dev: int, n_test: int, seed: int) -> list[EvalQuestion]:
    """Lấy ngẫu nhiên n_dev + n_test câu hỏi (cố định theo seed), chia dev/test.

    Câu hỏi rỗng bị bỏ. `relevant` = mọi điều có cùng nội dung với điều sinh ra câu hỏi.
    """
    same: dict[str, list[int]] = {}
    pool: list[tuple[str, int, dict[str, Any]]] = []
    for i, r in enumerate(rows):
        same.setdefault(_content_key(r["article_content"]), []).append(i)
        for j, qa in enumerate(r["generated_qa_pairs"] or []):
            if (qa.get("question") or "").strip():
                pool.append((f"{i}-{j}", i, qa))
    keys = {i: _content_key(r["article_content"]) for i, r in enumerate(rows)}
    picked = random.Random(seed).sample(pool, min(n_dev + n_test, len(pool)))
    out = []
    for k, (qid, i, qa) in enumerate(picked):
        q = qa["question"].strip()
        out.append(
            EvalQuestion(
                qid=qid,
                split="dev" if k < n_dev else "test",
                question=q,
                question_type=(qa.get("question_type") or "").strip(),
                relevant=tuple(same[keys[i]]),
                cites_article_no=bool(_ARTICLE_NO_RE.search(q)),
            )
        )
    return out
