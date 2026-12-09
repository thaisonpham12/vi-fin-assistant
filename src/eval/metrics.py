"""Metric đánh giá: VQA (ANLS, F1, Accuracy), trường hóa đơn (Field P/R/F1), retrieval.

VQA có hai mode:
- "official": tái hiện đúng code đánh giá của bài báo ReceiptVQA (repo phong-lt/LiGT_VQA):
  ANLS qua chuẩn hóa của gói `anls` (strip, lower, gộp khoảng trắng; tau = 0.5), F1 theo
  token và Accuracy chỉ strip, phân biệt hoa/thường. Dùng để so với Table 5 của bài báo.
- "vi": chuẩn hóa tiếng Việt (NFC, dấu thanh, khoảng trắng, chữ thường, dấu câu hai đầu).
Trường hóa đơn: ngày -> ISO, giờ -> HH:MM, tiền -> số nguyên (eval.label_quality).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from eval.label_quality import parse_date, parse_time, parse_vnd
from vision.schema import MCOCR_FIELDS, Receipt
from vision.textnorm import normalize_text

__all__ = [
    "MODES",
    "FieldReport",
    "anls",
    "exact_match",
    "field_f1",
    "field_report",
    "levenshtein",
    "mrr_at_k",
    "normalize_answer",
    "normalize_field",
    "recall_at_k",
    "token_f1",
    "vqa_report",
]

_PUNCT_EDGES = " .,:;!?\"'()[]"


# ---------- VQA ----------


def levenshtein(a: str, b: str) -> int:
    """Khoảng cách chỉnh sửa (chèn/xóa/thay), O(len(a)*len(b)) bộ nhớ O(len(b))."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


Mode = Literal["official", "vi"]
MODES: tuple[Mode, ...] = ("official", "vi")


def normalize_answer(text: str | None) -> str:
    """Chuẩn hóa kiểu "vi": normalize_text (NFC, dấu thanh, khoảng trắng, chữ thường)
    + bỏ dấu câu ở hai đầu."""
    return normalize_text(text or "").strip(_PUNCT_EDGES)


def _official_anls_norm(text: str) -> str:
    """Như gói `anls` (dùng trong LiGT_VQA): bỏ khoảng trắng thừa, chữ thường."""
    return " ".join(text.strip().lower().split())


def _as_list(golds: str | Sequence[str]) -> list[str]:
    return [golds] if isinstance(golds, str) else list(golds)


def _nl(a: str, b: str) -> float:
    """Normalized Levenshtein distance; hai chuỗi rỗng -> 0."""
    longest = max(len(a), len(b))
    return levenshtein(a, b) / longest if longest else 0.0


def anls(
    pred: str | None,
    golds: str | Sequence[str],
    threshold: float = 0.5,
    mode: Mode = "vi",
) -> float:
    """ANLS một mẫu: max_g (1 - NL(pred, g)) nếu NL < threshold, ngược lại 0.

    mode="official": chuẩn hóa như gói `anls` mà LiGT_VQA dùng (strip, lower, gộp khoảng
    trắng) — để so với bài báo ReceiptVQA. mode="vi": thêm NFC, dấu thanh, dấu câu hai đầu.
    """
    norm = _official_anls_norm if mode == "official" else normalize_answer
    p = norm(pred or "")
    return max(
        (1.0 - nl if (nl := _nl(p, norm(g))) < threshold else 0.0 for g in _as_list(golds)),
        default=0.0,
    )


def exact_match(pred: str | None, golds: str | Sequence[str], mode: Mode = "vi") -> float:
    """1.0 nếu khớp một đáp án, ngược lại 0.0.

    mode="official": như "Accuracy" của LiGT_VQA — chỉ strip, phân biệt hoa/thường.
    """
    norm = str.strip if mode == "official" else normalize_answer
    p = norm(pred or "")
    return float(any(p == norm(g) for g in _as_list(golds)))


def token_f1(pred: str | None, golds: str | Sequence[str], mode: Mode = "vi") -> float:
    """F1 theo token (tách khoảng trắng, đếm token chung bằng giao tập hợp), max theo đáp án.

    mode="official": như "F1" của LiGT_VQA (kiểu EVJVQA VLSP 2022) — chỉ strip, phân biệt
    hoa/thường; một bên rỗng thì 1 nếu cả hai rỗng, ngược lại 0.
    """
    norm = str.strip if mode == "official" else normalize_answer
    p = norm(pred or "").split()
    best = 0.0
    for g in _as_list(golds):
        gt = norm(g).split()
        if not p or not gt:
            best = max(best, float(p == gt))
            continue
        common = len(set(p) & set(gt))
        if common:
            prec, rec = common / len(p), common / len(gt)
            best = max(best, 2 * prec * rec / (prec + rec))
    return best


def vqa_report(
    preds: Sequence[str | None], golds: Sequence[str | Sequence[str]]
) -> dict[str, dict[str, float]]:
    """Trung bình ANLS / F1 / Accuracy (thang 0–100 như bài báo) cho cả hai mode."""
    if len(preds) != len(golds):
        raise ValueError(f"Số dự đoán ({len(preds)}) khác số đáp án ({len(golds)})")
    n = len(preds) or 1
    pairs = list(zip(preds, golds, strict=True))
    metrics = {"anls": anls, "f1": token_f1, "accuracy": exact_match}
    return {
        mode: {
            name: 100 * sum(fn(p, g, mode=mode) for p, g in pairs) / n
            for name, fn in metrics.items()
        }
        for mode in MODES
    }


# ---------- Trường hóa đơn ----------


def normalize_field(name: str, value: str | None) -> str | None:
    """Đưa giá trị một trường về dạng so sánh được; rỗng -> None.

    date/time/total parse được thì dùng dạng chuẩn; không parse được thì giữ chữ đã chuẩn hóa
    (sẽ không khớp nhãn chuẩn, tức là tính sai).
    """
    if value is None or not str(value).strip():
        return None
    text = str(value)
    if name == "date" and (d := parse_date(text)):
        return d
    if name == "time" and (t := parse_time(text)):
        return t
    if name == "total" and (v := parse_vnd(text)) is not None:
        return str(int(v)) if float(v).is_integer() else str(v)
    return normalize_text(text)


@dataclass
class FieldReport:
    """Kết quả Field P/R/F1 (micro) trên nhiều hóa đơn, kèm chi tiết theo trường.

    Chỉ tính trường có nhãn (gold khác None): MC-OCR thiếu trường thường là do người gán bỏ
    sót, không phải hóa đơn không có, nên dự đoán ở trường đó không bị tính là sai.
    """

    tp: int = 0
    n_pred: int = 0  # số trường mô hình trả lời (khác None) trong các trường có nhãn
    n_gold: int = 0
    per_field: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def precision(self) -> float:
        return self.tp / self.n_pred if self.n_pred else 0.0

    @property
    def recall(self) -> float:
        return self.tp / self.n_gold if self.n_gold else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> dict[str, Any]:
        """Dạng dict để ghi ra results/."""
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "tp": self.tp,
            "n_pred": self.n_pred,
            "n_gold": self.n_gold,
            "per_field": self.per_field,
        }


def _get(obj: Receipt | dict[str, Any], name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name)


def field_report(
    pairs: Iterable[tuple[Receipt | dict[str, Any], Receipt | dict[str, Any]]],
    fields: Sequence[str] = MCOCR_FIELDS,
) -> FieldReport:
    """Field P/R/F1 micro trên các cặp (dự đoán, nhãn); per_field có accuracy và ANLS."""
    report = FieldReport()
    stats = {f: {"n": 0, "correct": 0, "anls": 0.0} for f in fields}
    for pred, gold in pairs:
        for f in fields:
            g = normalize_field(f, _get(gold, f))
            if g is None:
                continue
            p = normalize_field(f, _get(pred, f))
            report.n_gold += 1
            report.n_pred += p is not None
            hit = p == g
            report.tp += hit
            stats[f]["n"] += 1
            stats[f]["correct"] += hit
            stats[f]["anls"] += anls(p, g)
    report.per_field = {
        f: {"n": s["n"], "accuracy": s["correct"] / s["n"], "anls": s["anls"] / s["n"]}
        for f, s in stats.items()
        if s["n"]
    }
    return report


def field_f1(
    pred: Receipt | dict[str, Any],
    gold: Receipt | dict[str, Any],
    fields: Sequence[str] = MCOCR_FIELDS,
) -> float:
    """Field F1 của một hóa đơn (tiện cho debug); đánh giá cả tập dùng `field_report`."""
    return field_report([(pred, gold)], fields).f1


# ---------- Retrieval ----------


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Tỉ lệ tài liệu liên quan xuất hiện trong top-k kết quả."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return len(relevant & set(retrieved_ids[:k])) / len(relevant)


def mrr_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """1 / hạng của tài liệu liên quan đầu tiên trong top-k; không có thì 0."""
    relevant = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids[:k], 1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0
