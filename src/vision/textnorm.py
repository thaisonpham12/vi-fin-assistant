"""Chuẩn hóa văn bản tiếng Việt dùng chung cho schema (khóa) và eval (giá trị)."""

from __future__ import annotations

import re
import unicodedata

# Dấu thanh kiểu cũ ("hoá", "thuý") -> kiểu mới ("hóa", "thúy") cho vần oa/oe/uy mở.
_TONE_MOVES = {
    "oá": "óa", "oà": "òa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oé": "óe", "oè": "òe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "uý": "úy", "uỳ": "ùy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}  # fmt: skip
# Chỉ áp dụng ở cuối âm tiết (không có phụ âm cuối) và không sau "q" ("quý" giữ nguyên).
_TONE_RE = re.compile(
    r"(?<![qQ])(" + "|".join(_TONE_MOVES) + r")(?![a-zA-Zà-ỹÀ-Ỹđ])", flags=re.IGNORECASE
)
_WS_RE = re.compile(r"\s+")


def _move_tone(match: re.Match[str]) -> str:
    src = match.group(1)
    dst = _TONE_MOVES[src.lower()]
    return dst.upper() if src.isupper() else (dst[0].upper() + dst[1:] if src[0].isupper() else dst)


def normalize_tone(text: str) -> str:
    """NFC + đưa dấu thanh về kiểu mới: "Số hoá đơn" -> "Số hóa đơn"."""
    return _TONE_RE.sub(_move_tone, unicodedata.normalize("NFC", text))


def normalize_text(text: str, lowercase: bool = True) -> str:
    """NFC, thống nhất dấu thanh, gộp khoảng trắng, (tùy chọn) lowercase."""
    out = _WS_RE.sub(" ", normalize_tone(text)).strip()
    return out.lower() if lowercase else out
