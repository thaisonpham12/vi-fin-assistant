"""Phát hiện ảnh trùng giữa các dataset bằng perceptual hash (dHash).

Dùng để tìm ảnh MC-OCR nằm trong ReceiptVQA (bài báo ReceiptVQA có trộn ảnh MC-OCR),
tránh rò rỉ khi một hóa đơn rơi vào train của bộ này và test của bộ kia.
dHash chịu được nén lại JPEG và đổi kích thước; xoay thì xử lý bằng cách hash cả 4 hướng.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from PIL import Image

__all__ = ["Match", "dhash", "dhash_rotations", "find_matches", "hamming"]

HASH_SIZE = 16  # 16x16 = 256 bit


def dhash(image: Image.Image, hash_size: int = HASH_SIZE) -> int:
    """Difference hash: so sánh độ sáng các pixel kề nhau theo chiều ngang."""
    if image.format == "JPEG":
        image.draft("L", (hash_size * 8, hash_size * 8))  # giải mã JPEG ở độ phân giải thấp
    small = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    px = small.tobytes()
    bits = 0
    for row in range(hash_size):
        base = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (px[base + col] > px[base + col + 1])
    return bits


def dhash_rotations(image: Image.Image, hash_size: int = HASH_SIZE) -> tuple[int, ...]:
    """dHash của ảnh ở 4 hướng xoay 0/90/180/270 độ."""
    if image.format == "JPEG":
        image.draft("L", (hash_size * 8, hash_size * 8))
    base = image.convert("L")
    return tuple(dhash(base.rotate(angle, expand=True), hash_size) for angle in (0, 90, 180, 270))


def hamming(a: int, b: int) -> int:
    """Số bit khác nhau giữa hai hash."""
    return (a ^ b).bit_count()


@dataclass(frozen=True)
class Match:
    """Một cặp ảnh nghi trùng: `query` (vd MC-OCR) khớp `target` (vd ReceiptVQA)."""

    query: str
    target: str
    distance: int
    rotation: int  # góc xoay (độ) của query cho khoảng cách nhỏ nhất


def find_matches(
    queries: Mapping[str, tuple[int, ...]],
    targets: Iterable[tuple[str, int]],
    max_distance: int,
) -> list[Match]:
    """Với mỗi query (hash 4 hướng), tìm target gần nhất; giữ cặp có khoảng cách <= ngưỡng."""
    target_list = list(targets)
    out = []
    for qname, qhashes in queries.items():
        best: Match | None = None
        for tname, thash in target_list:
            for k, qh in enumerate(qhashes):
                d = hamming(qh, thash)
                if best is None or d < best.distance:
                    best = Match(qname, tname, d, k * 90)
        if best is not None and best.distance <= max_distance:
            out.append(best)
    return out
