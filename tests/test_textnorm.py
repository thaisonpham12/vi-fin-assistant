"""Test chuẩn hóa văn bản tiếng Việt (dấu thanh, khoảng trắng)."""

import pytest

from vision.textnorm import normalize_text, normalize_tone


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Số hoá đơn", "Số hóa đơn"),
        ("Thuý", "Thúy"),
        ("quý khách", "quý khách"),  # "qu" + ý: giữ nguyên
        ("hoàn tiền", "hoàn tiền"),  # có phụ âm cuối: giữ nguyên
        ("HOÁ ĐƠN", "HÓA ĐƠN"),
    ],
)
def test_normalize_tone(raw: str, expected: str) -> None:
    assert normalize_tone(raw) == expected


def test_normalize_text() -> None:
    assert normalize_text("  Kem  hương\tsầu riêng ") == "kem hương sầu riêng"
