"""Test vision.mcocr với các *dạng* nhãn gặp trong MC-OCR.

Mọi giá trị (tên cửa hàng, địa chỉ, ngày, số tiền) đều tự đặt, không chép từ dataset.
"""

import pytest

from vision.mcocr import convert_row, split_annotations


def _row(*pairs: tuple[str, str]) -> tuple[str, str]:
    return "|||".join(t for _, t in pairs), "|||".join(label for label, _ in pairs)


def test_basic_row() -> None:
    texts, labels = _row(
        ("SELLER", "TẠP HÓA MẪU"),
        ("ADDRESS", "Số 1 Đường Thử, Quận Mẫu"),
        ("TIMESTAMP", "Ngày : 03/02/2021 09:15"),
        ("TOTAL_COST", "Tổng tiền:"),
        ("TOTAL_COST", "125,000"),
    )
    out = convert_row(texts, labels)
    r = out.receipt
    assert (r.store_name, r.address) == ("TẠP HÓA MẪU", "Số 1 Đường Thử, Quận Mẫu")
    assert (r.date, r.time, r.total) == ("2021-02-03", "09:15", "125000")
    assert out.flags == []


def test_multiline_fields_are_joined() -> None:
    texts, labels = _row(
        ("SELLER", "sieu thi mau"),
        ("SELLER", "SieuThiMau CHI NHANH 2"),
        ("ADDRESS", "12 Duong Vi Du, P.3, Q.9"),
        ("ADDRESS", "Hotline: 0900.000.000"),
    )
    r = convert_row(texts, labels).receipt
    assert r.store_name == "sieu thi mau SieuThiMau CHI NHANH 2"
    assert r.address == "12 Duong Vi Du, P.3, Q.9, Hotline: 0900.000.000"


@pytest.mark.parametrize(
    ("lines", "date", "time"),
    [
        (["Ngày: 05/06/2021", "18 : 30 : 45"], "2021-06-05", "18:30"),
        (["NGÀY:", "22/09/2021 07 : 05 : 10"], "2021-09-22", "07:05"),
        (["Ngày: 14/03/2021 - 13:45"], "2021-03-14", "13:45"),
        (["Ngày : 01/12/2021", "Thời gian: 21:10"], "2021-12-01", "21:10"),
    ],
)
def test_timestamp_variants(lines: list[str], date: str, time: str) -> None:
    texts, labels = _row(*(("TIMESTAMP", line) for line in lines))
    out = convert_row(texts, labels)
    assert (out.receipt.date, out.receipt.time) == (date, time)
    assert out.flags == []


def test_dotted_time_after_dotted_date() -> None:
    texts, labels = _row(("TIMESTAMP", "07.11.2021 10.05"))
    r = convert_row(texts, labels).receipt
    assert (r.date, r.time) == ("2021-11-07", "10:05")


def test_two_times_flagged_first_kept() -> None:
    texts, labels = _row(
        ("TIMESTAMP", "Ngày giờ vào:"),
        ("TIMESTAMP", "07.11.2021 10.05"),
        ("TIMESTAMP", "Ngày/ giờ ra:"),
        ("TIMESTAMP", "07.11.2021 10.40"),
    )
    out = convert_row(texts, labels)
    assert out.receipt.time == "10:05"
    assert "multi_time" in out.flags


@pytest.mark.parametrize(
    ("lines", "total"),
    [
        (["TỔNG TIỀN PHẢI T.TOÁN", "12.300"], "12300"),
        (["Tong so tien thanh toan:", "45,600.00"], "45600"),
        (["TỔNG:", "260.500 Đ"], "260500"),
        (["TỔNG CỘNG:", "VND 333.000"], "333000"),
        (["Tiền thanh toán:", "64 000"], "64000"),
        (["58.000", "Tổng cộng (đã gồm VAT)", "58,000"], "58000"),
        (["Tiền hàng: 27.500"], "27500"),
        (["Tổng giá trị TT: 210,400"], "210400"),
        (["TONG CONG 99.900đ"], "99900"),
        (["Tổng cộng:", "61,000 61,000"], "61000"),
        (["Thanh Toán:", "15000"], "15000"),
    ],
)
def test_total_variants(lines: list[str], total: str) -> None:
    texts, labels = _row(*(("TOTAL_COST", line) for line in lines))
    out = convert_row(texts, labels)
    assert out.receipt.total == total
    assert out.flags == []


@pytest.mark.parametrize("line", ["XYZ40,000", "QRS123,456", "K.205.300"])
def test_total_glued_to_letters_is_noisy(line: str) -> None:
    out = convert_row(*_row(("TOTAL_COST", line)))
    assert out.receipt.total is not None
    assert "noisy_total" in out.flags


def test_date_digits_not_taken_as_total() -> None:
    out = convert_row(*_row(("TOTAL_COST", "Ngày: 03/11/21/21 08:40")))
    assert out.receipt.total is None
    assert out.flags == ["unparseable:total"]


@pytest.mark.parametrize(
    ("line", "date", "time"),
    [
        ("Ngày: 16/04/2021-06-35", "2021-04-16", "06:35"),
        ("25 / 07 / 2021 - 19:20", "2021-07-25", "19:20"),
    ],
)
def test_timestamp_noisy_separators(line: str, date: str, time: str) -> None:
    r = convert_row(*_row(("TIMESTAMP", line))).receipt
    assert (r.date, r.time) == (date, time)


def test_conflicting_totals_flagged() -> None:
    texts, labels = _row(
        ("TOTAL_COST", "QUẦY SỐ:"), ("TOTAL_COST", "7"), ("TOTAL_COST", "1.234.500 Đ")
    )
    out = convert_row(texts, labels)
    assert out.receipt.total == "1234500"
    assert "multi_total" in out.flags


def test_unparseable_and_unknown_labels_flagged() -> None:
    texts, labels = _row(("TOTAL_COST", "Tiền Thanh Toán"), ("TOTAL_TOTAL_COST", "x"))
    out = convert_row(texts, labels)
    assert out.receipt.total is None
    assert set(out.flags) == {"unparseable:total", "unknown_label:TOTAL_TOTAL_COST"}


def test_missing_fields_are_none_without_flags() -> None:
    texts, labels = _row(("SELLER", "CỬA HÀNG MẪU"))
    out = convert_row(texts, labels)
    assert out.receipt.date is None and out.receipt.total is None
    assert out.flags == []


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        split_annotations("a|||b", "SELLER")
