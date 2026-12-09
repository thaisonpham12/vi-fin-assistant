"""Test parse tiền/ngày/giờ và luật nhất quán.

Các *định dạng* giống trong dataset, còn mọi giá trị đều tự đặt.
"""

import pytest

from eval.label_quality import check_receipt, parse_date, parse_quantity, parse_time, parse_vnd
from vision.schema import LineItem, Receipt


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("43.800", 43800.0),
        ("43,800", 43800.0),
        ("1.234.000", 1234000.0),
        ("99 999", 99999.0),
        ("43.800đ", 43800.0),
        ("43.800 VNĐ", 43800.0),
        ("VND52.300", 52300.0),
        ("100.000.00", None),  # lỗi OCR: không đoán
        ("-15.000", -15000.0),
        ("1,234,000.00", 1234000.0),
        (43800, 43800.0),
        (43800.0, 43800.0),
        ("0", 0.0),
        ("abc", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_vnd(raw, expected) -> None:
    assert parse_vnd(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("1", 1.0), ("0.952", 0.952), ("1,5", 1.5), (2, 2.0), ("x", None)],
)
def test_parse_quantity(raw, expected) -> None:
    assert parse_quantity(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("03/05/2021", "2021-05-03"),
        ("03-05-2021", "2021-05-03"),
        ("03.05.2021", "2021-05-03"),
        ("2021-05-03", "2021-05-03"),
        ("03/05/2021-19:42", "2021-05-03"),
        ("10:15:30 - 06/07/2021", "2021-07-06"),
        ("10.15.30 - 06/07/21", "2021-07-06"),
        ("Ngày 06 tháng 07 năm 2021", "2021-07-06"),
        ("32/13/2020", None),
        ("21:37", None),
    ],
)
def test_parse_date(raw, expected) -> None:
    assert parse_date(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("21:37", "21:37"),
        ("11:28:05", "11:28"),
        ("03/05/2021-19:42", "19:42"),
        ("10.15.30 - 06/07/2021", "10:15"),
        ("9h05", "09:05"),
        ("15.56", "15:56"),
        ("16-26-28", "16:26"),
        ("03.05.2021", None),  # ngày, không phải giờ
        ("25:00", None),
    ],
)
def test_parse_time(raw, expected) -> None:
    assert parse_time(raw) == expected


def _sample_receipt(**overrides) -> Receipt:
    base = {
        "date": "06/07/2021",
        "time": "10:15",
        "items": [
            LineItem(name="Táo", quantity="1", unit_price="45.000", amount="45.000"),
            LineItem(name="Bắp cải", quantity="2", unit_price="15.250", amount="30.500"),
        ],
        "total": "75.500",
        "paid": "100.000",
        "change": "24.500",
    }
    return Receipt(**(base | overrides))


def test_check_receipt_passes_consistent_receipt() -> None:
    result = check_receipt("r0", _sample_receipt())
    assert result.passed, result.failures
    assert result.n_checks >= 6


def test_check_receipt_flags_inconsistencies() -> None:
    result = check_receipt("r1", _sample_receipt(total="999.000", time="99:99"))
    assert not result.passed
    assert {"items_sum", "change", "bad_time"} <= set(result.failures)


def test_check_receipt_item_math_and_discount() -> None:
    receipt = Receipt(
        items=[LineItem(quantity="2", unit_price="10.000", amount="20.000")],
        discount="-5.000",
        total="15.000",
    )
    assert check_receipt("r2", receipt).passed
    bad = receipt.model_copy(
        update={"items": [LineItem(quantity="3", unit_price="10.000", amount="20.000")]}
    )
    assert "item_math" in check_receipt("r3", bad).failures


def test_check_receipt_empty_is_vacuous_pass() -> None:
    result = check_receipt("r4", Receipt())
    assert result.passed and result.n_checks == 0


def test_check_receipt_percent_discount_not_flagged() -> None:
    result = check_receipt("r5", Receipt(discount="20%", total="880.000"))
    assert result.passed


def test_check_receipt_ambiguous_paid_skips_change() -> None:
    # "Tiền khách trả" = số phải trả (không có dòng "Tiền mặt")
    receipt = Receipt(paid="67.000", total="67.000", change="33.000")
    result = check_receipt("r6", receipt)
    assert result.passed
    assert "change" not in result.failures
