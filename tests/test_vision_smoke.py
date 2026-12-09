"""Smoke test cho vision module: import được, API stub đúng hình dạng."""

import pytest

from vision import FIELD_QUESTIONS, MCOCR_FIELDS, LineItem, Receipt, ReceiptVQA


def test_receipt_schema_defaults() -> None:
    receipt = Receipt(items=[LineItem(name="Táo", amount="45.000")])
    assert receipt.total is None
    assert receipt.items[0].name == "Táo"


def test_mcocr_fields_exist_in_schema() -> None:
    assert set(MCOCR_FIELDS) <= set(Receipt.model_fields)
    assert set(FIELD_QUESTIONS) == set(MCOCR_FIELDS)


def test_vqa_stub_raises() -> None:
    model = ReceiptVQA(model_name="dummy")
    assert model.model is None
    with pytest.raises(NotImplementedError):
        model.answer(image=None, question="Tổng tiền?")


def test_extract_fields_asks_each_field() -> None:
    class FakeVQA(ReceiptVQA):
        def answer(self, image: object, question: str) -> str:
            return {"Hóa đơn được in lúc mấy giờ?": "  "}.get(question, question[:5])

    receipt = FakeVQA(model_name="fake").extract_fields(image=None)
    assert receipt.store_name == "Tên c"
    assert receipt.time is None  # câu trả lời rỗng -> None
