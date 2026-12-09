"""Smoke test cho vision module: import được, API đúng hình dạng (không cần GPU)."""

import pytest

from vision import FIELD_QUESTIONS, MCOCR_FIELDS, LineItem, Receipt, ReceiptVQA
from vision.vqa import build_messages, clean_answer


def test_receipt_schema_defaults() -> None:
    receipt = Receipt(items=[LineItem(name="Táo", amount="45.000")])
    assert receipt.total is None
    assert receipt.items[0].name == "Táo"


def test_mcocr_fields_exist_in_schema() -> None:
    assert set(MCOCR_FIELDS) <= set(Receipt.model_fields)
    assert set(FIELD_QUESTIONS) == set(MCOCR_FIELDS)


def test_vqa_requires_load() -> None:
    model = ReceiptVQA(model_name="dummy")
    assert model.model is None
    with pytest.raises(RuntimeError):
        model.answer(image=None, question="Tổng tiền?")


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("  125.000  ", "125.000"),
        ("Trả lời: Tiền mặt", "Tiền mặt"),
        ("Answer: 09:15\nGiải thích thêm...", "09:15"),
        ('"CỬA HÀNG MẪU"', "CỬA HÀNG MẪU"),
        ("\n\n", ""),
    ],
)
def test_clean_answer(raw: str, clean: str) -> None:
    assert clean_answer(raw) == clean


def test_build_messages_has_image_and_question() -> None:
    msgs = build_messages("Tổng tiền?")
    content = msgs[0]["content"]
    assert content[0] == {"type": "image"}
    assert "Tổng tiền?" in content[1]["text"]


def test_extract_fields_asks_each_field() -> None:
    class FakeVQA(ReceiptVQA):
        def answer(self, image: object, question: str) -> str:
            return {"Hóa đơn được in lúc mấy giờ?": "  "}.get(question, question[:5])

    receipt = FakeVQA(model_name="fake").extract_fields(image=None)
    assert receipt.store_name == "Tên c"
    assert receipt.time is None  # câu trả lời rỗng -> None
