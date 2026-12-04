"""Smoke test cho eval module."""

import pytest

from eval import field_f1, recall_at_k
from eval.label_quality import LabelCheck, check_receipt, normalize_text, parse_vnd
from eval.receipt_qa import QuestionType, ReceiptQA, build_qa_set, generate_qa
from vision import Receipt


def test_metric_stubs_raise() -> None:
    with pytest.raises(NotImplementedError):
        field_f1({}, {})
    with pytest.raises(NotImplementedError):
        recall_at_k([], [], k=5)


def test_label_quality_stubs() -> None:
    assert LabelCheck(receipt_id="r0", passed=True).failures == []
    for fn, args in [
        (normalize_text, ("x",)),
        (parse_vnd, ("43.800",)),
        (check_receipt, ("r0", Receipt())),
    ]:
        with pytest.raises(NotImplementedError):
            fn(*args)


def test_receipt_qa_stubs() -> None:
    qa = ReceiptQA("r0", "Cửa hàng nào?", "Vincommerce", QuestionType.LOOKUP, ("store_name",))
    assert qa.qtype == "lookup"
    with pytest.raises(NotImplementedError):
        generate_qa("r0", Receipt())
    with pytest.raises(NotImplementedError):
        build_qa_set(dataset=None)
