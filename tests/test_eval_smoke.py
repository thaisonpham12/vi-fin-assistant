"""Smoke test cho eval module."""

import pytest

from eval import anls, exact_match, field_f1, field_report, mrr_at_k, recall_at_k
from eval.label_quality import LabelCheck, check_receipt, normalize_text, parse_vnd
from eval.receipt_qa import QuestionType, ReceiptQA, build_qa_set, generate_qa
from vision import Receipt


def test_metrics_api() -> None:
    assert anls("a", "a") == exact_match("a", "a") == 1.0
    assert field_f1({}, {}) == field_report([]).f1 == 0.0
    assert recall_at_k([], [], k=5) == mrr_at_k([], [], k=5) == 0.0


def test_label_quality_api() -> None:
    assert LabelCheck(receipt_id="r0", passed=True).failures == []
    assert normalize_text(" X ") == "x"
    assert parse_vnd("43.800") == 43800.0
    assert check_receipt("r0", Receipt()).passed


def test_receipt_qa_stubs() -> None:
    qa = ReceiptQA("r0", "Cửa hàng nào?", "Cửa hàng mẫu", QuestionType.LOOKUP, ("store_name",))
    assert qa.qtype == "lookup"
    with pytest.raises(NotImplementedError):
        generate_qa("r0", Receipt())
    with pytest.raises(NotImplementedError):
        build_qa_set(dataset=None)
