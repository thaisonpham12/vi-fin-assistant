"""Test agent: router và đồ thị LangGraph với backend giả (câu hỏi tự đặt)."""

import pytest

from agent import build_agent
from agent.graph import contextual_query
from agent.router import RECEIPT, REGULATION, route
from agent.tools import Tools
from rag import Document


class FakeVQA:
    def answer(self, image, question):  # noqa: ANN001, ANN201
        return "90.000"


class FakeRetriever:
    def retrieve(self, query, k=5):  # noqa: ANN001, ANN201
        meta = {"article_id": 7, "doc_name": "Luật Thử"}
        return [Document("1", "Luật Thử\nĐiều 9. Nội dung thử.", meta, 1.0)][:k]


@pytest.mark.parametrize(
    ("question", "has_image", "expected"),
    [
        ("Món thử nghiệm XYZ trong ảnh giá mấy đồng vậy?", True, [RECEIPT]),
        ("Theo Điều 5 Luật Thử, ai chịu trách nhiệm?", True, [REGULATION]),
        ("Hóa đơn này có đúng quy định về thuế không?", True, [RECEIPT, REGULATION]),
        ("Hóa đơn này có đúng quy định về thuế không?", False, [REGULATION]),
        ("Món thử nghiệm XYZ trong ảnh giá mấy đồng vậy?", False, [REGULATION]),
    ],
)
def test_route(question: str, has_image: bool, expected: list[str]) -> None:
    assert route(question, has_image) == expected


def test_agent_both_tools_template_answer() -> None:
    agent = build_agent(Tools(vqa=FakeVQA(), retriever=FakeRetriever()))
    out = agent.invoke({"question": "Hóa đơn này có đúng quy định không?", "image": object()})
    assert out["plan"] == [RECEIPT, REGULATION]
    assert "90.000" in out["answer"] and "Luật Thử" in out["answer"]


def test_agent_uses_llm_with_tool_context() -> None:
    seen = {}

    def llm(prompt: str) -> str:
        seen["prompt"] = prompt
        return " Trả lời. "

    agent = build_agent(Tools(retriever=FakeRetriever()), llm=llm)
    out = agent.invoke({"question": "Theo luật, phải làm gì?"})
    assert out["answer"] == "Trả lời."
    assert "Điều 9" in seen["prompt"]


def test_agent_reports_tool_error() -> None:
    agent = build_agent(Tools(retriever=FakeRetriever()))  # không có VLM
    out = agent.invoke({"question": "Tổng tiền là bao nhiêu?", "image": object()})
    assert out["errors"] and "VLM" in out["answer"]


def test_contextual_query_follow_up() -> None:
    hist = [("Theo Luật Thử, vượt đèn đỏ bị phạt bao nhiêu?", "…")]
    assert contextual_query("còn đi sai làn thì sao?", hist).startswith("Theo Luật Thử")
    assert contextual_query("Mức phạt nồng độ cồn là bao nhiêu?", hist).startswith("Mức phạt")
    assert contextual_query("còn đi sai làn thì sao?", []) == "còn đi sai làn thì sao?"


def test_follow_up_uses_previous_question_for_retrieval_and_prompt() -> None:
    seen = {}

    class SpyRetriever(FakeRetriever):
        def retrieve(self, query, k=5):  # noqa: ANN001, ANN201
            seen["query"] = query
            return super().retrieve(query, k)

    def llm(prompt: str) -> str:
        seen["prompt"] = prompt
        return "ok"

    agent = build_agent(Tools(retriever=SpyRetriever()), llm=llm)
    hist = [("Theo luật, doanh nghiệp thử phải nộp hồ sơ gì?", "Hồ sơ gồm A và B.")]
    out = agent.invoke({"question": "còn thời hạn thì sao?", "history": hist})
    assert out["plan"] == [REGULATION]
    assert "doanh nghiệp thử" in seen["query"]
    assert "Hồ sơ gồm A và B." in seen["prompt"]


def test_receipt_only_skips_llm_when_configured() -> None:
    calls = []
    agent = build_agent(
        Tools(vqa=FakeVQA()), llm=lambda p: calls.append(p) or "x", synthesize_receipt_only=False
    )
    out = agent.invoke({"question": "Món thử nghiệm XYZ trong ảnh giá mấy đồng vậy?", "image": 1})
    assert out["answer"] == "Theo hóa đơn: 90.000" and not calls
