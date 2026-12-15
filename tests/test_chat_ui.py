"""Test chatbot: một lượt chat với agent giả (câu hỏi tự đặt), dựng giao diện Gradio."""

import pytest
from PIL import Image

from serving.chat_ui import chat_turn, format_reply


class FakeAgent:
    def __init__(self) -> None:
        self.calls = []

    def invoke(self, state):  # noqa: ANN001, ANN201
        self.calls.append(state)
        n = len(state["history"])
        return {
            "answer": f"đáp {n}",
            "plan": ["search_regulations"],
            "retrieved": [
                {"doc_name": "Luật Thử", "article_id": 1, "text": "a"},
                {"doc_name": "Luật Thử", "article_id": 2, "text": "b"},
            ],
        }


def test_format_reply_dedupes_sources() -> None:
    md = format_reply(
        {
            "answer": "Trả lời.",
            "tools": ["search_regulations"],
            "sources": [{"doc_name": "Luật Thử"}, {"doc_name": "Luật Thử"}],
            "latency_ms": 1500.0,
        }
    )
    assert md.startswith("Trả lời.") and md.count("Luật Thử") == 1
    assert "tra luật" in md and "1.5 giây" in md


def test_chat_turn_keeps_history_and_image() -> None:
    agent = FakeAgent()
    img = Image.new("RGBA", (8, 8))
    box, msgs, hist = chat_turn(agent, " Câu một? ", img, [], [], max_turns=2)
    assert box == "" and len(msgs) == 2 and hist == [("Câu một?", "đáp 0")]
    assert agent.calls[0]["image"].mode == "RGB"
    for q in ["Câu hai?", "Câu ba?"]:
        _, msgs, hist = chat_turn(agent, q, img, msgs, hist, max_turns=2)
    assert len(msgs) == 6 and [q for q, _ in hist] == ["Câu hai?", "Câu ba?"]
    assert len(agent.calls[-1]["history"]) == 2


def test_chat_turn_ignores_empty_question() -> None:
    agent = FakeAgent()
    assert chat_turn(agent, "   ", None, [], []) == ("", [], [])
    assert not agent.calls


def test_build_ui() -> None:
    pytest.importorskip("gradio")
    from serving.chat_ui import build_ui

    demo = build_ui(FakeAgent(), {"rag": True, "rag_mode": "bm25"})
    assert demo is not None


def test_chat_turn_asks_for_image_when_receipt_mentioned() -> None:
    agent = FakeAgent()
    _, msgs, hist = chat_turn(agent, "Cửa hàng trên hóa đơn này tên là gì?", None, [], [])
    assert "tải ảnh" in msgs[-1]["content"] and hist == [] and not agent.calls
