"""Đồ thị LangGraph: router -> ask_receipt? -> search_regulations? -> answer.

Bước answer: có `llm` (callable prompt -> str) thì tổng hợp bằng LLM, chỉ dựa trên kết quả
tool; không có thì ghép theo mẫu (câu trả lời từ ảnh + trích dẫn điều luật). Lỗi tool được
ghi vào state và nêu trong câu trả lời thay vì làm sập cả yêu cầu.

Hội thoại nhiều lượt: `history` là các lượt (hỏi, đáp) trước. Câu hỏi nối tiếp ("còn mức phạt
thì sao?") được ghép với câu hỏi trước để chọn tool và tra luật; LLM tổng hợp thấy vài lượt gần
nhất. VLM vẫn nhận nguyên câu hỏi hiện tại (mô hình được train trên câu hỏi đơn).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from typing import Any, TypedDict

from agent.router import RECEIPT, REGULATION, route
from agent.tools import Tools

__all__ = ["AgentState", "build_agent", "build_prompt", "contextual_query"]

SNIPPET_CHARS = 400
HISTORY_TURNS = 3  # số lượt trước đưa vào prompt tổng hợp
HISTORY_CHARS = 300  # cắt bớt mỗi câu trả lời cũ trong prompt

# Câu hỏi nối tiếp: mở đầu bằng "còn/vậy/thế/thì/nếu vậy/..." hoặc kết thúc bằng "thì sao"
_FOLLOW_UP_RE = re.compile(
    r"^\s*(còn|vậy|thế|thì|nếu vậy|nếu thế|như vậy|trường hợp đó|trường hợp này)\b"
    r"|\bthì sao\s*\??\s*$",
    re.IGNORECASE,
)


class AgentState(TypedDict, total=False):
    """State truyền giữa các node."""

    question: str
    image: Any
    history: list[tuple[str, str]]
    query: str
    plan: list[str]
    receipt_answer: str | None
    retrieved: list[dict[str, Any]]
    errors: list[str]
    answer: str


def contextual_query(question: str, history: list[tuple[str, str]] | None) -> str:
    """Câu truy vấn cho router/RAG: câu nối tiếp được ghép sau câu hỏi trước của người dùng."""
    q = unicodedata.normalize("NFC", question).strip()
    if history and _FOLLOW_UP_RE.search(q):
        return f"{history[-1][0].strip()} {q}"
    return q


def build_prompt(state: AgentState) -> str:
    """Prompt cho LLM tổng hợp: chỉ dùng thông tin từ tool, trích nguồn."""
    parts = [
        "Bạn là trợ lý tài chính. Trả lời ngắn gọn bằng tiếng Việt, chỉ dựa trên thông tin "
        "dưới đây; nếu không đủ thông tin thì nói rõ. Nêu tên văn bản luật khi trích dẫn."
    ]
    turns = (state.get("history") or [])[-HISTORY_TURNS:]
    if turns:
        lines = [f"Người dùng: {u}\nTrợ lý: {a[:HISTORY_CHARS]}" for u, a in turns]
        parts.append("Hội thoại trước:\n" + "\n".join(lines))
    if state.get("receipt_answer"):
        parts.append(f"Thông tin đọc từ hóa đơn: {state['receipt_answer']}")
    for i, d in enumerate(state.get("retrieved") or [], 1):
        parts.append(f"[{i}] {d['text'][:1200]}")
    parts.append(f"Câu hỏi: {state['question']}")
    return "\n\n".join(parts)


def template_answer(state: AgentState) -> str:
    """Câu trả lời không cần LLM: kết quả từ ảnh + đoạn luật liên quan nhất."""
    lines = []
    if state.get("receipt_answer"):
        lines.append(f"Theo hóa đơn: {state['receipt_answer']}")
    docs = state.get("retrieved") or []
    if docs:
        body = docs[0]["text"].split("\n", 1)[-1].strip()
        snippet = body[:SNIPPET_CHARS] + ("…" if len(body) > SNIPPET_CHARS else "")
        lines.append(f"Quy định liên quan ({docs[0]['doc_name']}): {snippet}")
        if len(docs) > 1:
            lines.append("Xem thêm: " + "; ".join(d["doc_name"] for d in docs[1:]))
    for e in state.get("errors") or []:
        lines.append(f"(Không thực hiện được: {e})")
    return "\n".join(lines) or "Không tìm được thông tin để trả lời."


def build_agent(
    tools: Tools,
    llm: Callable[[str], str] | None = None,
    k: int = 3,
    synthesize_receipt_only: bool = True,
) -> Any:
    """Compile đồ thị LangGraph; gọi `.invoke({"question": ..., "image": ..., "history": ...})`.

    `synthesize_receipt_only=False`: câu hỏi chỉ về hóa đơn trả thẳng đáp án VLM, bỏ bước
    LLM tổng hợp (nhanh hơn vài giây trên T4).
    """
    from langgraph.graph import END, START, StateGraph

    def plan_node(state: AgentState) -> AgentState:
        query = contextual_query(state["question"], state.get("history"))
        has_image = state.get("image") is not None
        return {"query": query, "plan": route(query, has_image), "errors": []}

    def receipt_node(state: AgentState) -> AgentState:
        try:
            return {"receipt_answer": tools.ask_receipt(state.get("image"), state["question"])}
        except Exception as e:  # noqa: BLE001 — lỗi tool trả về cho người dùng
            return {"receipt_answer": None, "errors": [*state.get("errors", []), str(e)]}

    def regulation_node(state: AgentState) -> AgentState:
        try:
            query = state.get("query") or state["question"]
            return {"retrieved": tools.search_regulations(query, k=k)}
        except Exception as e:  # noqa: BLE001
            return {"retrieved": [], "errors": [*state.get("errors", []), str(e)]}

    def answer_node(state: AgentState) -> AgentState:
        has_info = state.get("receipt_answer") or state.get("retrieved")
        receipt_only = state.get("plan") == [RECEIPT]
        if llm is not None and has_info and (synthesize_receipt_only or not receipt_only):
            return {"answer": llm(build_prompt(state)).strip()}
        return {"answer": template_answer(state)}

    def after_plan(state: AgentState) -> str:
        return RECEIPT if RECEIPT in state["plan"] else REGULATION

    def after_receipt(state: AgentState) -> str:
        return REGULATION if REGULATION in state["plan"] else "answer"

    g = StateGraph(AgentState)
    g.add_node("plan", plan_node)
    g.add_node(RECEIPT, receipt_node)
    g.add_node(REGULATION, regulation_node)
    g.add_node("answer", answer_node)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", after_plan, [RECEIPT, REGULATION])
    g.add_conditional_edges(RECEIPT, after_receipt, [REGULATION, "answer"])
    g.add_edge(REGULATION, "answer")
    g.add_edge("answer", END)
    return g.compile()
