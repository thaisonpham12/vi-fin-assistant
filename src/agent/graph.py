"""Đồ thị LangGraph: router -> ask_receipt? -> search_regulations? -> answer.

Bước answer: có `llm` (callable prompt -> str) thì tổng hợp bằng LLM, chỉ dựa trên kết quả
tool; không có thì ghép theo mẫu (câu trả lời từ ảnh + trích dẫn điều luật). Lỗi tool được
ghi vào state và nêu trong câu trả lời thay vì làm sập cả yêu cầu.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypedDict

from agent.router import RECEIPT, REGULATION, route
from agent.tools import Tools

__all__ = ["AgentState", "build_agent", "build_prompt"]

SNIPPET_CHARS = 400


class AgentState(TypedDict, total=False):
    """State truyền giữa các node."""

    question: str
    image: Any
    plan: list[str]
    receipt_answer: str | None
    retrieved: list[dict[str, Any]]
    errors: list[str]
    answer: str


def build_prompt(state: AgentState) -> str:
    """Prompt cho LLM tổng hợp: chỉ dùng thông tin từ tool, trích nguồn."""
    parts = [
        "Bạn là trợ lý tài chính. Trả lời ngắn gọn bằng tiếng Việt, chỉ dựa trên thông tin "
        "dưới đây; nếu không đủ thông tin thì nói rõ. Nêu tên văn bản luật khi trích dẫn."
    ]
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


def build_agent(tools: Tools, llm: Callable[[str], str] | None = None, k: int = 3) -> Any:
    """Compile đồ thị LangGraph; gọi `.invoke({"question": ..., "image": ...})`."""
    from langgraph.graph import END, START, StateGraph

    def plan_node(state: AgentState) -> AgentState:
        return {"plan": route(state["question"], state.get("image") is not None), "errors": []}

    def receipt_node(state: AgentState) -> AgentState:
        try:
            return {"receipt_answer": tools.ask_receipt(state.get("image"), state["question"])}
        except Exception as e:  # noqa: BLE001 — lỗi tool trả về cho người dùng
            return {"receipt_answer": None, "errors": [*state.get("errors", []), str(e)]}

    def regulation_node(state: AgentState) -> AgentState:
        try:
            return {"retrieved": tools.search_regulations(state["question"], k=k)}
        except Exception as e:  # noqa: BLE001
            return {"retrieved": [], "errors": [*state.get("errors", []), str(e)]}

    def answer_node(state: AgentState) -> AgentState:
        has_info = state.get("receipt_answer") or state.get("retrieved")
        if llm is not None and has_info:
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
