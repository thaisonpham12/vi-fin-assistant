"""Chatbot Gradio cho agent: hỏi đáp nhiều lượt, ảnh hóa đơn giữ nguyên giữa các lượt.

Chạy: `uv run python scripts/run_chat.py` (máy không GPU: chỉ tra luật) hoặc trên Kaggle
`!python scripts/run_chat.py --adapter $ADAPTER --share` (có VLM, link công khai tạm thời).

Logic một lượt (`chat_turn`) tách khỏi Gradio để test không cần giao diện; gradio import trễ.
"""

from __future__ import annotations

from typing import Any

from agent.router import mentions_receipt
from serving.app import run_agent

__all__ = ["build_ui", "chat_turn", "format_reply"]

TOOL_LABELS = {"ask_receipt": "đọc hóa đơn", "search_regulations": "tra luật"}

# Câu hỏi mẫu tự đặt (không lấy từ dataset), chọn theo phạm vi corpus luật
EXAMPLES = [
    "Cửa hàng có bắt buộc phải niêm yết giá hàng hóa không?",
    "Tổ chức tín dụng có được từ chối chi trả tiền gửi cho khách hàng không?",
    "Cửa hàng trên hóa đơn này tên là gì?",
    "Theo quy định, cửa hàng trên hóa đơn này có được bán cao hơn giá niêm yết không?",
]

NEED_IMAGE = "Câu hỏi này nhắc tới hóa đơn: hãy tải ảnh hóa đơn ở khung bên trái rồi hỏi lại."

HEADER = """# Trợ lý tài chính tiếng Việt
Hỏi về **ảnh hóa đơn** (tải ảnh bên trái, ảnh được giữ cho các câu hỏi sau) hoặc về **quy định
pháp luật**. Agent tự chọn công cụ: đọc hóa đơn bằng Qwen2-VL-2B + LoRA, tra luật bằng BM25 +
bge-m3 trên 141 văn bản luật (ngân hàng, tín dụng, giá, đấu giá, …; chưa có luật thuế và
nghị định về hóa đơn). Câu trả lời chỉ mang tính tham khảo."""


def format_reply(result: dict[str, Any]) -> str:
    """Markdown cho một câu trả lời: nội dung, nguồn luật (gộp trùng), công cụ, thời gian."""
    parts = [result["answer"]]
    names = list(dict.fromkeys(s["doc_name"] for s in result.get("sources") or []))
    if names:
        parts.append("**Nguồn:** " + "; ".join(names))
    tools = ", ".join(TOOL_LABELS.get(t, t) for t in result.get("tools") or [])
    ms = result["latency_ms"]
    took = f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} giây"
    parts.append(f"<sub>Công cụ: {tools or 'không'} · {took}</sub>")
    return "\n\n".join(parts)


def chat_turn(
    agent: Any,
    question: str,
    image: Any,
    messages: list[dict[str, str]],
    history: list[tuple[str, str]],
    max_turns: int = 6,
) -> tuple[str, list[dict[str, str]], list[tuple[str, str]]]:
    """Một lượt chat: trả (ô nhập rỗng, tin nhắn hiển thị mới, lịch sử cho agent mới)."""
    question = (question or "").strip()
    if not question:
        return "", messages, history
    if image is None and mentions_receipt(question):
        user_msg = {"role": "user", "content": question}
        return "", [*messages, user_msg, {"role": "assistant", "content": NEED_IMAGE}], history
    if image is not None:
        from PIL import ImageOps

        image = ImageOps.exif_transpose(image).convert("RGB")
    result = run_agent(agent, question, image, history[-max_turns:])
    messages = [
        *messages,
        {"role": "user", "content": question},
        {"role": "assistant", "content": format_reply(result)},
    ]
    history = [*history, (question, result["answer"])][-max_turns:]
    return "", messages, history


def backend_status(info: dict[str, Any]) -> str:
    """Một dòng mô tả backend đang bật."""
    vlm = "bật" if info.get("vlm") else "tắt (cần GPU)"
    rag = info.get("rag_mode", "bm25") if info.get("rag") else "chưa có index"
    llm = "Qwen2-VL" if info.get("llm") else "theo mẫu"
    return f"<sub>VLM: {vlm} · RAG: {rag} · tổng hợp: {llm}</sub>"


def build_ui(agent: Any, info: dict[str, Any], max_turns: int = 6) -> Any:
    """Dựng giao diện Gradio Blocks; gọi `.launch()` để chạy."""
    import gradio as gr

    def respond(question: str, image: Any, messages: list, history: list) -> tuple:
        return chat_turn(agent, question, image, messages or [], history or [], max_turns)

    # Gradio 5 cần type="messages"; Gradio 6 chỉ còn dạng messages và bỏ tham số này
    chat_kwargs = {"type": "messages"} if gr.__version__.startswith("5.") else {}

    with gr.Blocks(title="Trợ lý tài chính tiếng Việt") as demo:
        gr.Markdown(HEADER)
        gr.Markdown(backend_status(info))
        history = gr.State([])
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="pil", label="Ảnh hóa đơn (tùy chọn)")
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(label="Hội thoại", height=520, **chat_kwargs)
                question = gr.Textbox(
                    placeholder="Nhập câu hỏi rồi nhấn Enter…", show_label=False, autofocus=True
                )
                with gr.Row():
                    send = gr.Button("Gửi", variant="primary")
                    clear = gr.Button("Hội thoại mới")
        gr.Examples(EXAMPLES, inputs=question, label="Câu hỏi mẫu")

        io = {
            "inputs": [question, image, chatbot, history],
            "outputs": [question, chatbot, history],
        }
        question.submit(respond, **io)
        send.click(respond, **io)
        clear.click(lambda: ([], [], None), outputs=[chatbot, history, image])
    return demo
