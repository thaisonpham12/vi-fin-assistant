"""FastAPI app. Import fastapi trễ để module import được khi chưa cài extra `serve`.

Stub: chỉ có /health; endpoint mô hình chưa cài đặt.
"""

from __future__ import annotations

from typing import Any


def create_app() -> Any:
    """Tạo FastAPI app với `/health`; `/chat` sẽ gọi agent sau."""
    from fastapi import FastAPI

    app = FastAPI(title="vi-fin-assistant")

    @app.get("/health")
    def health() -> dict[str, str]:
        """Kiểm tra liveness."""
        return {"status": "ok"}

    @app.post("/chat")
    def chat(payload: dict[str, Any]) -> dict[str, Any]:
        """Nhận câu hỏi (+ ảnh tùy chọn) và trả lời qua agent."""
        raise NotImplementedError

    return app
