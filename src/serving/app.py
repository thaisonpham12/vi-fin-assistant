"""FastAPI app: `/health` và `/chat` (câu hỏi + ảnh hóa đơn tùy chọn) gọi agent LangGraph.

Chạy (PowerShell, máy không GPU: chỉ RAG; có GPU: thêm VLM + LLM tổng hợp):
    uv run uvicorn serving.app:app --app-dir src --port 8000
    curl -F "question=Theo luật, ..." -F "image=@hoa_don.jpg" http://localhost:8000/chat

fastapi/torch import trễ để module import được khi chưa cài extra `serve`/`vision`.
"""

# không dùng `from __future__ import annotations`: FastAPI cần đánh giá chú thích kiểu của
# endpoint lúc định nghĩa (Form/File/UploadFile được import cục bộ trong create_app).
import io
import time
from pathlib import Path
from typing import Annotated, Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "serving.yaml"


def build_default_agent(
    config_path: str | Path = DEFAULT_CONFIG, adapter: str | Path | None = None
) -> tuple[Any, dict[str, Any]]:
    """Dựng agent từ configs/serving.yaml; trả (agent, thông tin backend đã bật).

    `adapter`: ghi đè đường dẫn LoRA trong config (vd /kaggle/working/.../final).
    """
    from agent.graph import build_agent
    from agent.tools import Tools
    from rag.retriever import HybridRetriever

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    rag_cfg = yaml.safe_load((ROOT / cfg["rag"]["config"]).read_text(encoding="utf-8"))
    index_dir = ROOT / rag_cfg["index"]["dir"]
    retriever = None
    if (index_dir / "chunks.jsonl").exists():
        retriever = HybridRetriever.from_dir(
            index_dir,
            embed_model=rag_cfg["index"]["embed_model"],
            rrf_k=rag_cfg["retrieval"]["rrf_k"],
            candidates=rag_cfg["retrieval"]["candidates"],
        )

    vqa = None
    vcfg = cfg["vlm"]
    enabled = vcfg["enabled"]
    if enabled == "auto":
        try:
            import torch

            enabled = torch.cuda.is_available()
        except ImportError:
            enabled = False
    if enabled:
        from vision.vqa import ReceiptVQA

        adapter = adapter or vcfg.get("adapter")
        adapter_path = ROOT / adapter if adapter and not Path(adapter).is_absolute() else adapter
        vqa = ReceiptVQA(
            model_name=vcfg["base"],
            adapter_path=adapter_path,
            dtype=vcfg["dtype"],
            min_pixels=vcfg["min_pixels"],
            max_pixels=vcfg["max_pixels"],
            max_new_tokens=vcfg["max_new_tokens"],
        )
        vqa.load()

    llm = None
    if vqa is not None and cfg["llm"]["use_vlm_as_llm"]:
        n = cfg["llm"]["max_new_tokens"]

        def llm(prompt: str) -> str:
            return vqa.chat(prompt, max_new_tokens=n)

    info = {
        "adapter": str(adapter_path) if vqa is not None and adapter_path else None,
        "rag": retriever is not None,
        "rag_mode": "hybrid" if retriever and retriever.dense is not None else "bm25",
        "vlm": vqa is not None,
        "llm": llm is not None,
    }
    agent = build_agent(
        Tools(vqa=vqa, retriever=retriever),
        llm=llm,
        k=cfg["rag"]["k"],
        synthesize_receipt_only=cfg["llm"].get("synthesize_receipt_only", True),
    )
    return agent, info


def run_agent(
    agent: Any,
    question: str,
    image: Any = None,
    history: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Gọi agent, trả JSON gọn: câu trả lời, tool đã gọi, nguồn trích dẫn, thời gian.

    `history`: các lượt (hỏi, đáp) trước trong cùng hội thoại.
    """
    t0 = time.perf_counter()
    state = agent.invoke({"question": question, "image": image, "history": history or []})
    return {
        "answer": state.get("answer", ""),
        "tools": state.get("plan", []),
        "receipt_answer": state.get("receipt_answer"),
        "sources": [
            {"doc_name": d["doc_name"], "article_id": d["article_id"]}
            for d in state.get("retrieved") or []
        ],
        "errors": state.get("errors") or [],
        "latency_ms": round(1000 * (time.perf_counter() - t0), 1),
    }


def create_app(agent: Any = None, info: dict[str, Any] | None = None) -> Any:
    """Tạo FastAPI app; `agent=None` thì dựng từ configs/serving.yaml lúc khởi động."""
    from contextlib import asynccontextmanager

    from fastapi import FastAPI, File, Form, HTTPException, UploadFile

    state: dict[str, Any] = {"agent": agent, "info": info or {}}

    @asynccontextmanager
    async def lifespan(_: Any) -> Any:
        if state["agent"] is None:
            state["agent"], state["info"] = build_default_agent()
        yield

    app = FastAPI(title="vi-fin-assistant", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Liveness + backend nào đang bật."""
        return {"status": "ok", **state["info"]}

    @app.post("/chat")
    async def chat(
        question: Annotated[str, Form()],
        image: Annotated[UploadFile | None, File()] = None,
    ) -> dict[str, Any]:
        """Hỏi agent; `image` là ảnh hóa đơn (jpg/png) tùy chọn."""
        if not question.strip():
            raise HTTPException(400, "question rỗng")
        pil = None
        if image is not None:
            from PIL import Image, ImageOps

            try:
                pil = ImageOps.exif_transpose(Image.open(io.BytesIO(await image.read())))
                pil = pil.convert("RGB")
            except Exception as e:  # noqa: BLE001
                raise HTTPException(400, f"Ảnh không đọc được: {e}") from e
        return run_agent(state["agent"], question, pil)

    return app


def __getattr__(name: str) -> Any:
    """`serving.app:app` cho uvicorn, dựng lười khi được truy cập."""
    if name == "app":
        return create_app()
    raise AttributeError(name)
