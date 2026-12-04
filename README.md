# Vietnamese Multimodal Financial Assistant

Trợ lý tài chính tiếng Việt đa phương thức: đọc ảnh hóa đơn, tra cứu văn bản pháp lý (RAG),
điều phối bằng agent và phục vụ qua API.

## Kiến trúc

```mermaid
flowchart LR
    U[Người dùng] -->|câu hỏi + ảnh hóa đơn| API[serving<br/>FastAPI]
    API --> AG[agent<br/>LangGraph router]
    AG -->|ảnh| VI[vision<br/>VLM + LoRA<br/>receipt extraction]
    AG -->|truy vấn| RAG[rag<br/>BM25 + bge-m3 + FAISS]
    RAG --> KB[(Corpus pháp lý<br/>vietnamese-legal-qa)]
    VI --> AG
    RAG --> AG
    AG -->|prompt| LLM[LLM<br/>vLLM]
    LLM --> AG
    AG --> API
    EV[eval<br/>Field F1 · Recall@k · RAGAS] -.đánh giá.-> VI
    EV -.đánh giá.-> RAG
    EV -.đánh giá.-> AG
```

## Cấu trúc thư mục

```
src/
  vision/    # receipt extraction
  rag/       # hybrid retrieval
  agent/     # LangGraph orchestration + tools
  eval/      # metric
  serving/   # FastAPI (+ vLLM trên Linux)
configs/     # YAML cho mọi thí nghiệm
scripts/     # download_data.py, ...
notebooks/   # chỉ để khám phá
results/     # log kết quả thí nghiệm
tests/       # smoke test cho từng module
```

## Cài đặt (Windows, PowerShell)

```powershell
uv sync                         # core deps + dev group (pytest, ruff)
uv sync --extra rag --extra agent   # thêm deps theo module cần dùng
copy .env.example .env          # điền HF_TOKEN
uv run python scripts/download_data.py
uv run pytest
uv run ruff check .
```

Trên Kaggle/Colab (Linux, GPU): `uv sync --extra vision --extra serve` (`serve` cài vLLM chỉ trên Linux).

## Dữ liệu

| Dataset | Dùng cho |
|---|---|
| `Tuan1704/vietnam_receipt_combined` (lọc còn hóa đơn khóa tiếng Việt) | vision + VQA eval sinh từ nhãn |
| `thangvip/vietnamese-legal-qa` | rag (corpus + QA eval) |
| `undertheseanlp/UTS2017_Bank` (tùy chọn) | intent classification |

> **Ghi chú nguồn dữ liệu receipt.** Bộ dự định ban đầu `5CD-AI/Viet-Receipt-VQA` không còn truy cập
> được (HTTP 404, 2026-12-04). Bộ thay thế là bản sao không chính thức, **không có license và
> dataset card**, chỉ dùng cho mục đích học tập/nghiên cứu. Nhãn trích xuất có lỗi OCR; xem
> chính sách xử lý trong [src/eval/README.md](src/eval/README.md).

## Kết quả

| Module | Metric | Baseline | Ours |
|---|---|---|---|
| vision | Field F1 | | |
| vision | Exact match (total) | | |
| rag | Recall@5 | | |
| rag | MRR@10 | | |
| rag | Faithfulness (RAGAS) | | |
| agent | Task success | | |
| serving | p95 latency (s) | | |
| serving | Throughput (tok/s) | | |

Chi tiết và ablation xem README trong từng module ở `src/`.
