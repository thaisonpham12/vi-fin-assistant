# Vietnamese Multimodal Financial Assistant

Trợ lý tài chính tiếng Việt đa phương thức: đọc ảnh hóa đơn, tra cứu văn bản pháp lý (RAG),
điều phối bằng agent, phục vụ qua API và chatbot Gradio.

## Kiến trúc

```mermaid
flowchart LR
    U[Người dùng] -->|câu hỏi + ảnh hóa đơn| API[serving<br/>FastAPI · chatbot Gradio]
    API --> AG[agent<br/>LangGraph router]
    AG -->|ảnh + câu hỏi| VI[vision<br/>VLM + LoRA<br/>receipt VQA]
    AG -->|truy vấn| RAG[rag<br/>BM25 + bge-m3 + FAISS]
    RAG --> KB[(Corpus pháp lý<br/>vietnamese-legal-qa)]
    VI --> AG
    RAG --> AG
    AG -->|prompt| LLM[LLM tổng hợp<br/>Qwen2-VL chế độ văn bản]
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
  serving/   # FastAPI + chatbot Gradio
configs/     # YAML cho mọi thí nghiệm
scripts/     # download_data.py, ...
notebooks/   # chỉ để khám phá
results/     # log kết quả thí nghiệm
tests/       # smoke test cho từng module
```

## Cài đặt (Windows, PowerShell)

```powershell
uv sync                         # core deps + dev group (pytest, ruff)
uv sync --extra rag --extra agent --extra serve   # RAG + agent + API (CPU)
copy .env.example .env          # điền HF_TOKEN
uv run python scripts/download_data.py
uv run pytest
uv run ruff check .
```

Trên Kaggle/Colab (Linux, GPU): `uv sync --extra vision --extra serve` (`serve` cài vLLM chỉ trên Linux).

## Chatbot

```powershell
uv run python scripts/run_chat.py   # mở http://127.0.0.1:7860
```
Hỏi đáp nhiều lượt: tải ảnh hóa đơn một lần rồi hỏi tiếp, hoặc hỏi về quy định pháp luật; câu
hỏi nối tiếp ("còn … thì sao?") được hiểu theo câu trước. Máy không GPU chỉ tra luật được; chạy
đầy đủ (có đọc hóa đơn) trên Kaggle: xem [src/serving/README.md](src/serving/README.md).

## Dữ liệu

| Dataset | Dùng cho |
|---|---|
| [ReceiptVQA](https://github.com/phong-lt/LiGT_VQA) — 9.500 ảnh hóa đơn, 64.812 cặp hỏi–đáp người gán | vision (train + eval), agent eval |
| [MC-OCR 2021](https://www.rivf2021-mc-ocr.vietnlp.com/) — nhãn người gán 4 trường | chỉ đánh giá Field F1 |
| `thangvip/vietnamese-legal-qa` | rag (corpus + QA eval) |
| `undertheseanlp/UTS2017_Bank` (tùy chọn) | intent classification |

> **Điều khoản MC-OCR 2021.** Dữ liệu của VNDAG chỉ dùng cho mục đích nghiên cứu; người dùng cần ký
> user agreement và gửi tới vndag@vietnlp.com trước khi sử dụng. Repo này không phân phối lại dữ liệu;
> `scripts/download_data.py` tải từ bản sao trên Hugging Face (`tqhuyen/MC_OCR2021`, commit `aa46b7b5d5`).

> **ReceiptVQA** (Le et al., IJDAR 2025, [doi:10.1007/s10032-025-00515-z](https://doi.org/10.1007/s10032-025-00515-z)),
> license CC BY-NC-SA 4.0. Tải tay các zip từ
> [Google Drive](https://drive.google.com/drive/folders/1mWTKRWm0FDmw1I200ixIjFzg3ij7wcy-) vào
> `data/_downloads/receiptvqa/`; `download_data.py` kiểm tra sha256 và giải nén nhãn.
>
> **Trùng ảnh:** 1.528/1.546 ảnh MC-OCR có trong ReceiptVQA (`scripts/find_overlap.py`).
> Nhãn MC-OCR được gắn vào ảnh ReceiptVQA và theo split của nó (`scripts/build_mcocr_eval.py`).

## Kết quả

| Module | Metric | Baseline | Ours |
|---|---|---|---|
| vision | ANLS (ReceiptVQA test, 6.500 câu) | zero-shot Qwen2-VL-2B: | LoRA: |
| vision | Field F1 (MC-OCR, test-clean 100 ảnh) | zero-shot: | LoRA: |
| rag | Recall@5 (legal-qa test, 2.000 câu) | BM25: | Hybrid: |
| rag | MRR@10 | BM25: | Hybrid: |
| agent | Độ chính xác chọn tool (test, kèm ảnh) | | 99,5 (router từ khóa) |
| serving | p50 / p95 độ trễ trên T4 (giây) | | |

Bản hiện tại là **bản tối thiểu**. Chưa làm:
- ablation cần train lại (độ phân giải, rank LoRA, đa tác vụ với nhãn MC-OCR);
- RAGAS cho chất lượng câu trả lời;
- vLLM và đo throughput khi nhiều người dùng đồng thời.

Chi tiết và ablation xem README trong từng module ở `src/`.
