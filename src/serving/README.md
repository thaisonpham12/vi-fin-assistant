# serving — FastAPI

`src/serving/app.py` cung cấp các endpoint:
- `GET /health`: backend nào đang bật (RAG bm25/hybrid, VLM, LLM).
- `POST /chat`: form gồm `question`, và `image` (ảnh hóa đơn, tùy chọn). Trả về câu trả lời,
  tool đã gọi, câu đọc từ hóa đơn, nguồn (tên luật, id điều), lỗi và `latency_ms`.

Cấu hình trong `configs/serving.yaml`:
- Có CUDA: bật VLM (Qwen2-VL-2B + LoRA `models/vision_lora_v1/final`) và dùng chính nó làm LLM
  tổng hợp.
- Không có CUDA: chỉ chạy RAG, câu trả lời ghép theo mẫu.

```powershell
uv sync --extra rag --extra agent --extra serve
uv run uvicorn serving.app:app --app-dir src --port 8000
curl.exe -F "question=Theo luật, người bán có phải xuất hóa đơn khi bán hàng không?" http://localhost:8000/chat
```

## Độ trễ (`scripts/bench_agent.py`, T4, một người dùng, 30 câu mỗi loại)
| Luồng | p50 | p95 | VRAM đỉnh |
|---|---|---|---|
| Câu hỏi hóa đơn (VLM 1 MP + LoRA, rồi LLM tổng hợp) | | | |
| Câu hỏi luật (RAG hybrid + LLM tổng hợp) | | | |

## Chưa làm (ngoài phạm vi bản tối thiểu)
- vLLM (chỉ chạy trên Linux): batching liên tục cho nhiều người dùng đồng thời, đo throughput.
  Hiện mô hình được gọi qua transformers và mỗi lần xử lý một yêu cầu.
