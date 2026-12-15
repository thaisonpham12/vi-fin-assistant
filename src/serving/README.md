# serving — FastAPI và chatbot Gradio

## API
`src/serving/app.py` cung cấp các endpoint:
- `GET /health`: backend nào đang bật (RAG bm25/hybrid, VLM, LLM).
- `POST /chat`: form gồm `question`, và `image` (ảnh hóa đơn, tùy chọn). Trả về câu trả lời,
  tool đã gọi, câu đọc từ hóa đơn, nguồn (tên luật, id điều), lỗi và `latency_ms`.

Cấu hình trong `configs/serving.yaml`:
- Có CUDA: bật VLM (Qwen2-VL-2B + LoRA `models/vision_lora_v1/final`) và dùng chính nó làm LLM
  tổng hợp.
- Không có CUDA: chỉ chạy RAG, câu trả lời ghép theo mẫu.
- `llm.synthesize_receipt_only: false`: câu hỏi chỉ về hóa đơn trả thẳng đáp án VLM, bỏ bước LLM
  tổng hợp cho nhanh. Câu hỏi có tra luật vẫn qua LLM.

```powershell
uv sync --extra rag --extra agent --extra serve
uv run uvicorn serving.app:app --app-dir src --port 8000
curl.exe -F "question=Cửa hàng có bắt buộc phải niêm yết giá hàng hóa không?" http://localhost:8000/chat
```

## Chatbot (`src/serving/chat_ui.py`, Gradio)
- Ảnh hóa đơn tải một lần ở khung bên trái, được dùng cho mọi câu hỏi sau tới khi xóa hoặc đổi
  ảnh.
- Nhớ hội thoại (6 lượt gần nhất, `chat.max_history_turns`):
  - câu hỏi nối tiếp ("còn … thì sao?", "vậy …") được ghép với câu hỏi trước để chọn tool và tra
    luật;
  - LLM tổng hợp thấy 3 lượt gần nhất.
- Hỏi về "hóa đơn này" khi chưa có ảnh: chatbot nhắc tải ảnh thay vì đi tra luật.
- Mỗi câu trả lời kèm nguồn luật, tool đã gọi và thời gian xử lý.
- Một GPU nên xử lý tuần tự từng yêu cầu (`queue(default_concurrency_limit=1)`).

Máy local (không GPU, chỉ tra luật):
```powershell
uv run python scripts/run_chat.py   # http://127.0.0.1:7860
```

Kaggle (GPU T4, Internet bật; Input: Output của notebook train có `vision_lora_v1/final`):
```
!git clone https://github.com/thaisonpham12/vi-fin-assistant.git 2>/dev/null; cd vi-fin-assistant && git pull
%cd /kaggle/working/vi-fin-assistant
!pip uninstall -y -q torchao
!pip install -q faiss-cpu gradio
import glob; ADAPTER = glob.glob("/kaggle/input/**/vision_lora_v1/final", recursive=True)[0]; print(ADAPTER)
!python scripts/download_data.py --only legal_qa
!python scripts/build_rag_index.py --device cuda   # ~10 phút; --no-embed để chỉ dùng BM25
!python scripts/run_chat.py --adapter $ADAPTER --share
```
Ô cuối chạy liên tục và in ra link `https://….gradio.live`. Dừng ô là tắt chatbot.
- **Link công khai:** ai có link cũng dùng được GPU của phiên. Chỉ gửi cho người cần xem.
- **Ảnh demo:** dùng ảnh hóa đơn tự chụp, không dùng ảnh từ dataset (ReceiptVQA là CC BY-NC-SA,
  chỉ phi thương mại).

Giới hạn:
- **Phạm vi corpus luật:** 141 văn bản (ngân hàng, tín dụng, giá, đấu giá, giao thông, …). Chưa
  có luật thuế và nghị định về hóa đơn, nên câu hỏi về thuế/hóa đơn điện tử sẽ truy hồi lạc đề.
- **VLM nhận nguyên câu hỏi hiện tại**, không ghép ngữ cảnh. Mô hình được train trên câu hỏi
  đơn, nên câu nối tiếp về ảnh ("còn ngày mua?") có thể bị trả lời kém hơn câu hỏi đầy đủ.

## Độ trễ (`scripts/bench_agent.py`, T4, một người dùng, 30 câu mỗi loại)
| Luồng | p50 | p95 | VRAM đỉnh |
|---|---|---|---|
| Câu hỏi hóa đơn (VLM 1 MP + LoRA, trả thẳng đáp án) | | | |
| Câu hỏi luật (RAG hybrid + LLM tổng hợp) | | | |

## Chưa làm (ngoài phạm vi bản tối thiểu)
- vLLM (chỉ chạy trên Linux): batching liên tục cho nhiều người dùng đồng thời, đo throughput.
  Hiện mô hình được gọi qua transformers và mỗi lần xử lý một yêu cầu.
- Trả lời dạng stream từng chữ.
