# agent — LangGraph

Đồ thị: `plan` (router) → `ask_receipt`? → `search_regulations`? → `answer`.

- **Router** (`agent.router`): luật từ khóa, minh bạch, chạy tức thì trên CPU.
  - Câu hỏi có dấu hiệu pháp lý → tra quy định.
  - Nếu câu hỏi pháp lý còn nhắc rõ hóa đơn đang gửi ("hóa đơn này", "tôi đã mua") → hỏi ảnh
    trước, rồi tra quy định.
  - Còn lại: có ảnh → hỏi ảnh; không có ảnh → tra quy định.
- **Tools** (`agent.tools.Tools`): backend được tiêm vào.
  - `ask_receipt` gọi `vision.vqa.ReceiptVQA`.
  - `search_regulations` gọi `rag.HybridRetriever`, lấy top-3 điều.
  - Lỗi tool (ví dụ máy không có GPU) được ghi vào state và nêu trong câu trả lời, không làm sập
    yêu cầu.
- **Trả lời**: có LLM thì tổng hợp, và prompt chỉ cho phép dùng kết quả tool, phải trích tên
  luật. LLM là chính Qwen2-VL-2B (đã gộp LoRA) gọi ở chế độ văn bản, nên một mô hình trên T4 dùng
  cho cả hai việc. Không có GPU thì ghép câu trả lời theo mẫu, kèm đoạn luật liên quan nhất.

## Hội thoại nhiều lượt
- `history` (các lượt hỏi–đáp trước) đi vào state.
- Câu hỏi nối tiếp (mở đầu bằng "còn/vậy/thế/thì/nếu vậy…" hoặc kết thúc bằng "thì sao") được
  ghép sau câu hỏi trước của người dùng (`contextual_query`). Câu ghép này dùng để chọn tool và
  tra luật; VLM vẫn nhận nguyên câu hỏi hiện tại.
- LLM tổng hợp thấy 3 lượt gần nhất.
- Router và metric bên dưới không đổi: câu hỏi không nối tiếp đi qua đúng đường cũ.

## Metric: độ chính xác chọn tool
Giả định người dùng **luôn gửi kèm ảnh hóa đơn**. Đây là trường hợp khó, vì router phải dựa vào
câu hỏi. Câu hỏi ReceiptVQA phải chỉ gọi `ask_receipt`; câu hỏi legal-qa (tập đánh giá RAG) phải
chỉ gọi `search_regulations`. Chạy bằng `uv run python scripts/eval_agent.py --split dev`.

| Router | Split | Câu hỏi hóa đơn | Câu hỏi luật | Trung bình |
|---|---|---|---|---|
| Từ khóa v0 | dev | 99,9 (6.426) | 90,0 (500) | 95,0 |
| Từ khóa v1 (chỉnh trên dev) | dev | 99,9 | 100,0 | 100,0 |
| Từ khóa v1 | **test** | **99,9** (6.500) | **99,0** (2.000) | **99,5** |

- Từ v0 lên v1 (chỉnh trên dev):
  - chỉ gọi cả hai tool khi câu hỏi nhắc rõ hóa đơn đang gửi;
  - thêm danh từ thuộc lĩnh vực luật (tòa án, bảo hiểm, chứng khoán…) vào từ khóa.
- Hạn chế: chưa có tập câu hỏi cần **cả hai** tool do người gán, nên trường hợp này chỉ được
  kiểm bằng unit test. Hai nguồn câu hỏi khác nhau rõ về văn phong, nên số này là cận trên của
  độ chính xác trên câu hỏi thật.
