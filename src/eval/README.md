# eval — Evaluation harness

Gom metric cho các module; kết quả ghi ra `results/` theo config trong `configs/`.

| Module | Metric | Nguồn |
|---|---|---|
| vision | Field F1, ANLS, EM trên `MCOCR_FIELDS` | `eval.metrics` |
| rag | Recall@k, MRR, RAGAS | `eval.metrics.recall_at_k`, ragas |
| agent | QA accuracy theo loại câu hỏi | `eval.receipt_qa` |

## Chính sách nhãn
1. **Không sửa tay nhãn.**
2. **Chuẩn hóa trước khi so khớp** (`eval.label_quality`, `vision.textnorm`): Unicode NFC, dấu thanh,
   khoảng trắng, chữ hoa/thường, tiền (`125,000` -> 125000), ngày -> ISO, giờ -> HH:MM.
3. **Kiểm tra tự động** (`label_quality.check_receipt`): giá trị tiền/ngày/giờ phải parse được; các luật số học
   (mặt hàng, tiền thừa) chỉ chạy khi nhãn có đủ trường.
4. **Hai tập test:** `test-full` và `test-clean` (chỉ mẫu qua kiểm tra).
5. **Metric chịu nhiễu cho trường text:** ANLS / CER bên cạnh exact match; trường số dùng exact match sau chuẩn hóa.

## VQA eval — ReceiptVQA (chính)
Split test: 950 ảnh, 6.500 câu hỏi do người gán; đáp án là chuỗi trích từ hóa đơn.
Metric: ANLS và exact match sau chuẩn hóa. Dev (6.426 câu) dùng chỉnh prompt; train chưa dùng.

| Hệ thống | ANLS | EM |
|---|---|---|
| VLM trả lời trực tiếp | | |
| VLM trích xuất -> agent | | |

## VQA phụ — sinh từ nhãn MC-OCR (split test)
Nhãn MC-OCR chỉ có 4 trường nên câu hỏi chủ yếu là tra cứu; đáp án tính bằng code.

| Hệ thống | Lookup | RAG | Tổng |
|---|---|---|---|
| VLM trả lời trực tiếp | | | |
| VLM trích xuất -> agent | | | |

## Trùng ảnh giữa dataset (`eval.dedup`, `scripts/find_overlap.py`)
dHash 256 bit, so 4 hướng xoay; ngưỡng trùng ≤ 15 bit (phân bố có khoảng trống 16–31,
đã xem ảnh các cặp sát ngưỡng). Kết quả: `data/processed/overlap_mcocr_receiptvqa.csv` (không commit).
