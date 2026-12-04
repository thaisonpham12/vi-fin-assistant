# eval — Evaluation harness

Gom metric cho các module; kết quả ghi ra `results/` theo config trong `configs/`.

| Module | Metric | Nguồn |
|---|---|---|
| vision | Field F1, ANLS, EM | `eval.metrics` |
| rag | Recall@k, MRR, RAGAS | `eval.metrics.recall_at_k`, ragas |
| agent | QA accuracy theo loại câu hỏi | `eval.receipt_qa` |

## Nhãn receipt có lỗi OCR — chính sách
1. **Không sửa tay nhãn.**
2. **Chuẩn hóa trước khi so khớp:** Unicode NFC, khoảng trắng, chữ hoa/thường, tiền (`43.800` → 43800), ngày → ISO.
3. **Kiểm tra nhất quán tự động** (`label_quality.check_receipt`): đơn giá × SL = thành tiền, tổng mặt hàng = tổng tiền,
   tiền khách trả − tổng = tiền trả lại, ngày/giờ hợp lệ.
4. **Hai tập test:** `test-full` (toàn bộ) và `test-clean` (chỉ mẫu qua kiểm tra). Train giữ nguyên mẫu nhiễu.
5. **Metric chịu nhiễu cho trường text:** ANLS / CER bên cạnh exact match; trường số dùng exact match sau chuẩn hóa.
6. **Audit mẫu:** xem tay ~100 hóa đơn ngẫu nhiên, đo tỉ lệ lỗi theo từng trường. Chỉ đo, không sửa.

## Tỉ lệ nhiễu nhãn (audit)
| Trường | Mẫu audit | Tỉ lệ lỗi | Loại lỗi chính |
|---|---|---|---|
| | | | |

## VQA eval (sinh từ nhãn, split test)
| Hệ thống | Lookup | Arithmetic | Comparison | RAG | Tổng |
|---|---|---|---|---|---|
| VLM trả lời trực tiếp | | | | | |
| VLM trích xuất → agent | | | | | |
