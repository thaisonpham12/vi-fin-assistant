# vision — Receipt extraction

Dữ liệu: `Tuan1704/vietnam_receipt_combined` (đã lọc, xem README gốc). Mô hình: VLM + LoRA (train trên T4).
Module chỉ làm trích xuất trường; câu hỏi về hóa đơn do agent trả lời trên JSON trích xuất.

**Đầu ra:** schema chuẩn `vision.schema.Receipt` (cửa hàng, địa chỉ, SĐT, ngày, giờ, số hóa đơn,
danh sách mặt hàng, tổng trước giảm, giảm giá, tổng, tiền khách đưa, tiền trả lại). Nhãn thô được
chuyển về schema này qua `canonicalize()` + [configs/receipt_schema.yaml](../../configs/receipt_schema.yaml).

**Hạn chế dữ liệu:**
- Toàn bộ ảnh đã bị resize về 512×512 grayscale. Hóa đơn vốn dọc và dài nên chữ nhỏ bị nén
  méo, làm giảm trần độ chính xác.
- Nhãn có lỗi OCR (xem [src/eval/README.md](../eval/README.md)).

## Độ phủ ánh xạ khóa
| Phiên bản bảng | % lần xuất hiện khóa được ánh xạ | Số khóa gốc chưa ánh xạ |
|---|---|---|
| v1 (top-70) | | |

## Metric
| Model | Test | Field F1 | ANLS | Exact match (total) | Latency (s/img) |
|---|---|---|---|---|---|
| | full | | | | |
| | clean | | | | |

## Ablation
| Thay đổi | Field F1 | Ghi chú |
|---|---|---|
| | | |
