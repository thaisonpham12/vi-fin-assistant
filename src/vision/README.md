# vision — Receipt VQA

Mô hình: VLM + LoRA, fine-tune trên **ReceiptVQA** (train 7.600 ảnh / 51.886 câu hỏi), train trên T4.
Agent gọi mô hình như tool hỏi–đáp: `ask_receipt(ảnh, câu hỏi) -> câu trả lời`.

## Dữ liệu
| Tập | Dùng cho | Ảnh | Câu hỏi |
|---|---|---|---|
| ReceiptVQA train | fine-tune LoRA | 7.600 | 51.886 |
| ReceiptVQA dev | chọn checkpoint / prompt | 950 | 6.426 |
| ReceiptVQA test | báo cáo cuối (chạy một lần) | 950 | 6.500 |

Ảnh đọc thẳng từ `rotated_images.zip` (đã xoay thẳng, cùng độ phân giải với ảnh gốc).

**Bộ đọc** (`vision.data.ReceiptVQADataset`): Sequence không phụ thuộc torch, dùng trực tiếp với
`DataLoader` (mỗi worker tự mở zip); `limit_images` lấy tập con theo ảnh để chạy thử trên CPU.
Kiểm tra trên máy: `uv run python scripts/inspect_receiptvqa.py` (chỉ in số liệu tổng hợp).

| Đặc điểm (kiểm tra 2026-12-09) | Xử lý |
|---|---|
| `question_id` trùng trong cùng split (20/18/12) | khóa mẫu `"<split>/<số dòng>"` |
| 7 dòng train ghi đuôi `.jpeg`/`.png`, zip chỉ có `.jpg` | tra ảnh theo số hiệu |
| Đáp án nhiều phần nối bằng `<sep>` (vài chỗ gõ sai) | giữ nguyên, không sửa nhãn |
| Ảnh lớn: trung vị 3,7 MP, tối đa ~15 MP, cao/rộng ~1,8 | `max_pixels` ~1 MP sẽ thu nhỏ ~3,7 lần — kiểm tra chữ nhỏ trên dev |

## Field F1 từ nhãn MC-OCR (chỉ đánh giá)
Nhãn 4 trường MC-OCR gắn vào ảnh ReceiptVQA trùng (`scripts/build_mcocr_eval.py`,
`data/processed/mcocr_eval_v1.csv`, không commit). Mô hình được hỏi lần lượt từng trường, so với nhãn:

| Nhãn MC-OCR | Trường schema | Chuẩn hóa ground truth |
|---|---|---|
| SELLER | `store_name` | nối các dòng |
| ADDRESS | `address` | nối các dòng bằng ", " |
| TIMESTAMP | `date`, `time` | ISO `YYYY-MM-DD`, `HH:MM` |
| TOTAL_COST | `total` | số nguyên VND |

| Split | Ảnh | Clean |
|---|---|---|
| train (để dành cho ablation đa tác vụ) | 862 | 738 |
| dev | 128 | 106 |
| test | 118 | 100 |

Cờ (loại khỏi clean): người gán chỉ gán chữ khóa không gán số tiền, nhiều giá trị mâu thuẫn,
ảnh trùng được gán nhãn khác nhau (`conflict`), số dính chữ do OCR.

## Metric
ReceiptVQA test, mode `official` (so được với bài báo); mode `vi` ghi trong `results/`.

| Model | Đầu vào | ANLS | F1 | Accuracy | Field F1 full | Field F1 clean | Latency (s/câu) |
|---|---|---|---|---|---|---|---|
| Qwen2-VL-2B zero-shot | ảnh | | | | | | |
| Qwen2-VL-2B + LoRA | ảnh | | | | | | |
| LiGT large (bài báo, Table 5) | Google OCR + bố cục | 78,64 | 68,09 | 63,02 | — | — | — |
| ViT5+U base (bài báo, Table 5) | OCR + bố cục + ảnh | 78,98 | 67,89 | 62,46 | — | — | — |
| MATCHED_OCR (giới hạn trên của hướng OCR) | | 76,77 | 76,72 | 76,77 | — | — | — |

Ghi chú: mọi mô hình trong bài báo đọc chữ qua Google OCR; giới hạn trên MATCHED_OCR cho thấy
khoảng 23% đáp án không khớp được với OCR. VLM đọc thẳng ảnh không bị giới hạn này.

## Ablation
| Thay đổi | ANLS | Field F1 | Ghi chú |
|---|---|---|---|
| + đa tác vụ (train thêm nhãn MC-OCR) | | | |
