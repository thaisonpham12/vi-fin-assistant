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
| Model | ANLS (RVQA test) | EM (RVQA test) | Field F1 full | Field F1 clean | Latency (s/câu) |
|---|---|---|---|---|---|
| Zero-shot | | | | | |
| LoRA | | | | | |
| LiGT (bài báo IJDAR 2025) | | | — | — | — |

## Ablation
| Thay đổi | ANLS | Field F1 | Ghi chú |
|---|---|---|---|
| + đa tác vụ (train thêm nhãn MC-OCR) | | | |
