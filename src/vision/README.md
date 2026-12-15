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

## Baseline zero-shot trên Kaggle
`scripts/run_zero_shot.py` + `configs/zero_shot_qwen2vl.yaml`: Qwen2-VL-2B không fine-tune, chạy
trên dev (mặc định 100 ảnh, khoảng 680 câu), quét `max_pixels` để chọn độ phân giải cho LoRA.

1. Upload `rotated_images.zip` và `ReceiptVQA_annotations.zip` lên **Kaggle Dataset ở chế độ
   Private** (license CC BY-NC-SA; không public lại). Kaggle tự giải nén zip, và bộ đọc hỗ trợ
   cả zip lẫn thư mục.
2. Notebook: Accelerator **GPU T4**, Internet bật, Add Input là dataset trên.
3. Các cell:
   ```
   !git clone https://github.com/thaisonpham12/vi-fin-assistant.git
   %cd vi-fin-assistant
   # Kaggle thường đã có transformers đủ mới; chỉ cài khi bản có sẵn < 4.45.
   # Không dùng -U: nó kéo huggingface-hub/pillow lên bản mới, xung đột với gói khác.
   !python -c "import transformers, torch; print(transformers.__version__, torch.__version__)"
   # !pip install -q "transformers>=4.45,<5" accelerate
   # chạy thử 5 ảnh trước
   !python scripts/run_zero_shot.py --data-root /kaggle/input --limit-images 5 --max-pixels 401408
   !python scripts/run_zero_shot.py --data-root /kaggle/input --pred-dir /kaggle/working/preds
   ```
4. Tải về `results/zero_shot_qwen2vl_2b/metrics_dev_*.json` (chỉ số tổng hợp) rồi commit.
   Không tải `preds/` vào repo: file đó chứa câu hỏi và đáp án của dataset.

Kết quả (dev, 100 ảnh ngẫu nhiên seed 42, 647 câu, T4 fp16, batch 4;
`results/zero_shot_qwen2vl_2b/metrics_dev_20261210T101311Z.json`):

| max_pixels | ANLS | F1 | Acc | F1 (vi) | s/câu | VRAM đỉnh |
|---|---|---|---|---|---|---|
| 401.408 (~0,4 MP) | 39,6 | 36,5 | 27,4 | 40,4 | 0,54 | 4,5 GB |
| 1.003.520 (~1,0 MP) | 39,3 | 37,5 | 28,3 | 42,9 | 1,33 | 5,1 GB |
| 2.007.040 (~2,0 MP) | 35,8 | 34,5 | 25,7 | 40,0 | 2,42 | 6,1 GB |

ANLS/F1/Acc theo mode `official`. Với 647 câu, sai số chuẩn của Acc khoảng ±1,8 điểm:
0,4 MP và 1,0 MP coi như ngang nhau, 2,0 MP kém hơn rõ. Zero-shot còn cách xa bài báo
(~78 ANLS), cần fine-tune.

Phân tích lỗi (`scripts/analyze_preds.py`, cùng 647 câu dev):

| max_pixels | ANLS | ANLS sau khi cắt câu | Trả lời dài dòng | Dự đoán chứa đáp án |
|---|---|---|---|---|
| ~0,4 MP | 39,6 | 50,6 | 31% | 52% |
| ~1,0 MP | 39,3 | **54,5** | 39% | **59%** |
| ~2,0 MP | 35,8 | 53,2 | 45% | 58% |

- Lỗi lớn nhất là định dạng: mô hình trả lời cả câu ("… là X.") dù prompt yêu cầu chỉ ghi đáp
  án. Cắt về phần sau "là"/":" tăng 11–17 ANLS. Ảnh càng to, mô hình càng dài dòng; đó là lý do
  2,0 MP có điểm thô thấp nhất.
- Bỏ yếu tố định dạng thì 1,0 MP đọc đúng nhiều nhất (59% dự đoán chứa đáp án, so với 52% ở
  0,4 MP). Vì vậy chọn 1,0 MP cho LoRA.
- Khoảng 41% câu sai nội dung (không chứa đáp án): đọc sai số, nhầm trường (tiền nhận / tiền
  thối / giảm giá), câu hỏi suy luận vị trí ("mặt hàng đầu tiên"). Fine-tune nhắm vào phần này.
- Quy tắc cắt câu được thử trên chính 100 ảnh dev này nên số sau khi cắt hơi lạc quan.

Lưu ý:
- fp16 trên T4: nếu `empty_predictions` cao hoặc ra ký tự rác, chạy lại với `--dtype float32`.
- Gặp OOM ở `max_pixels` lớn thì giảm `--batch-size`.
- Script từ chối `--split test` nếu không có `--allow-test`; test chỉ chạy cho báo cáo cuối.

## Fine-tune LoRA trên Kaggle
`scripts/train_lora.py` + `configs/vision_lora.yaml`: Qwen2-VL-2B fp16 đóng băng, LoRA r=16 trên
q/k/v/o của LLM (vision encoder giữ nguyên), ảnh 1 MP, chỉ split train.

- Các câu hỏi cùng một ảnh được gộp thành một hội thoại nhiều lượt (tối đa 8 câu, ~1.650
  token). Mỗi ảnh chỉ mã hóa một lần, nên 51.886 câu hỏi còn khoảng 8.000 mẫu, tức ~500 bước tối
  ưu mỗi epoch (batch 1 × grad_accum 16).
- Loss chỉ tính trên câu trả lời + token kết thúc lượt, để mô hình học trả lời ngắn và dừng
  đúng chỗ (lỗi chính của zero-shot).
- Lưu `last/` mỗi 50 bước và tự dừng sau 11 giờ (Kaggle cắt phiên ở 12 giờ). Chạy lại cùng
  lệnh sẽ tiếp tục từ `last/`.

Các cell (sau cell clone/pull):
```
!python -c "import peft; print(peft.__version__)" || pip install -q peft
# torchao có sẵn trên Kaggle quá cũ làm peft báo lỗi khi gắn LoRA; dự án không dùng torchao
!pip uninstall -y -q torchao
# chạy thử: 60 ảnh, 3 bước (~vài phút) để kiểm tra bộ nhớ và tốc độ
!python scripts/train_lora.py --data-root /kaggle/input --limit-images 60 --max-steps 3 --output-dir /kaggle/working/lora_smoke
# chạy thật: dùng Save Version -> Save & Run All
!python scripts/train_lora.py --data-root /kaggle/input --output-dir /kaggle/working/vision_lora_v1
# đánh giá adapter trên đúng 100 ảnh dev như baseline
!python scripts/run_zero_shot.py --data-root /kaggle/input --adapter /kaggle/working/vision_lora_v1/final --pred-dir /kaggle/working/preds
!cat results/vision_lora_v1/*.json
```
- Dòng log `bước N/… s/bước còn ~Xh` cho biết thời gian còn lại.
- Nếu bị cắt phiên trước khi xong: thêm Output của version cũ làm Input, chép
  `vision_lora_v1/last` vào `/kaggle/working/vision_lora_v1/`, rồi chạy lại lệnh train.
- OOM: giảm `max_turns` (vd 4) hoặc bật `load_in_4bit` trong config.

## Phiên đánh giá cuối trên Kaggle (khoảng 3 giờ GPU)
Cấu hình chạy test được **chốt trước khi xem kết quả LoRA trên dev**, để test không bị dùng
để chọn: adapter `final/`, 1 MP, prompt mặc định, không hậu xử lý câu trả lời. Zero-shot chạy
cùng 1 MP để so sánh cùng điều kiện. Câu hỏi trường (`FIELD_QUESTIONS`) giữ nguyên, không chỉnh
trên dev (bản tối thiểu).

Chuẩn bị:
- Accelerator **GPU T4 x2** (đánh giá tự chia ảnh cho mọi GPU), Internet bật.
- Input:
  - dataset ReceiptVQA (Private);
  - Output của notebook đã train xong (có `vision_lora_v1/final`);
  - một Kaggle Dataset **Private** chứa `data/processed/mcocr_fields_v1.jsonl` (nhãn MC-OCR, chỉ
    cho nghiên cứu: không đặt Public).

```
!git clone https://github.com/thaisonpham12/vi-fin-assistant.git 2>/dev/null; cd vi-fin-assistant && git pull
%cd /kaggle/working/vi-fin-assistant
!pip uninstall -y -q torchao
!pip install -q faiss-cpu
import glob; ADAPTER = glob.glob("/kaggle/input/**/vision_lora_v1/final", recursive=True)[0]; print(ADAPTER)
# 1. LoRA trên 100 ảnh dev (so với zero-shot cùng 100 ảnh)
!python scripts/run_zero_shot.py --data-root /kaggle/input --adapter $ADAPTER --batch-size 16 --pred-dir /kaggle/working/preds
# 2. Test ReceiptVQA, cả 950 ảnh (~6.500 câu): zero-shot 1 MP và LoRA, mỗi lệnh ~1 giờ trên T4 x2
!python scripts/run_zero_shot.py --data-root /kaggle/input --split test --allow-test --limit-images 0 --max-pixels 1003520 --batch-size 16 --pred-dir /kaggle/working/preds
!python scripts/run_zero_shot.py --data-root /kaggle/input --adapter $ADAPTER --split test --allow-test --limit-images 0 --batch-size 16 --pred-dir /kaggle/working/preds
# 3. Field F1 trên nhãn MC-OCR (dev + test, full + clean)
!python scripts/run_field_eval.py --data-root /kaggle/input --labels /kaggle/input --splits dev test --allow-test --pred-dir /kaggle/working/preds
!python scripts/run_field_eval.py --data-root /kaggle/input --labels /kaggle/input --adapter $ADAPTER --splits dev test --allow-test --pred-dir /kaggle/working/preds
# 4. RAG: embedding bge-m3 trên GPU (~10 phút), đánh giá dev + test
!python scripts/download_data.py --only legal_qa
!python scripts/build_rag_index.py --device cuda
!python scripts/eval_rag.py --split dev
!python scripts/eval_rag.py --split test --allow-test
# 5. Độ trễ agent đầy đủ (VLM + LoRA + RAG + LLM tổng hợp)
!python scripts/bench_agent.py --data-root /kaggle/input --adapter $ADAPTER --n 30
# 6. Gom file cần tải
!cd /kaggle/working && zip -qr results.zip vi-fin-assistant/results && cp vi-fin-assistant/data/processed/rag_index_v1/embeddings.npy .
```
Tải về:
- `results.zip`: giải nén đè vào repo. Chỉ chứa số tổng hợp, được commit.
- `embeddings.npy` → `data/processed/rag_index_v1/`, để chạy RAG hybrid trên máy.
- `preds/` → `data/processed/preds/`. Chứa nội dung dataset nên không commit.

## Ablation
| Thay đổi | ANLS | Field F1 | Ghi chú |
|---|---|---|---|
| + đa tác vụ (train thêm nhãn MC-OCR) | | | |
