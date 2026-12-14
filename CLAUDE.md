# Vietnamese Multimodal Financial Assistant

## Mục tiêu
Project CV cho vị trí AI Engineer Trainee (LLM Agents, NLP & Vision).
Gồm 5 module: vision (receipt VQA), RAG, agent, evaluation, serving.

## Dữ liệu (không tự gán nhãn)
- ReceiptVQA (UIT, IJDAR 2025, doi 10.1007/s10032-025-00515-z): **dataset train +
  eval chính**. 9.500 ảnh chụp hóa đơn VN + 64.812 cặp hỏi–đáp do người gán, split
  train/dev/test = 7.600/950/950 ảnh. Nguồn: Google Drive công khai từ repo
  phong-lt/LiGT_VQA (tải tay), license CC BY-NC-SA 4.0 (phi thương mại, ghi nguồn,
  chia sẻ cùng license). Zip ở data/_downloads/receiptvqa/ (sha256 trong
  configs/data.yaml); dùng rotated_images.zip, đọc ảnh thẳng từ zip.
- MC-OCR 2021 (RIVF 2021): **chỉ dùng nhãn 4 trường (SELLER, ADDRESS, TIMESTAMP,
  TOTAL_COST) để đánh giá**, không train. Lấy từ bản sao tqhuyen/MC_OCR2021
  (commit aa46b7b5d5); chỉ giải nén CSV nhãn. Chỉ cho nghiên cứu: cần ký user
  agreement gửi vndag@vietnlp.com.
- Trùng ảnh: 1.528/1.546 ảnh MC-OCR có trong ReceiptVQA (scripts/find_overlap.py,
  data/processed/overlap_mcocr_receiptvqa.csv). Nhãn MC-OCR được gắn vào ảnh ReceiptVQA
  tương ứng và theo split ReceiptVQA (data/processed/mcocr_fields_v1.jsonl):
  test (118 ảnh, 100 sạch) đo Field F1, dev chỉnh prompt, train để dành cho ablation đa tác
  vụ (hỏi trước khi dùng). Bỏ ảnh val MC-OCR (không nhãn) và ảnh không trùng.
- Lịch sử: 5CD-AI/Viet-Receipt-VQA (404 từ 2026-12-04); Tuan1704/vietnam_receipt_combined
  đã loại vì ảnh là ảnh render từ nhãn, không phải ảnh chụp hóa đơn.
- thangvip/vietnamese-legal-qa: corpus + QA pairs cho RAG eval
- undertheseanlp/UTS2017_Bank (tùy chọn): intent classification
- Không tự đổi dataset: nguồn nào không truy cập được thì báo và hỏi trước.

### Quy tắc nhãn
- "Không tự gán nhãn" = không gán/sửa nhãn thủ công. Được phép sinh dữ liệu
  tự động từ nhãn có sẵn nếu đáp án suy ra được từ nhãn bằng code.
- Schema receipt: mọi code dùng `vision.schema.Receipt`. Ground truth MC-OCR chỉ
  phủ `MCOCR_FIELDS` (store_name, address, date, time, total); metric vision chỉ
  tính trên các trường này.
- Chia tập: cố định, có version; không tự chia lại. File chia sinh bằng script vào
  data/processed/ (không commit); commit script + config + sha256 của file chia để
  kiểm chứng tái tạo đúng.
- VQA receipt: fine-tune VLM (LoRA) trên split train ReceiptVQA; dev để chọn
  checkpoint/prompt; test chỉ chạy để báo cáo cuối, không dùng để chỉnh gì. Agent
  gọi VLM như tool hỏi–đáp; Field F1 đo bằng cách hỏi từng trường MC-OCR.
  Tập QA sinh bằng template từ nhãn MC-OCR (src/eval/receipt_qa.py) chỉ là phụ:
  chỉ trên split test, đáp án tính bằng code; LLM chỉ được diễn đạt lại câu hỏi,
  không sinh đáp án.
- google_ocr.zip (OCR có sẵn của ReceiptVQA) chứa file .npy: không bao giờ load
  với allow_pickle=True.
- Lỗi trong nhãn: không sửa tay. Chuẩn hóa + kiểm tra tự động
  (src/eval/label_quality.py), gắn cờ để báo cáo metric trên test-full và test-clean.
- Trước khi dùng dataset ảnh: mở xem ảnh thật, không chỉ đọc metadata.

## Tech stack
Python 3.11, uv, PyTorch, transformers, peft, datasets,
sentence-transformers (bge-m3), BM25 (scipy sparse), faiss-cpu, langgraph,
ragas, vllm, fastapi, pytest.

## Quy ước
- Code trong src/, notebook chỉ để khám phá (notebooks/)
- Mọi thí nghiệm có config YAML trong configs/ và log kết quả ra results/
- Không commit data/, models/, .env
- Không đưa nội dung trích từ dataset lên git (MC-OCR chỉ cho nghiên cứu, cấm phân
  phối lại): kể cả tên file ảnh, danh sách split, chuỗi nhãn mẫu trong test/docstring/
  README. Test dùng giá trị tự đặt cùng định dạng. Mọi file suy ra từ dataset ghi vào
  data/processed/. Pre-push hook (scripts/check_no_data_leak.py) chặn tự động:
  bật bằng `git config core.hooksPath .githooks`; không bao giờ dùng --no-verify.
- Type hints + docstring ngắn; chạy `ruff` và `pytest` trước khi commit
- Mỗi module có README riêng ghi metric và bảng ablation

## Compute
Train trên Kaggle/Colab T4 (16GB). Local chỉ chạy code CPU và test nhỏ.

## Môi trường
- Máy local: Windows, PowerShell. Lệnh shell viết cho PowerShell.
- vLLM chỉ chạy trên Linux → module serving chạy trên Kaggle/Colab hoặc WSL2,
  không cài vllm vào môi trường Windows.