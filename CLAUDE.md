# Vietnamese Multimodal Financial Assistant

## Mục tiêu
Project CV cho vị trí AI Engineer Trainee (LLM Agents, NLP & Vision).
Gồm 5 module: vision (receipt extraction), RAG, agent, evaluation, serving.

## Dữ liệu (Hugging Face, không tự gán nhãn)
- Tuan1704/vietnam_receipt_combined: ảnh hóa đơn + extractions (chỉ giữ ~2.034
  dòng khóa tiếng Việt, lọc trong scripts/download_data.py). Thay cho
  5CD-AI/Viet-Receipt-VQA (404 từ 2026-12-04). Bản sao không chính thức:
  không có license/dataset card, không có conversations, nhãn có lỗi OCR.
- thangvip/vietnamese-legal-qa: corpus + QA pairs cho RAG eval
- undertheseanlp/UTS2017_Bank (tùy chọn): intent classification
- Không tự đổi dataset: nguồn nào không truy cập được thì báo và hỏi trước.

### Quy tắc nhãn
- "Không tự gán nhãn" = không gán/sửa nhãn thủ công. Được phép sinh dữ liệu
  tự động từ nhãn có sẵn nếu đáp án suy ra được từ nhãn bằng code.
- Schema receipt: nhãn thô có khóa tự do (~1.679 khóa). Mọi code dùng schema
  chuẩn `vision.schema.Receipt`; nhãn thô đi qua `canonicalize()` với bảng ánh
  xạ configs/receipt_schema.yaml. Chỉ đổi tên trường, không sửa giá trị.
  Mở rộng bảng dựa trên `unmapped_keys()`, khóa mơ hồ ghi vào `ambiguous`.
- VQA receipt: không train VQA trực tiếp. Vision chỉ trích xuất; tập QA eval
  sinh bằng template từ nhãn (src/eval/receipt_qa.py), chỉ trên split test,
  đáp án tính bằng code. LLM chỉ được diễn đạt lại câu hỏi, không sinh đáp án.
- Nhiễu OCR trong nhãn: không sửa tay. Chuẩn hóa + kiểm tra nhất quán tự động
  (src/eval/label_quality.py); mẫu fail bị loại khỏi test-clean, vẫn giữ ở
  train. Báo cáo metric trên cả test-full và test-clean, kèm tỉ lệ nhiễu ước
  lượng từ audit mẫu.

## Tech stack
Python 3.11, uv, PyTorch, transformers, peft, datasets,
sentence-transformers (bge-m3), rank_bm25, faiss-cpu, langgraph,
ragas, vllm, fastapi, pytest.

## Quy ước
- Code trong src/, notebook chỉ để khám phá (notebooks/)
- Mọi thí nghiệm có config YAML trong configs/ và log kết quả ra results/
- Không commit data/, models/, .env
- Type hints + docstring ngắn; chạy `ruff` và `pytest` trước khi commit
- Mỗi module có README riêng ghi metric và bảng ablation

## Compute
Train trên Kaggle/Colab T4 (16GB). Local chỉ chạy code CPU và test nhỏ.

## Môi trường
- Máy local: Windows, PowerShell. Lệnh shell viết cho PowerShell.
- vLLM chỉ chạy trên Linux → module serving chạy trên Kaggle/Colab hoặc WSL2,
  không cài vllm vào môi trường Windows.