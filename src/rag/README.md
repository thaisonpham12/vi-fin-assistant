# rag — Hybrid retrieval trên văn bản luật

Dữ liệu: `thangvip/vietnamese-legal-qa` (revision ghim trong `configs/data.yaml`). Gồm 9.715 điều
luật thuộc 141 luật, và 29.145 câu hỏi do LLM sinh sẵn từ từng điều.

## Cách làm
- **Chia đoạn** (`rag.corpus`): mỗi điều chia theo xuống dòng, gộp tới 1.200 ký tự (khoảng
  300–400 token). Tên luật được gắn ở đầu mỗi đoạn. Kết quả: 9.715 điều thành 25.199 đoạn.
- **Tập đánh giá cố định**: 500 câu dev và 2.000 câu test, lấy ngẫu nhiên với seed 42. sha256
  của file chia và của `chunks.jsonl` ghi trong `configs/rag.yaml`; file sinh ra nằm trong
  `data/processed/` (không commit). Đơn vị tính đúng là **điều luật**: retriever trả đoạn,
  rồi gộp về điều theo đoạn có hạng tốt nhất. Điều có nội dung trùng nhau đều được tính là đúng.
- **BM25** (`rag.retriever.BM25Index`): tách âm tiết (chữ thường, NFC). Trọng số BM25 tính sẵn
  thành ma trận thưa scipy, nên mỗi truy vấn mất khoảng 3 ms trên 25 nghìn đoạn. idf dùng công
  thức kiểu Lucene (luôn dương). Bản đầu dùng `rank_bm25` thì chậm hơn khoảng 200 lần và kém
  hơn trên dev (R@5 84,6), vì idf âm làm mất điểm của các từ phổ biến.
- **Dense**: bge-m3 (cắt ở 512 token), vector chuẩn hóa, FAISS `IndexFlatIP`. Embedding corpus
  tính một lần trên GPU Kaggle (`scripts/build_rag_index.py --device cuda`); trên CPU 4 lõi
  ước tính mất hơn 10 giờ.
- **Hybrid**: Reciprocal Rank Fusion (k = 60) trên top-100 đoạn của mỗi retriever.

```powershell
uv run python scripts/download_data.py --only legal_qa
uv run python scripts/build_rag_index.py --no-embed     # tập đánh giá + chunks (CPU)
uv run python scripts/eval_rag.py --split dev            # có embeddings.npy thì chạy cả 3 mode
```

## Kết quả
Recall@k = tỉ lệ câu hỏi có điều đúng trong top-k.

| Retriever | Split | R@1 | R@5 | R@10 | MRR@10 |
|---|---|---|---|---|---|
| BM25 | dev (500) | 62,8 | 88,4 | 94,2 | 74,1 |
| Dense (bge-m3) | dev | | | | |
| Hybrid (RRF) | dev | | | | |
| BM25 / Dense / Hybrid | test (2.000) | | | | |

Lưu ý:
- 85% câu hỏi ghi thẳng "Điều N" và tên luật, nên đây là benchmark dễ cho BM25. Vì vậy kết quả
  được báo cáo riêng nhóm câu không ghi số điều. Trên dev, BM25 ở nhóm này đạt R@5 = 88,9
  (72 câu).
- Câu hỏi loại "application" (tình huống) khó nhất: BM25 R@5 = 79,2 trên dev.
- Câu hỏi do LLM sinh từ chính điều luật, nên trùng từ nhiều hơn câu hỏi thật của người dùng.
- Chưa đo chất lượng câu trả lời (RAGAS faithfulness). Bản tối thiểu chỉ đo retrieval.
