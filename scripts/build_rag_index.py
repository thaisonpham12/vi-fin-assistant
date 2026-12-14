"""Dựng index RAG: tập câu hỏi đánh giá cố định, chia đoạn corpus, embedding bge-m3.

Cách dùng (PowerShell; chạy CPU được, GPU nhanh hơn nhiều):
    uv run python scripts/build_rag_index.py              # cả embedding (tiếp tục nếu bị ngắt)
    uv run python scripts/build_rag_index.py --no-embed   # chỉ tập đánh giá + chunks

Đầu ra (data/processed/, không commit): legal_qa_eval_v1.jsonl, rag_index_v1/chunks.jsonl,
rag_index_v1/embeddings.npy. Embedding tính theo khối 1024 đoạn, lưu từng khối để chạy tiếp.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.corpus import build_eval_set, chunk_articles, load_articles  # noqa: E402
from rag.retriever import encode, load_encoder  # noqa: E402

BLOCK = 1024


def main() -> int:
    """Sinh tập đánh giá (kiểm sha256), chunks.jsonl, rồi embedding theo khối."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "rag.yaml")
    p.add_argument("--no-embed", action="store_true")
    p.add_argument("--device", help="cpu / cuda (mặc định: tự chọn)")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    from datasets import load_from_disk

    rows = load_from_disk(str(ROOT / cfg["dataset_dir"]))["train"]

    ev = cfg["eval_set"]
    questions = build_eval_set(rows, ev["n_dev"], ev["n_test"], cfg["seed"])
    out = ROOT / ev["out"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for q in questions:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"tập đánh giá: {len(questions)} câu -> {ev['out']}  sha256={digest}")
    if ev.get("sha256") and ev["sha256"] != digest:
        print(f"CẢNH BÁO: sha256 khác config ({ev['sha256']})", file=sys.stderr)
        return 1

    articles = load_articles(rows)
    chunks = chunk_articles(articles, cfg["chunk"]["max_chars"])
    idx_dir = ROOT / cfg["index"]["dir"]
    idx_dir.mkdir(parents=True, exist_ok=True)
    with (idx_dir / "chunks.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    print(f"{len(articles)} điều -> {len(chunks)} đoạn -> {idx_dir / 'chunks.jsonl'}")
    icfg = cfg["index"]
    chunk_digest = hashlib.sha256((idx_dir / "chunks.jsonl").read_bytes()).hexdigest()
    if icfg.get("chunks_sha256") and icfg["chunks_sha256"] != chunk_digest:
        print(f"CẢNH BÁO: sha256 chunks {chunk_digest} khác config", file=sys.stderr)
        return 1
    print(
        f"sha256 chunks: {chunk_digest}" + (" (khớp config)" if icfg.get("chunks_sha256") else "")
    )
    if args.no_embed:
        return 0

    model = load_encoder(icfg["embed_model"], args.device, icfg["max_seq_length"])
    if str(model.device).startswith("cuda"):
        model.half()  # T4: fp16 nhanh gấp nhiều lần; vector vẫn lưu float32
    parts_dir = idx_dir / "parts"
    parts_dir.mkdir(exist_ok=True)
    texts = [c.text for c in chunks]
    t0 = time.perf_counter()
    n_blocks = (len(texts) + BLOCK - 1) // BLOCK
    for b in range(n_blocks):
        part = parts_dir / f"{b:04d}.npy"
        if part.exists():
            continue
        emb = encode(model, texts[b * BLOCK : (b + 1) * BLOCK], icfg["batch_size"])
        np.save(part, emb)
        el = time.perf_counter() - t0
        print(f"  khối {b + 1}/{n_blocks}  {el / 60:.1f} phút", flush=True)
    emb = np.concatenate([np.load(parts_dir / f"{b:04d}.npy") for b in range(n_blocks)])
    assert emb.shape[0] == len(chunks)
    np.save(idx_dir / "embeddings.npy", emb)
    print(f"embedding {emb.shape} -> {idx_dir / 'embeddings.npy'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
