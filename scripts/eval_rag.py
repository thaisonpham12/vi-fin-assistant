"""Đánh giá retrieval trên tập câu hỏi cố định: BM25 / dense / hybrid, Recall@k + MRR@10.

Cách dùng (PowerShell):
    uv run python scripts/eval_rag.py --split dev
    uv run python scripts/eval_rag.py --split test --allow-test   # chỉ cho báo cáo cuối

Đơn vị đúng là điều luật. Báo cáo cả nhóm câu hỏi ghi "Điều N" (dễ cho BM25) và nhóm không
ghi. Ghi `results/<experiment>/metrics_<split>_<thời điểm>.json` (chỉ số tổng hợp).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.metrics import mrr_at_k, recall_at_k  # noqa: E402
from rag.retriever import HybridRetriever  # noqa: E402

MODES = ("bm25", "dense", "hybrid")


def summarize(rows: list[dict[str, Any]], ks: list[int]) -> dict[str, Any]:
    """Trung bình Recall@k (hit: có điều đúng trong top-k) và MRR@10, thang 0–100."""
    n = len(rows) or 1
    out: dict[str, Any] = {"n": len(rows)}
    for k in ks:
        out[f"recall@{k}"] = 100 * sum(r["hit"][k] for r in rows) / n
    out["mrr@10"] = 100 * sum(r["mrr"] for r in rows) / n
    return out


def main() -> int:
    """Chạy ba mode trên một split, in bảng, ghi JSON tổng hợp."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "rag.yaml")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--rrf-k", type=int)
    args = p.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("test chỉ chạy cho báo cáo cuối: thêm --allow-test nếu đúng ý định")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rcfg, icfg = cfg["retrieval"], cfg["index"]
    ks = rcfg["ks"]

    with (ROOT / cfg["eval_set"]["out"]).open(encoding="utf-8") as f:
        questions = [q for q in map(json.loads, f) if q["split"] == args.split]
    t0 = time.perf_counter()
    retriever = HybridRetriever.from_dir(
        ROOT / icfg["dir"],
        embed_model=icfg["embed_model"],
        rrf_k=args.rrf_k or rcfg["rrf_k"],
        candidates=rcfg["candidates"],
    )
    print(f"nạp index {time.perf_counter() - t0:.0f}s: {len(retriever.chunks)} đoạn")
    qvecs = None
    if retriever.dense is not None and set(args.modes) & {"dense", "hybrid"}:
        t0 = time.perf_counter()
        qvecs = retriever.dense.encode([q["question"] for q in questions])
        print(f"embedding {len(questions)} câu hỏi: {time.perf_counter() - t0:.0f}s")

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    result: dict[str, Any] = {
        "experiment": cfg["experiment"],
        "date_utc": stamp,
        "split": args.split,
        "n_questions": len(questions),
        "n_chunks": len(retriever.chunks),
        "embed_model": icfg["embed_model"],
        "rrf_k": retriever.rrf_k,
        "candidates": retriever.candidates,
        "chunk_max_chars": cfg["chunk"]["max_chars"],
        "modes": {},
    }
    for mode in args.modes:
        if mode != "bm25" and qvecs is None:
            print(f"bỏ qua {mode}: chưa có embeddings.npy")
            continue
        t0 = time.perf_counter()
        rows = []
        for qi, q in enumerate(questions):
            vec = qvecs[qi] if qvecs is not None else None
            arts = retriever.rank_articles(retriever.rank_chunks(q["question"], mode, vec))
            rows.append(
                {
                    "hit": {k: recall_at_k(arts, q["relevant"], k) > 0 for k in ks},
                    "mrr": mrr_at_k(arts, q["relevant"], 10),
                    "cites": q["cites_article_no"],
                    "type": q["question_type"],
                }
            )
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups["cites_article_no" if r["cites"] else "no_article_no"].append(r)
            groups[f"type:{r['type']}"].append(r)
        result["modes"][mode] = {
            "all": summarize(rows, ks),
            **{g: summarize(v, ks) for g, v in sorted(groups.items()) if len(v) >= 20},
            "sec_per_query": (time.perf_counter() - t0) / max(1, len(rows)),
        }
        a = result["modes"][mode]
        print(
            f"{mode:<7} "
            + "  ".join(f"R@{k}={a['all'][f'recall@{k}']:.1f}" for k in ks)
            + f"  MRR@10={a['all']['mrr@10']:.1f}"
            + f"  | không ghi 'Điều N': R@5={a['no_article_no']['recall@5']:.1f}"
        )

    out_dir = ROOT / cfg["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"metrics_{args.split}_{stamp}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
