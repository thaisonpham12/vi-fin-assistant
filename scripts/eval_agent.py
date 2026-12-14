"""Độ chính xác chọn tool của router agent (CPU, không cần mô hình).

Giả định người dùng đã gửi ảnh hóa đơn (trường hợp khó: router phải dựa vào câu hỏi):
- câu hỏi ReceiptVQA (split chọn) -> phải gọi đúng [ask_receipt];
- câu hỏi legal-qa (tập đánh giá RAG, cùng split) -> phải gọi [search_regulations].
"exact" = đúng danh sách tool; "covered" = có gọi tool cần thiết (gọi thừa vẫn tính).

    uv run python scripts/eval_agent.py --split dev
    uv run python scripts/eval_agent.py --split test --allow-test
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent.router import RECEIPT, REGULATION, route  # noqa: E402
from vision.data import load_samples  # noqa: E402

ANN_ZIP = ROOT / "data" / "_downloads" / "receiptvqa" / "ReceiptVQA_annotations.zip"


def score(questions: list[str], expected: str) -> dict[str, float]:
    """Tỉ lệ exact / covered cho một nhóm câu hỏi (thang 0–100)."""
    plans = [route(q, has_image=True) for q in questions]
    n = len(plans) or 1
    return {
        "n": len(plans),
        "exact": 100 * sum(p == [expected] for p in plans) / n,
        "covered": 100 * sum(expected in p for p in plans) / n,
    }


def main() -> int:
    """Chấm router trên hai nhóm câu hỏi, ghi results/agent_v1/router_<split>_*.json."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--rag-config", type=Path, default=ROOT / "configs" / "rag.yaml")
    args = p.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("test chỉ chạy cho báo cáo cuối: thêm --allow-test nếu đúng ý định")

    receipt_qs = [s.question for s in load_samples(ANN_ZIP, args.split)]
    rag_cfg = yaml.safe_load(args.rag_config.read_text(encoding="utf-8"))
    with (ROOT / rag_cfg["eval_set"]["out"]).open(encoding="utf-8") as f:
        legal_qs = [q["question"] for q in map(json.loads, f) if q["split"] == args.split]

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    result = {
        "experiment": "agent_v1",
        "date_utc": stamp,
        "split": args.split,
        "router": "keyword (src/agent/router.py)",
        "receipt_questions": score(receipt_qs, RECEIPT),
        "legal_questions": score(legal_qs, REGULATION),
    }
    tot = result["receipt_questions"]["n"] + result["legal_questions"]["n"]
    result["macro_exact"] = (
        result["receipt_questions"]["exact"] + result["legal_questions"]["exact"]
    ) / 2
    result["n_total"] = tot
    for k in ("receipt_questions", "legal_questions"):
        print(f"{k:<18} {result[k]}")
    print(f"macro exact = {result['macro_exact']:.1f}")
    out_dir = ROOT / "results" / "agent_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"router_{args.split}_{stamp}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
