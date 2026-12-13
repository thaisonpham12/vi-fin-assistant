"""Phân tích lỗi file dự đoán VQA (JSONL từ run_zero_shot.py --pred-dir).

Cách dùng (PowerShell):
    uv run python scripts/analyze_preds.py data/processed/preds/*.jsonl

Chỉ in số liệu tổng hợp theo nhóm câu hỏi (không in câu hỏi/đáp án) để an toàn khi dán
kết quả vào README. Nhóm câu hỏi gán bằng từ khóa: heuristic, chỉ để định hướng.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.metrics import anls, exact_match  # noqa: E402

# Thứ tự quan trọng: nhóm đầu tiên khớp được chọn
CATEGORIES: list[tuple[str, re.Pattern[str]]] = [
    (
        "số lượng",
        re.compile(r"số lượng|bao nhiêu (ly|gói|món|cái|bộ|đôi|kí|mặt hàng)|mấy (ly|gói)"),
    ),
    ("thời gian", re.compile(r"mấy giờ|lúc nào|khi nào|thời gian|ngày|tháng|năm|giờ")),
    ("tiền", re.compile(r"tiền|giá|thanh toán bao nhiêu|giảm|thối|vat|thuế|chiết khấu|phụ thu|nợ")),
    (
        "mã / số / người",
        re.compile(
            r"mã|số hóa đơn|số hoá đơn|số hđ|số tham chiếu|điện thoại|"
            r"hotline|fax|thu ngân|nhân viên|số check|số order|ai"
        ),
    ),
    ("địa chỉ", re.compile(r"địa chỉ|ở đâu|phường|đường|thành phố|tỉnh|chi nhánh")),
    ("tên cửa hàng", re.compile(r"cửa hàng|siêu thị|quán|nhà sách")),
    ("mặt hàng", re.compile(r"mặt hàng|sản phẩm|món")),
]

_LA_RE = re.compile(r"\s(?:là|:)\s+")


def category(question: str) -> str:
    """Nhóm câu hỏi theo từ khóa."""
    q = unicodedata.normalize("NFC", question).lower()
    return next((name for name, pat in CATEGORIES if pat.search(q)), "khác")


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def extract_span(pred: str) -> str:
    """Thử cắt câu trả lời dạng câu đầy đủ ("... là X.") về phần X."""
    parts = _LA_RE.split(pred)
    out = parts[-1] if len(parts) > 1 else pred
    return out.strip().rstrip(".").strip("\"'“” ")


def analyze(path: Path) -> None:
    """In bảng tổng hợp cho một file dự đoán."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in rows:
        pred, gold = r["pred"], r["answer"]
        golds = [g.strip() for g in re.split(r"<sep>", gold, flags=re.IGNORECASE)]
        verbose = len(pred.split()) > len(gold.split()) + 3
        contains = any(_norm(g) and _norm(g) in _norm(pred) for g in golds)
        for key in (category(r["question"]), "TẤT CẢ"):
            s = stats[key]
            s["n"] += 1
            s["anls"] += anls(pred, gold, mode="official")
            s["acc"] += exact_match(pred, gold, mode="official")
            s["anls_span"] += anls(extract_span(pred), gold, mode="official")
            s["verbose"] += verbose
            s["contains"] += contains
            s["verbose_contains"] += verbose and contains
    print(f"\n== {path.name}")
    header = f"{'nhóm':<16}{'n':>5}{'ANLS':>7}{'Acc':>7}{'ANLS cắt':>10}{'dài%':>7}"
    print(header + f"{'chứa đáp án%':>14}{'dài & chứa%':>13}")
    order = [name for name, _ in CATEGORIES] + ["khác", "TẤT CẢ"]
    for key in order:
        s = stats.get(key)
        if not s:
            continue
        n = s["n"]
        print(
            f"{key:<16}{int(n):>5}{100 * s['anls'] / n:>7.1f}{100 * s['acc'] / n:>7.1f}"
            f"{100 * s['anls_span'] / n:>10.1f}{100 * s['verbose'] / n:>7.1f}"
            f"{100 * s['contains'] / n:>14.1f}{100 * s['verbose_contains'] / n:>13.1f}"
        )


def main() -> int:
    """Phân tích từng file truyền vào."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", type=Path, nargs="+")
    for path in parser.parse_args().files:
        analyze(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
