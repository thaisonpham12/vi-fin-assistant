"""Tạo nhãn đánh giá 4 trường từ MC-OCR, gắn vào ảnh ReceiptVQA và split của nó.

Cách dùng (PowerShell):
    uv run python scripts/build_mcocr_eval.py
    uv run python scripts/build_mcocr_eval.py --config configs/mcocr_eval.yaml

Đầu vào: CSV nhãn đọc thẳng từ zip MC-OCR + kết quả trùng ảnh (find_overlap.py).
Chỉ giữ ảnh MC-OCR có nhãn và trùng ảnh ReceiptVQA. Nhiều ảnh MC-OCR cùng trỏ một ảnh
ReceiptVQA: nhãn giống nhau thì gộp, khác nhau thì giữ bản đầu và gắn cờ `conflict`.
Mẫu có cờ bị loại khỏi test-clean.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.label_quality import check_receipt  # noqa: E402
from vision.mcocr import convert_row  # noqa: E402
from vision.schema import MCOCR_FIELDS  # noqa: E402


def load_overlap(path: Path) -> dict[str, tuple[str, str]]:
    """Tên file ảnh MC-OCR -> (ảnh ReceiptVQA, split), chỉ các cặp trùng."""
    out = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["is_duplicate"] == "1":
                name = row["mcocr_image"].rsplit("/", 1)[-1]
                out[name] = (row["receiptvqa_image"], row["receiptvqa_split"])
    return out


def main() -> int:
    """Chuyển nhãn, gộp theo ảnh ReceiptVQA, ghi JSONL nhãn + CSV split, in thống kê."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "mcocr_eval.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    with zipfile.ZipFile(ROOT / cfg["mcocr_zip"]) as zf:
        text = zf.read(cfg["mcocr_csv"]).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    overlap = load_overlap(ROOT / cfg["overlap_csv"])

    records: dict[str, dict] = {}
    dropped = 0
    for row in rows:
        if row["img_id"] not in overlap:
            dropped += 1
            continue
        rvqa_image, split = overlap[row["img_id"]]
        label = convert_row(row["anno_texts"], row["anno_labels"])
        fields = label.receipt.model_dump(include=set(MCOCR_FIELDS))
        check = check_receipt(rvqa_image, label.receipt)
        flags = sorted(set(label.flags + check.failures))
        if rvqa_image in records:
            rec = records[rvqa_image]
            rec["mcocr_images"].append(row["img_id"])
            if rec["fields"] != fields:
                rec["flags"] = sorted(set(rec["flags"]) | {"conflict"})
            continue
        records[rvqa_image] = {
            "receiptvqa_image": rvqa_image,
            "split": split,
            "mcocr_images": [row["img_id"]],
            "fields": fields,
            "raw": label.raw,
            "flags": flags,
            "image_quality": float(row["anno_image_quality"]),
        }

    labels_out = ROOT / cfg["labels_out"]
    labels_out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records.values(), key=lambda r: (r["split"], r["receiptvqa_image"]))
    with labels_out.open("w", encoding="utf-8") as f:
        for rec in ordered:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    split_out = ROOT / cfg["split_out"]
    split_out.parent.mkdir(parents=True, exist_ok=True)
    with split_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["receiptvqa_image", "split", "mcocr_images", "clean", "flags"])
        for rec in ordered:
            w.writerow(
                [
                    rec["receiptvqa_image"],
                    rec["split"],
                    ";".join(rec["mcocr_images"]),
                    int(not rec["flags"]),
                    ";".join(rec["flags"]),
                ]
            )

    print(f"{len(rows):,} dòng nhãn MC-OCR; bỏ {dropped} ảnh không trùng ReceiptVQA")
    print(f"{len(records):,} ảnh ReceiptVQA có nhãn -> {cfg['labels_out']}, {cfg['split_out']}")
    for split in ("train", "dev", "test"):
        recs = [r for r in ordered if r["split"] == split]
        clean = sum(not r["flags"] for r in recs)
        print(f"  {split:<5}: {len(recs):>4} ảnh, clean {clean:>4}")
        have = Counter(k for r in recs for k, v in r["fields"].items() if v is not None)
        print(f"         có trường: {dict(have)}")
    flags = Counter(f for r in ordered for f in r["flags"])
    print("Cờ:", dict(flags.most_common()))

    digest = hashlib.sha256(split_out.read_bytes()).hexdigest()
    expected = cfg.get("split_sha256")
    if expected and digest != expected:
        print(f"CẢNH BÁO: sha256 file chia {digest} khác config {expected}", file=sys.stderr)
        return 1
    print(f"sha256 file chia: {digest}" + (" (khớp config)" if expected else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
