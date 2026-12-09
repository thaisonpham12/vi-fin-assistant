"""Kiểm tra ReceiptVQA trên máy: đối chiếu nhãn với zip ảnh, thống kê, đo tốc độ đọc ảnh.

Cách dùng (PowerShell):
    uv run python scripts/inspect_receiptvqa.py
    uv run python scripts/inspect_receiptvqa.py --sample-images 50

Chỉ in số liệu tổng hợp (không in câu hỏi/đáp án, không ghi file) để không lộ dữ liệu.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision.data import SPLITS, ReceiptVQADataset, check_integrity  # noqa: E402


def main() -> int:
    """In báo cáo toàn vẹn, thống kê từng split và tốc độ đọc ảnh."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "vision_lora.yaml")
    parser.add_argument("--sample-images", type=int, default=30, help="số ảnh đo tốc độ/kích thước")
    args = parser.parse_args()
    data = yaml.safe_load(args.config.read_text(encoding="utf-8"))["data"]
    data = {k: str(ROOT / v) if k.endswith("_zip") else v for k, v in data.items()}

    rep = check_integrity(data["annotations_zip"], data["images_zip"], data["images_prefix"])
    print("== Toàn vẹn")
    print(f"  câu hỏi: {rep.n_samples}")
    print(f"  ảnh:     {rep.n_images}")
    print(f"  khớp theo số hiệu ảnh: {len(rep.resolved_by_id)}, thiếu: {len(rep.missing)}")
    print(
        f"  ảnh không có nhãn: {len(rep.unlabeled)}, ảnh trùng giữa split: {rep.overlapping_images}"
    )
    print(f"  => {'OK' if rep.ok else 'LỖI'}")

    print("\n== Thống kê theo split")
    for split in SPLITS:
        ds = ReceiptVQADataset.from_config(data, split)
        q_len = [len(s.question) for s in ds.samples]
        a_len = [len(s.answer) for s in ds.samples]
        multi = sum("<sep>" in s.answer.lower() for s in ds.samples)
        per_img = len(ds) / len(ds.image_ids())
        print(
            f"  {split:<5}: {len(ds):>6,} câu hỏi, {per_img:.1f} câu/ảnh, "
            f"câu hỏi TB {statistics.mean(q_len):.0f} ký tự, "
            f"đáp án TB {statistics.mean(a_len):.1f} (max {max(a_len)}), nhiều phần: {multi}"
        )

    print(f"\n== Đọc {args.sample_images} ảnh dev (ngẫu nhiên, seed 0)")
    ds = ReceiptVQADataset.from_config(data, "dev", limit_images=args.sample_images, seed=0)
    sizes, t0 = [], time.perf_counter()
    for image_id in ds.image_ids():
        sample = next(s for s in ds.samples if s.image_id == image_id)
        sizes.append(ds.images.load(sample.filename, sample.image_id).size)
    dt = (time.perf_counter() - t0) / max(len(sizes), 1)
    w, h = zip(*sizes, strict=True)
    mp = [a * b / 1e6 for a, b in sizes]
    print(f"  {dt * 1000:.0f} ms/ảnh; rộng {min(w)}–{max(w)}, cao {min(h)}–{max(h)}")
    print(f"  megapixel trung vị {statistics.median(mp):.2f}, max {max(mp):.2f}")
    print(f"  tỉ lệ cao/rộng trung vị {statistics.median(b / a for a, b in sizes):.2f}")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
