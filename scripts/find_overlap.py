"""Tìm ảnh MC-OCR có trong ReceiptVQA bằng dHash (xử lý cả ảnh bị xoay).

Cách dùng (PowerShell):
    uv run python scripts/find_overlap.py
    uv run python scripts/find_overlap.py --config configs/overlap.yaml

Đọc ảnh ReceiptVQA thẳng từ zip (không giải nén). Ghi mỗi ảnh MC-OCR kèm ảnh ReceiptVQA
gần nhất (khoảng cách, góc xoay, split) ra CSV và in phân bố khoảng cách để chốt ngưỡng.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.dedup import dhash, dhash_rotations, find_matches  # noqa: E402

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def receiptvqa_splits(annotations_zip: Path) -> dict[str, str]:
    """filename -> split (train/dev/test) từ các CSV nhãn."""
    out: dict[str, str] = {}
    with zipfile.ZipFile(annotations_zip) as zf:
        for split in ("train", "dev", "test"):
            raw = zf.read(f"ReceiptVQA_annotations/ReceiptVQA_{split}.csv").decode("utf-8-sig")
            for row in csv.DictReader(io.StringIO(raw)):
                out[row["filename"]] = split
    return out


def hash_receiptvqa(images_zip: Path, prefix: str, hash_size: int) -> dict[str, int]:
    """dHash từng ảnh trong zip, khóa là tên file."""
    out: dict[str, int] = {}
    with zipfile.ZipFile(images_zip) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(IMAGE_EXTS)]
        for i, name in enumerate(names, 1):
            with zf.open(name) as f:
                out[name.removeprefix(prefix)] = dhash(Image.open(f), hash_size)
            if i % 1000 == 0:
                print(f"  ReceiptVQA: {i:,}/{len(names):,}")
    return out


def hash_mcocr(mcocr_zip: Path, prefixes: list[str], hash_size: int) -> dict[str, list[int]]:
    """dHash 4 hướng xoay cho mọi ảnh MC-OCR (đọc từ zip); khóa là đường dẫn trong zip."""
    out: dict[str, list[int]] = {}
    with zipfile.ZipFile(mcocr_zip) as zf:
        for name in sorted(zf.namelist()):
            if name.startswith(tuple(prefixes)) and name.lower().endswith(IMAGE_EXTS):
                with zf.open(name) as f:
                    out[name] = list(dhash_rotations(Image.open(f), hash_size))
    return out


def load_hashes(cfg: dict) -> tuple[dict[str, list[int]], dict[str, int]]:
    """Tính hash hoặc đọc từ cache (cache gắn với hash_size và nguồn MC-OCR)."""
    cache = ROOT / cfg["cache"]
    hs = cfg["hash_size"]
    source = cfg["mcocr"]["zip"]
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("hash_size") == hs and data.get("mcocr_source") == source:
            print(f"Đọc hash từ cache {cache.relative_to(ROOT)}")
            return data["mcocr"], data["receiptvqa"]
    print("Hash ảnh MC-OCR (đọc từ zip) ...")
    mcocr = hash_mcocr(ROOT / source, cfg["mcocr"]["image_prefixes"], hs)
    print(f"  {len(mcocr):,} ảnh")
    print("Hash ảnh ReceiptVQA (đọc từ zip) ...")
    rv = cfg["receiptvqa"]
    rvqa = hash_receiptvqa(ROOT / rv["images_zip"], rv["images_prefix"], hs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(
        json.dumps({"hash_size": hs, "mcocr_source": source, "mcocr": mcocr, "receiptvqa": rvqa}),
        encoding="utf-8",
    )
    return mcocr, rvqa


def main() -> int:
    """Chạy toàn bộ: hash, so khớp, ghi CSV, in thống kê."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "overlap.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    mcocr, rvqa = load_hashes(cfg)
    splits = receiptvqa_splits(ROOT / cfg["receiptvqa"]["annotations_zip"])
    matches = find_matches(
        {k: tuple(v) for k, v in mcocr.items()}, rvqa.items(), cfg["max_distance"]
    )

    out = ROOT / cfg["output"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "mcocr_image",
                "receiptvqa_image",
                "receiptvqa_split",
                "distance",
                "rotation",
                "is_duplicate",
            ]
        )
        for m in sorted(matches, key=lambda m: m.distance):
            dup = int(m.distance <= cfg["duplicate_threshold"])
            w.writerow([m.query, m.target, splits.get(m.target, ""), m.distance, m.rotation, dup])

    rel = out.relative_to(ROOT)
    print(f"\nGhi {len(matches):,} cặp gần nhất (<= {cfg['max_distance']}) vào {rel}")
    bins = Counter(min(m.distance // 4 * 4, 40) for m in matches)
    print("Phân bố khoảng cách (bit, nhóm 4):")
    for b in sorted(bins):
        print(f"  {b:>3}-{b + 3:<3} {bins[b]:>5} {'#' * min(bins[b] // 5, 60)}")

    dups = [m for m in matches if m.distance <= cfg["duplicate_threshold"]]
    print(f"\nTrùng (<= {cfg['duplicate_threshold']} bit): {len(dups):,}/{len(mcocr):,} ảnh MC-OCR")
    by = Counter(
        ("train" if "train_images" in m.query else "val", splits.get(m.target, "?")) for m in dups
    )
    for (src, split), n in sorted(by.items()):
        print(f"  MC-OCR {src:<5} -> ReceiptVQA {split:<5}: {n:>5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
