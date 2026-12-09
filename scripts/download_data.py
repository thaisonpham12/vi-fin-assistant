"""Tải các dataset từ Hugging Face về data/ và in thống kê.

Cách dùng (PowerShell):
    uv run python scripts/download_data.py
    uv run python scripts/download_data.py --only mcocr
    uv run python scripts/download_data.py --config configs/data.yaml

Hai loại nguồn trong configs/data.yaml:
- kind: hf_dataset — `datasets.load_dataset` rồi `save_to_disk`.
- kind: hf_zip     — tải một file zip ở `revision` cố định rồi giải nén.
- kind: manual     — không tự tải (vd Google Drive): kiểm tra file trong
  data/_downloads/<tên>/ khớp sha256, chỉ giải nén file có `extract: true`.
Dataset gated/private cần HF_TOKEN trong .env. Nếu không truy cập được,
script báo lỗi và bỏ qua dataset đó — không thay bằng nguồn khác.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import io
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
MAX_FIELD_CHARS = 300
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def truncate(value: Any) -> Any:
    """Rút gọn giá trị dài để in ví dụ cho dễ đọc; ảnh in dưới dạng mô tả."""
    if hasattr(value, "size") and hasattr(value, "mode"):  # PIL.Image
        return f"<Image {value.size} {value.mode}>"
    if isinstance(value, str) and len(value) > MAX_FIELD_CHARS:
        return value[:MAX_FIELD_CHARS] + f"... (+{len(value) - MAX_FIELD_CHARS} ký tự)"
    if isinstance(value, list):
        shown = [truncate(v) for v in value[:3]]
        return shown + ([f"... (+{len(value) - 3} phần tử)"] if len(value) > 3 else [])
    if isinstance(value, dict):
        return {k: truncate(v) for k, v in value.items()}
    return value


def print_dataset_stats(name: str, ds: Any) -> None:
    """In số mẫu theo split, schema các trường và một ví dụ."""
    print(f"\n=== {name} ===")
    for split, d in ds.items():
        print(f"split={split}: {d.num_rows:,} mẫu")
    first_split = next(iter(ds))
    print("Trường:")
    for field, feature in ds[first_split].features.items():
        print(f"  - {field}: {feature}")
    print("Ví dụ:")
    for field, value in ds[first_split][0].items():
        print(f"  {field}: {truncate(value)}")


def print_folder_stats(name: str, root: Path) -> None:
    """In số ảnh theo thư mục; với mỗi CSV: số dòng, cột và một dòng ví dụ."""
    print(f"\n=== {name} ({root.relative_to(ROOT)}) ===")
    images = Counter(
        str(p.parent.relative_to(root)) for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS
    )
    for folder, count in sorted(images.items()):
        print(f"ảnh: {count:,} trong {folder}")
    for path in sorted(root.rglob("*.csv")):
        rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))))
        print(f"\n{path.relative_to(root)}: {len(rows):,} dòng")
        if rows:
            print("Trường:", list(rows[0].keys()))
            print("Ví dụ:")
            for field, value in rows[0].items():
                print(f"  {field}: {truncate(value)}")


def safe_extract(zip_path: Path, target: Path, patterns: list[str] | None = None) -> None:
    """Giải nén, từ chối entry thoát ra ngoài `target` (zip slip) và symlink.

    `patterns` (glob, vd "*.csv"): chỉ giải nén entry khớp; None = giải nén tất cả.
    """
    target = target.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        members = [
            info
            for info in zf.infolist()
            if patterns is None or any(fnmatch.fnmatch(info.filename, p) for p in patterns)
        ]
        for info in members:
            dest = (target / info.filename).resolve()
            if not dest.is_relative_to(target):
                raise ValueError(f"Entry không an toàn trong zip: {info.filename}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Zip chứa symlink: {info.filename}")
        zf.extractall(target, members=members)


def download_hf_dataset(name: str, spec: dict[str, Any], target: Path, token: str | None) -> None:
    """Tải bằng `datasets.load_dataset` và lưu bằng `save_to_disk`."""
    from datasets import DatasetDict, load_dataset

    ds = load_dataset(
        spec["hf_id"],
        spec.get("config"),
        split=spec.get("split"),
        revision=spec.get("revision"),
        token=token,
    )
    if not isinstance(ds, DatasetDict):
        ds = DatasetDict({spec.get("split") or "train": ds})
    ds.save_to_disk(str(target))
    print(f"[{name}] Đã lưu vào {target}")
    print_dataset_stats(name, ds)


def download_hf_zip(name: str, spec: dict[str, Any], target: Path, token: str | None) -> None:
    """Tải file zip ở revision cố định, giải nén vào `target`, in thống kê."""
    from huggingface_hub import hf_hub_download

    zip_path = Path(
        hf_hub_download(
            spec["hf_id"],
            spec["file"],
            repo_type="dataset",
            revision=spec["revision"],
            local_dir=ROOT / "data" / "_downloads" / name,
            token=token,
        )
    )
    if spec.get("sha256") and (digest := sha256sum(zip_path)) != spec["sha256"]:
        raise ValueError(f"sha256 của {zip_path.name} không khớp: {digest}")
    safe_extract(zip_path, target, spec.get("extract_patterns"))
    root = target / spec["extract_root"] if spec.get("extract_root") else target
    print(f"[{name}] Đã giải nén vào {root}")
    print_folder_stats(name, root)


def sha256sum(path: Path, chunk: int = 1 << 20) -> str:
    """sha256 của file, đọc theo khối để không nạp cả file vào RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify_manual(name: str, spec: dict[str, Any], target: Path, token: str | None) -> None:
    """Dataset tải tay: kiểm tra file có mặt + sha256, giải nén file có `extract: true`."""
    folder = ROOT / "data" / "_downloads" / name
    missing = []
    for fname, meta in spec["files"].items():
        path = folder / fname
        if not path.exists():
            if not meta.get("optional"):
                missing.append(fname)
            print(f"[{name}] {'(tùy chọn) ' if meta.get('optional') else ''}thiếu {fname}")
            continue
        digest = sha256sum(path)
        if digest != meta["sha256"]:
            raise ValueError(f"sha256 của {fname} không khớp: {digest}")
        print(f"[{name}] OK {fname} ({path.stat().st_size / 1e9:.2f} GB, sha256 khớp)")
        if meta.get("extract"):
            safe_extract(path, target)
    if missing:
        raise FileNotFoundError(
            f"Thiếu {', '.join(missing)} trong {folder}. Tải tay từ {spec['source']}"
        )
    print_folder_stats(name, target)


DOWNLOADERS = {
    "hf_dataset": download_hf_dataset,
    "hf_zip": download_hf_zip,
    "manual": verify_manual,
}


def download(name: str, spec: dict[str, Any], out_dir: Path, token: str | None) -> bool:
    """Tải một dataset theo `kind`. Trả về False nếu thất bại."""
    print(f"\n[{name}] Tải {spec.get('hf_id') or spec.get('source')} ...")
    try:
        DOWNLOADERS[spec.get("kind", "hf_dataset")](name, spec, out_dir / name, token)
    except Exception as exc:  # noqa: BLE001 - báo mọi lỗi truy cập/mạng cho người dùng
        print(f"[{name}] LỖI: {type(exc).__name__}: {exc}", file=sys.stderr)
        if spec.get("gated") and not token:
            print(
                f"[{name}] Gợi ý: đặt HF_TOKEN trong .env và chấp nhận điều khoản dataset.",
                file=sys.stderr,
            )
        return False
    return True


def main() -> int:
    """Đọc config, tải từng dataset, trả exit code 1 nếu có dataset lỗi."""
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.yaml")
    parser.add_argument("--only", nargs="*", help="Chỉ tải các dataset có tên này")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    token = os.getenv("HF_TOKEN") or None
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = ROOT / cfg.get("output_dir", "data")
    out_dir.mkdir(parents=True, exist_ok=True)

    failed = []
    for name, spec in cfg["datasets"].items():
        if args.only and name not in args.only:
            continue
        if not download(name, spec, out_dir, token):
            failed.append(name)

    if failed:
        print(f"\nThất bại: {', '.join(failed)}", file=sys.stderr)
        return 1
    print("\nHoàn tất.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
