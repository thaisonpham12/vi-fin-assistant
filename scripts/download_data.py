"""Tải các dataset chính từ Hugging Face về data/ và in thống kê.

Cách dùng (PowerShell):
    uv run python scripts/download_data.py
    uv run python scripts/download_data.py --only legal_qa
    uv run python scripts/download_data.py --config configs/data.yaml

Dataset gated/private cần HF_TOKEN trong .env. Nếu không truy cập được,
script báo lỗi và bỏ qua dataset đó — không thay bằng nguồn khác.
Config có thể khai báo `filter` (tên trong FILTERS) và `rename` cho từng dataset.
"""

from __future__ import annotations

import argparse
import ast
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
MAX_FIELD_CHARS = 300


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


def print_stats(name: str, ds: Any) -> None:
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


def is_vi_receipt(raw: str) -> bool:
    """True nếu nhãn là dict khóa tiếng Việt (vd. 'Tên cửa hàng'), không phải dạng {xml, json}."""
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return False
    return isinstance(parsed, dict) and "xml" not in parsed and "json" not in parsed


FILTERS: dict[str, tuple[str, Callable[[str], bool]]] = {
    "vi_receipt": ("combined_data", is_vi_receipt),
}


def postprocess(name: str, ds: Any, spec: dict[str, Any]) -> Any:
    """Áp dụng `filter` và `rename` khai báo trong config (nếu có)."""
    if filter_name := spec.get("filter"):
        column, fn = FILTERS[filter_name]
        before = {s: d.num_rows for s, d in ds.items()}
        # input_columns: chỉ đọc cột nhãn, không decode ảnh -> nhanh
        ds = ds.filter(fn, input_columns=column)
        for s, d in ds.items():
            print(f"[{name}] filter={filter_name} split={s}: {before[s]:,} -> {d.num_rows:,}")
    if rename := spec.get("rename"):
        ds = ds.rename_columns(rename)
    return ds


def download(name: str, spec: dict[str, Any], out_dir: Path, token: str | None) -> bool:
    """Tải một dataset và lưu bằng `save_to_disk`. Trả về False nếu thất bại."""
    from datasets import DatasetDict, load_dataset

    hf_id = spec["hf_id"]
    target = out_dir / name
    print(f"\n[{name}] Tải {hf_id} ...")
    try:
        ds = load_dataset(hf_id, spec.get("config"), split=spec.get("split"), token=token)
    except Exception as exc:  # noqa: BLE001 - báo mọi lỗi truy cập/mạng cho người dùng
        print(f"[{name}] LỖI: không tải được {hf_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
        if spec.get("gated") and not token:
            print(
                f"[{name}] Gợi ý: đặt HF_TOKEN trong .env và chấp nhận điều khoản dataset.",
                file=sys.stderr,
            )
        return False

    if not isinstance(ds, DatasetDict):
        ds = DatasetDict({spec.get("split") or "train": ds})
    ds = postprocess(name, ds, spec)
    ds.save_to_disk(str(target))
    print(f"[{name}] Đã lưu vào {target}")
    print_stats(name, ds)
    return True


def main() -> int:
    """Đọc config, tải từng dataset, trả exit code 1 nếu có dataset lỗi."""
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
