"""Field F1 trên nhãn MC-OCR (5 trường): hỏi VLM từng trường cho mỗi ảnh ReceiptVQA có nhãn.

Cách dùng (notebook Kaggle):
    !python scripts/run_field_eval.py --data-root /kaggle/input --labels /kaggle/input \\
        --splits dev test --allow-test --pred-dir /kaggle/working/preds
    # + LoRA: thêm --adapter /kaggle/working/vision_lora_v1/final

`--labels`: file mcocr_fields_v1.jsonl (scripts/build_mcocr_eval.py) hoặc thư mục chứa nó.
File này chứa nhãn MC-OCR: chỉ để trong data/ hoặc Kaggle Dataset **Private**, không commit.

Đầu ra:
- `results/<experiment>/fields_<thời điểm>.json`: Field P/R/F1 + accuracy/ANLS theo trường,
  cho từng split, trên tập đủ (full) và tập sạch (clean = không có cờ chất lượng nhãn).
- `--pred-dir`: dự đoán từng ảnh (chứa giá trị nhãn) -> ngoài repo hoặc trong data/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval.metrics import field_report  # noqa: E402
from run_zero_shot import adapter_config, check_pred_dir  # noqa: E402
from vision.data import ImageZip, fit_pixels, locate_receiptvqa  # noqa: E402
from vision.schema import MCOCR_FIELDS  # noqa: E402
from vision.vqa import FIELD_QUESTIONS, ReceiptVQA  # noqa: E402

LABELS_NAME = "mcocr_fields_v1.jsonl"


def parse_args() -> argparse.Namespace:
    """Tham số dòng lệnh."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "zero_shot_qwen2vl.yaml")
    p.add_argument("--data-root", type=Path, default=ROOT / "data" / "_downloads" / "receiptvqa")
    p.add_argument("--labels", type=Path, default=ROOT / "data" / "processed" / LABELS_NAME)
    p.add_argument("--splits", nargs="+", default=["dev"], choices=["dev", "test"])
    p.add_argument("--adapter", type=Path)
    p.add_argument("--max-pixels", type=int, default=1003520)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--dtype", choices=["float16", "float32", "bfloat16"])
    p.add_argument("--limit-images", type=int, help="chạy thử: chỉ N ảnh đầu mỗi split")
    p.add_argument("--pred-dir", type=Path)
    p.add_argument("--allow-test", action="store_true", help="bắt buộc khi có split test")
    return p.parse_args()


def find_labels(path: Path) -> Path:
    """File nhãn, hoặc tìm `mcocr_fields_v1.jsonl` đệ quy nếu `path` là thư mục."""
    if path.is_file():
        return path
    found = sorted(path.rglob(LABELS_NAME)) if path.is_dir() else []
    if not found:
        raise SystemExit(f"Không thấy {LABELS_NAME} dưới {path}")
    return found[0]


def load_labels(path: Path, splits: list[str]) -> list[dict[str, Any]]:
    """Các bản ghi nhãn thuộc `splits`, giữ thứ tự file."""
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if r["split"] in splits]


def predict_fields(
    model: ReceiptVQA, images: ImageZip, records: list[dict[str, Any]], max_pixels: int, bs: int
) -> list[dict[str, str | None]]:
    """Hỏi mọi trường MC-OCR cho mỗi ảnh; gộp các câu thành batch `bs` câu."""
    jobs = [(i, f) for i in range(len(records)) for f in MCOCR_FIELDS]
    out: list[dict[str, str | None]] = [{} for _ in records]
    cache: dict[int, Any] = {}
    for start in range(0, len(jobs), bs):
        chunk = jobs[start : start + bs]
        keep = {i for i, _ in chunk}
        cache = {k: v for k, v in cache.items() if k in keep}
        for i in keep - cache.keys():
            cache[i] = fit_pixels(images.load(records[i]["receiptvqa_image"]), max_pixels)
        answers = model.answer_batch(
            [cache[i] for i, _ in chunk], [FIELD_QUESTIONS[f] for _, f in chunk]
        )
        for (i, f), a in zip(chunk, answers, strict=True):
            out[i][f] = a.strip() or None
    return out


def score(records: list[dict[str, Any]], preds: list[dict[str, Any]]) -> dict[str, Any]:
    """Field report trên tập đủ và tập sạch (bản ghi không có cờ)."""
    pairs = [(p, r["fields"]) for p, r in zip(preds, records, strict=True)]
    clean = [pair for pair, r in zip(pairs, records, strict=True) if not r["flags"]]
    return {
        "full": {"n_images": len(pairs), **field_report(pairs).as_dict()},
        "clean": {"n_images": len(clean), **field_report(clean).as_dict()},
    }


def main() -> int:
    """Load model, dự đoán 5 trường cho từng split, ghi chỉ số tổng hợp ra results/."""
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    if "test" in args.splits and not args.allow_test:
        raise SystemExit("test chỉ chạy cho báo cáo cuối: thêm --allow-test nếu đúng ý định")
    if args.pred_dir:
        check_pred_dir(args.pred_dir)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    max_pixels = args.max_pixels
    if args.adapter:
        cfg = adapter_config(cfg, args.adapter)
        max_pixels = cfg["max_pixels_sweep"][0]

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Cần GPU (chạy trên Kaggle/Colab)")
    labels_path = find_labels(args.labels)
    data_cfg = locate_receiptvqa(args.data_root)
    images = ImageZip(data_cfg["images_zip"], data_cfg["images_prefix"])
    model = ReceiptVQA(
        model_name=cfg["model"]["name"],
        adapter_path=args.adapter,
        dtype=args.dtype or cfg["model"]["dtype"],
        min_pixels=cfg["min_pixels"],
        max_pixels=max_pixels,
        max_new_tokens=cfg["model"]["max_new_tokens"],
        prompt=cfg["model"]["prompt"],
    )
    model.load()

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    result: dict[str, Any] = {
        "experiment": cfg["experiment"],
        "date_utc": stamp,
        "labels": labels_path.name,
        "adapter": str(args.adapter) if args.adapter else None,
        "max_pixels": max_pixels,
        "batch_size": args.batch_size,
        "questions": FIELD_QUESTIONS,
        "gpu": torch.cuda.get_device_name(0),
        "splits": {},
    }
    for split in args.splits:
        records = load_labels(labels_path, [split])[: args.limit_images or None]
        t0 = time.perf_counter()
        preds = predict_fields(model, images, records, max_pixels, args.batch_size)
        sec = time.perf_counter() - t0
        result["splits"][split] = {**score(records, preds), "minutes": sec / 60}
        for subset in ("full", "clean"):
            r = result["splits"][split][subset]
            print(f"{split}/{subset}: {r['n_images']} ảnh  F1={100 * r['f1']:.1f}")
            for f, s in r["per_field"].items():
                print(f"    {f:<10} acc={100 * s['accuracy']:.1f} anls={100 * s['anls']:.1f}")
        if args.pred_dir:
            args.pred_dir.mkdir(parents=True, exist_ok=True)
            path = args.pred_dir / f"{cfg['experiment']}_fields_{split}_{stamp}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for r, p in zip(records, preds, strict=True):
                    row = {"image": r["receiptvqa_image"], "gold": r["fields"], "pred": p}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  dự đoán -> {path}")

    out_dir = ROOT / cfg["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"fields_{stamp}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"chỉ số tổng hợp -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
