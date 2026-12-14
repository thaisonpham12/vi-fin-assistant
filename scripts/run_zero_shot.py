"""Đánh giá Qwen2-VL trên ReceiptVQA: zero-shot (quét max_pixels) hoặc + LoRA (--adapter).

Cách dùng (notebook Kaggle, sau khi clone repo):
    !python scripts/run_zero_shot.py --data-root /kaggle/input \\
        --pred-dir /kaggle/working/preds
    # chạy thử nhanh:
    !python scripts/run_zero_shot.py --data-root ... --limit-images 5 --max-pixels 401408

Đầu ra:
- `results/<experiment>/metrics_<split>_<thời điểm>.json`: chỉ số tổng hợp (ANLS/F1/Acc,
  mode official + vi), tốc độ, bộ nhớ GPU, phiên bản thư viện — an toàn để commit.
- `--pred-dir` (tùy chọn): dự đoán từng câu hỏi (JSONL). Chứa câu hỏi/đáp án của dataset:
  phải nằm ngoài repo hoặc trong data/; KHÔNG commit.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.metrics import vqa_report  # noqa: E402
from vision.data import ReceiptVQADataset, VQASample, fit_pixels, locate_receiptvqa  # noqa: E402
from vision.vqa import ReceiptVQA  # noqa: E402

DEFAULT_DATA_ROOT = ROOT / "data" / "_downloads" / "receiptvqa"


def parse_args() -> argparse.Namespace:
    """Tham số dòng lệnh; giá trị không truyền thì lấy từ config."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "zero_shot_qwen2vl.yaml")
    p.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="thư mục chứa zip hoặc bản đã giải nén (vd /kaggle/input/...)",
    )
    p.add_argument("--split", choices=["train", "dev", "test"])
    p.add_argument("--limit-images", type=int, help="số ảnh lấy ngẫu nhiên; 0 = cả split")
    p.add_argument("--max-pixels", type=int, nargs="+", help="ghi đè max_pixels_sweep")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-gpus", type=int, help="số GPU dùng song song (mặc định: tất cả)")
    p.add_argument("--dtype", choices=["float16", "float32", "bfloat16"])
    p.add_argument("--pred-dir", type=Path, help="nơi ghi dự đoán từng câu (KHÔNG trong repo)")
    p.add_argument(
        "--adapter",
        type=Path,
        help="thư mục adapter LoRA (từ train_lora.py); lấy prompt/max_pixels/results_dir theo đó",
    )
    p.add_argument(
        "--allow-test", action="store_true", help="bắt buộc khi --split test (chỉ cho báo cáo cuối)"
    )
    return p.parse_args()


def check_pred_dir(pred_dir: Path) -> None:
    """Chặn ghi dự đoán vào chỗ có thể bị commit (trong repo mà ngoài data/)."""
    pred_dir = pred_dir.resolve()
    if pred_dir.is_relative_to(ROOT) and not pred_dir.is_relative_to(ROOT / "data"):
        raise SystemExit(f"--pred-dir {pred_dir} nằm trong repo: dùng data/... hoặc ngoài repo")


def adapter_config(cfg: dict[str, Any], adapter: Path) -> dict[str, Any]:
    """Ghép config đánh giá với train_config.yaml của adapter (prompt, độ phân giải, tên)."""
    tcfg = yaml.safe_load((adapter / "train_config.yaml").read_text(encoding="utf-8"))
    m = tcfg["model"]
    return {
        **cfg,
        "experiment": tcfg["experiment"],
        "results_dir": tcfg["results_dir"],
        "model": {**cfg["model"], "name": m["base"], "prompt": m["prompt"]},
        "min_pixels": m["min_pixels"],
        "max_pixels_sweep": [m["max_pixels"]],
    }


def batches(samples: list[VQASample], size: int) -> Iterator[list[VQASample]]:
    """Chia theo thứ tự (đã sắp theo ảnh) để các câu cùng ảnh nằm gần nhau."""
    for i in range(0, len(samples), size):
        yield samples[i : i + size]


def run_setting(
    model: ReceiptVQA, ds: ReceiptVQADataset, max_pixels: int, batch_size: int
) -> tuple[dict[str, str], dict[str, Any]]:
    """Chạy toàn bộ câu hỏi với một mức max_pixels; trả {key: dự đoán} + thời gian/bộ nhớ."""
    import torch

    samples = sorted(ds.samples, key=lambda s: (s.image_id, s.key))
    preds: dict[str, str] = {}
    cache: dict[int, Any] = {}
    torch.cuda.reset_peak_memory_stats()
    t_load = t_gen = 0.0
    for bi, batch in enumerate(batches(samples, batch_size), 1):
        t0 = time.perf_counter()
        keep = {s.image_id for s in batch}
        cache = {k: v for k, v in cache.items() if k in keep}
        for s in batch:
            if s.image_id not in cache:
                cache[s.image_id] = fit_pixels(ds.images.load(s.filename, s.image_id), max_pixels)
        t1 = time.perf_counter()
        out = model.answer_batch([cache[s.image_id] for s in batch], [s.question for s in batch])
        t_gen += time.perf_counter() - t1
        t_load += t1 - t0
        preds.update((s.key, a) for s, a in zip(batch, out, strict=True))
        if bi % 25 == 0:
            done = min(bi * batch_size, len(samples))
            print(f"    [{model.device}] {done}/{len(samples)} câu", flush=True)
    stats = {
        "t_generate": t_gen,
        "t_image_load": t_load,
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1024**3,
    }
    return preds, stats


def shard(ds: ReceiptVQADataset, rank: int, world: int) -> ReceiptVQADataset:
    """Giữ các ảnh thứ rank, rank+world, ... (chia theo ảnh để mỗi GPU đọc ảnh riêng)."""
    keep = set(ds.image_ids()[rank::world])
    ds.samples = [s for s in ds.samples if s.image_id in keep]
    return ds


def gpu_worker(rank: int, world: int, job: dict[str, Any]) -> dict[int, Any]:
    """Một tiến trình / một GPU: load model trên cuda:rank, chạy phần ảnh của mình."""
    import torch

    torch.cuda.set_device(rank)
    ds = ReceiptVQADataset.from_config(
        job["data_cfg"], job["split"], limit_images=job["limit"], seed=job["seed"]
    )
    ds = shard(ds, rank, world)
    model = ReceiptVQA(**job["model_kwargs"], device=f"cuda:{rank}")
    t0 = time.perf_counter()
    model.load()
    print(f"  [cuda:{rank}] load model {time.perf_counter() - t0:.0f}s, {len(ds)} câu", flush=True)
    return {mp: run_setting(model, ds, mp, job["batch_size"]) for mp in job["sweep"]}


def run_all_gpus(job: dict[str, Any], world: int) -> list[dict[int, Any]]:
    """Chạy gpu_worker trên `world` GPU (spawn mỗi GPU một tiến trình); 1 GPU thì chạy tại chỗ."""
    if world == 1:
        return [gpu_worker(0, 1, job)]
    import torch.multiprocessing as tmp

    with tmp.get_context("spawn").Pool(world) as pool:
        return pool.starmap(gpu_worker, [(r, world, job) for r in range(world)])


def main() -> int:
    """Load model một lần, chạy từng mức max_pixels, ghi chỉ số tổng hợp ra results/."""
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.adapter:
        cfg = adapter_config(cfg, args.adapter)
    split = args.split or cfg["data"]["split"]
    if split == "test" and not args.allow_test:
        raise SystemExit("test chỉ chạy cho báo cáo cuối: thêm --allow-test nếu đúng ý định")
    limit = args.limit_images if args.limit_images is not None else cfg["data"]["limit_images"]
    limit = limit or None
    sweep = args.max_pixels or cfg["max_pixels_sweep"]
    batch_size = args.batch_size or cfg["batch_size"]
    dtype = args.dtype or cfg["model"]["dtype"]
    if args.pred_dir:
        check_pred_dir(args.pred_dir)

    import torch
    import transformers

    if not torch.cuda.is_available():
        raise SystemExit("Cần GPU (chạy trên Kaggle/Colab)")
    world = min(args.num_gpus or torch.cuda.device_count(), torch.cuda.device_count())

    data_cfg = locate_receiptvqa(args.data_root)
    ds = ReceiptVQADataset.from_config(data_cfg, split, limit_images=limit, seed=cfg["seed"])
    golds = [s.answer for s in ds.samples]
    print(
        f"split={split} ảnh={len(ds.image_ids())} câu hỏi={len(ds)} max_pixels={sweep} "
        f"GPU={world} batch={batch_size}"
    )

    job = {
        "data_cfg": data_cfg,
        "split": split,
        "limit": limit,
        "seed": cfg["seed"],
        "sweep": sweep,
        "batch_size": batch_size,
        "model_kwargs": {
            "model_name": cfg["model"]["name"],
            "dtype": dtype,
            "min_pixels": cfg["min_pixels"],
            # processor không thu nhỏ thêm; fit_pixels quyết định kích thước
            "max_pixels": max(sweep),
            "max_new_tokens": cfg["model"]["max_new_tokens"],
            "prompt": cfg["model"]["prompt"],
            "adapter_path": str(args.adapter) if args.adapter else None,
        },
    }
    t_start = time.perf_counter()
    parts = run_all_gpus(job, world)
    wall = time.perf_counter() - t_start
    print(f"xong trên {world} GPU sau {wall / 60:.1f} phút")

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    runs = []
    n = max(1, len(ds))
    for mp in sweep:
        merged: dict[str, str] = {}
        for part in parts:
            merged.update(part[mp][0])
        preds = [merged[s.key] for s in ds.samples]
        stats = {
            # thời gian GPU cộng dồn các tiến trình / số câu (so được giữa 1 và nhiều GPU)
            "sec_per_question_generate": sum(p[mp][1]["t_generate"] for p in parts) / n,
            "sec_per_question_image_load": sum(p[mp][1]["t_image_load"] for p in parts) / n,
            "peak_gpu_mem_gb": max(p[mp][1]["peak_gpu_mem_gb"] for p in parts),
            "empty_predictions": sum(not p for p in preds),
        }
        report = vqa_report(preds, golds)
        print(f"== max_pixels={mp}")
        print(f"  official: {report['official']}")
        print(f"  vi:       {report['vi']}")
        print(f"  {stats}")
        runs.append({"max_pixels": mp, "metrics": report, **stats})
        if args.pred_dir:
            args.pred_dir.mkdir(parents=True, exist_ok=True)
            path = args.pred_dir / f"{cfg['experiment']}_{split}_{mp}_{stamp}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for s, p in zip(ds.samples, preds, strict=True):
                    row = {"key": s.key, "question": s.question, "answer": s.answer, "pred": p}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  dự đoán -> {path}")

    out_dir = ROOT / cfg["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "experiment": cfg["experiment"],
        "date_utc": stamp,
        "split": split,
        "n_images": len(ds.image_ids()),
        "n_questions": len(ds),
        "limit_images": limit,
        "seed": cfg["seed"],
        "model": {**cfg["model"], "dtype": dtype},
        "adapter": str(args.adapter) if args.adapter else None,
        "min_pixels": cfg["min_pixels"],
        "batch_size": batch_size,
        "num_gpus": world,
        "wall_minutes": wall / 60,
        "env": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
        },
        "runs": runs,
    }
    out = out_dir / f"metrics_{split}_{stamp}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"chỉ số tổng hợp -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
