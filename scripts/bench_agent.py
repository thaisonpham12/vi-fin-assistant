"""Đo độ trễ agent đầy đủ (router + VLM/LoRA + RAG hybrid + LLM tổng hợp) trên GPU.

Cách dùng (Kaggle, sau khi có adapter và index RAG):
    !python scripts/bench_agent.py --data-root /kaggle/input \\
        --adapter /kaggle/working/vision_lora_v1/final --n 30

Câu hỏi lấy từ split dev: n câu ReceiptVQA (mỗi ảnh một câu, kèm ảnh) và n câu legal-qa
(không ảnh). Chỉ ghi số đo thời gian/bộ nhớ ra `results/serving_v1/bench_<thời điểm>.json`,
không ghi câu hỏi hay câu trả lời.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving.app import build_default_agent, run_agent  # noqa: E402
from vision.data import ReceiptVQADataset, locate_receiptvqa  # noqa: E402


def pct(values: list[float], q: float) -> float:
    """Phân vị q (0–100) theo nội suy tuyến tính."""
    v = sorted(values)
    if not v:
        return 0.0
    i = (len(v) - 1) * q / 100
    lo, hi = int(i), min(int(i) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def main() -> int:
    """Chạy tuần tự từng yêu cầu (1 người dùng), ghi p50/p95 theo loại câu hỏi."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import torch

    agent, info = build_default_agent(adapter=args.adapter)
    print(f"backend: {info}")
    if not info["vlm"]:
        raise SystemExit("Cần GPU để đo VLM")

    ds = ReceiptVQADataset.from_config(locate_receiptvqa(args.data_root), "dev")
    first: dict[int, object] = {}
    for s in ds.samples:
        first.setdefault(s.image_id, s)
    rng = random.Random(args.seed)
    receipt = rng.sample(list(first.values()), args.n)
    rag_cfg = yaml.safe_load((ROOT / "configs" / "rag.yaml").read_text(encoding="utf-8"))
    with (ROOT / rag_cfg["eval_set"]["out"]).open(encoding="utf-8") as f:
        legal = [q["question"] for q in map(json.loads, f) if q["split"] == "dev"]
    legal = rng.sample(legal, args.n)

    run_agent(agent, legal[0])  # khởi động (nạp encoder, cấp phát CUDA)
    torch.cuda.reset_peak_memory_stats()
    lat: dict[str, list[float]] = {"receipt": [], "regulation": []}
    tools_ok = {"receipt": 0, "regulation": 0}
    for s in receipt:
        img = ds.images.load(s.filename, s.image_id)
        out = run_agent(agent, s.question, img)
        lat["receipt"].append(out["latency_ms"])
        tools_ok["receipt"] += out["tools"] == ["ask_receipt"]
    for q in legal:
        out = run_agent(agent, q)
        lat["regulation"].append(out["latency_ms"])
        tools_ok["regulation"] += out["tools"] == ["search_regulations"]

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    result = {
        "experiment": "serving_v1",
        "date_utc": stamp,
        "backend": info,
        "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "concurrency": 1,
        "routes": {
            k: {
                "n": len(v),
                "p50_ms": pct(v, 50),
                "p95_ms": pct(v, 95),
                "mean_ms": statistics.fmean(v),
                "route_correct": tools_ok[k],
            }
            for k, v in lat.items()
        },
    }
    for k, r in result["routes"].items():
        print(f"{k:<10} p50={r['p50_ms']:.0f}ms p95={r['p95_ms']:.0f}ms (n={r['n']})")
    out_dir = ROOT / "results" / "serving_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"bench_{stamp}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
