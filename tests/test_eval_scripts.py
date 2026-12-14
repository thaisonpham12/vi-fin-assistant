"""Test phần CPU của scripts đánh giá: chia ảnh theo GPU, chấm Field F1 full/clean.

Dữ liệu tự đặt (không trích từ dataset).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_field_eval as rfe  # noqa: E402
import run_zero_shot as rzs  # noqa: E402
from vision.data import VQASample  # noqa: E402


class _FakeDS:
    def __init__(self, samples: list[VQASample]) -> None:
        self.samples = samples

    def image_ids(self) -> list[int]:
        return sorted({s.image_id for s in self.samples})


def _sample(i: int, image_id: int) -> VQASample:
    return VQASample(f"dev/{i}", "dev", image_id, f"{image_id}.jpg", str(i), "q?", "a")


def test_shard_splits_by_image_without_overlap() -> None:
    samples = [_sample(i, 90001 + i % 5) for i in range(20)]
    parts = [rzs.shard(_FakeDS(list(samples)), r, 2) for r in range(2)]  # type: ignore[arg-type]
    keys = [s.key for p in parts for s in p.samples]
    assert sorted(keys) == sorted(s.key for s in samples)
    ids = [{s.image_id for s in p.samples} for p in parts]
    assert not ids[0] & ids[1]


def test_score_full_and_clean() -> None:
    gold = {
        "store_name": "Cửa hàng Thử",
        "address": None,
        "date": "2020-01-02",
        "time": "10:30",
        "total": "15000",
    }
    records = [
        {"receiptvqa_image": "90001.jpg", "fields": gold, "flags": []},
        {"receiptvqa_image": "90002.jpg", "fields": gold, "flags": ["multi_total"]},
    ]
    good = {"store_name": "cửa hàng thử", "date": "02/01/2020", "time": "10:30", "total": "15.000"}
    bad = {"store_name": "khác", "date": None, "time": "10:30", "total": "16.000"}
    out = rfe.score(records, [good, bad])
    assert out["clean"]["n_images"] == 1
    assert out["clean"]["f1"] == 1.0
    assert out["full"]["tp"] == 5 and out["full"]["n_gold"] == 8
