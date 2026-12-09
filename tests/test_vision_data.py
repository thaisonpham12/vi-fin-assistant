"""Test vision.data trên zip giả lập (ảnh + câu hỏi tự đặt, không dùng dataset)."""

import csv
import io
import pickle
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from vision.data import ImageZip, ReceiptVQADataset, check_integrity, load_samples

FIELDS = ["", "image_id", "question_id", "filename", "question", "answer"]


def _jpeg(color: str, size: tuple[int, int] = (40, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def _csv(rows: list[tuple[int, str, str, str, str]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(FIELDS)
    for i, (image_id, qid, filename, q, a) in enumerate(rows):
        w.writerow([i, image_id, qid, filename, q, a])
    return buf.getvalue()


@pytest.fixture
def zips(tmp_path: Path) -> tuple[Path, Path]:
    """Zip ảnh (4 ảnh .jpg, 1 ảnh không có nhãn) + zip nhãn 3 split."""
    images = tmp_path / "images.zip"
    with zipfile.ZipFile(images, "w") as zf:
        zf.writestr("images/", "")
        for i, color in [
            (90001, "red"),
            (90002, "green"),
            (90003, "blue"),
            (90004, "white"),
            (90009, "black"),
        ]:
            zf.writestr(f"images/{i:08d}.jpg", _jpeg(color))
    ann = tmp_path / "ann.zip"
    splits = {
        "train": [
            (90001, "0", "00090001.jpg", "Câu hỏi A?", "đáp án a"),
            (90001, "0", "00090001.jpg", "Câu hỏi B?", "x<sep>y"),  # question_id trùng
            (90002, "1", "00090002.jpeg", "Câu hỏi C?", " c "),  # đuôi lệch so với zip
        ],
        "dev": [(90003, "0", "00090003.jpg", "Câu hỏi D?", "d")],
        "test": [(90004, "0", "00090004.jpg", "Câu hỏi E?", "e")],
    }
    with zipfile.ZipFile(ann, "w") as zf:
        for split, rows in splits.items():
            zf.writestr(f"ReceiptVQA_annotations/ReceiptVQA_{split}.csv", _csv(rows))
    return ann, images


def test_load_samples_unique_keys_and_strip(zips: tuple[Path, Path]) -> None:
    ann, _ = zips
    samples = load_samples(ann, "train")
    assert [s.key for s in samples] == ["train/0", "train/1", "train/2"]
    assert samples[1].answer == "x<sep>y"  # giữ nguyên nhãn
    assert samples[2].answer == "c"
    with pytest.raises(ValueError):
        load_samples(ann, "val")


def test_image_zip_resolves_by_id_and_loads_rgb(zips: tuple[Path, Path]) -> None:
    _, images = zips
    iz = ImageZip(images)
    assert iz.resolve("00090002.jpeg", 90002) == "images/00090002.jpg"
    assert iz.resolve("00090077.jpg", 90077) is None
    img = iz.load("00090001.jpg", 90001)
    assert img.mode == "RGB" and img.size == (40, 80)
    assert img.getpixel((5, 5))[0] > 200  # đỏ
    with pytest.raises(KeyError):
        iz.load("00090077.jpg", 90077)
    iz.close()


def test_dataset_items_and_transform(zips: tuple[Path, Path]) -> None:
    ann, images = zips
    ds = ReceiptVQADataset(ann, images, "train", transform=lambda im: im.size)
    assert len(ds) == 3
    item = ds[2]
    assert item["image"] == (40, 80)
    assert (item["question"], item["answer"], item["image_id"]) == ("Câu hỏi C?", "c", 90002)
    assert [x["key"] for x in ds] == ["train/0", "train/1", "train/2"]


def test_subset_keeps_all_questions_of_chosen_images(zips: tuple[Path, Path]) -> None:
    ann, images = zips
    ds = ReceiptVQADataset(ann, images, "train", limit_images=1, seed=0)
    ids = ds.image_ids()
    assert len(ids) == 1
    full = ReceiptVQADataset(ann, images, "train")
    assert len(ds) == sum(s.image_id == ids[0] for s in full.samples)
    same = ReceiptVQADataset(ann, images, "train", limit_images=1, seed=0)
    assert same.image_ids() == ids  # cố định theo seed


def test_dataset_is_picklable_for_workers(zips: tuple[Path, Path]) -> None:
    ann, images = zips
    ds = ReceiptVQADataset(ann, images, "dev")
    _ = ds[0]  # mở handle zip
    clone = pickle.loads(pickle.dumps(ds))
    assert clone[0]["answer"] == "d"


def test_from_config(zips: tuple[Path, Path]) -> None:
    ann, images = zips
    cfg = {"annotations_zip": str(ann), "images_zip": str(images), "images_prefix": "images/"}
    assert len(ReceiptVQADataset.from_config(cfg, "test")) == 1


def test_check_integrity(zips: tuple[Path, Path]) -> None:
    ann, images = zips
    rep = check_integrity(ann, images)
    assert rep.n_samples == {"train": 3, "dev": 1, "test": 1}
    assert rep.n_images == {"train": 2, "dev": 1, "test": 1}
    assert rep.resolved_by_id == ["00090002.jpeg"]
    assert rep.missing == []
    assert rep.unlabeled == ["00090009.jpg"]
    assert rep.overlapping_images == 0
    assert rep.ok
