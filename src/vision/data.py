"""Đọc ReceiptVQA: nhãn từ ReceiptVQA_annotations.zip, ảnh đọc thẳng từ rotated_images.zip.

Không phụ thuộc torch: `ReceiptVQADataset` là Sequence (len + getitem) nên dùng được trực
tiếp với torch.utils.data.DataLoader. Mỗi process tự mở ZipFile riêng (an toàn khi
num_workers > 0).

Đặc điểm dữ liệu đã kiểm tra (2026-12-09):
- `question_id` có trùng trong cùng split -> khóa mẫu là "<split>/<số dòng>".
- 7 dòng ở train ghi đuôi .jpeg/.png trong khi zip chỉ có .jpg -> tra theo số hiệu ảnh.
- Đáp án nhiều phần nối bằng "<sep>" (vài chỗ gõ sai, giữ nguyên — không sửa nhãn).
"""

from __future__ import annotations

import csv
import io
import os
import random
import zipfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

__all__ = [
    "SPLITS",
    "ImageZip",
    "IntegrityReport",
    "ReceiptVQADataset",
    "VQASample",
    "check_integrity",
    "fit_pixels",
    "load_samples",
    "locate_receiptvqa",
]

SPLITS = ("train", "dev", "test")
DEFAULT_CSV_PREFIX = "ReceiptVQA_annotations/ReceiptVQA_"
DEFAULT_IMAGE_PREFIX = "images/"


@dataclass(frozen=True)
class VQASample:
    """Một câu hỏi về một ảnh hóa đơn."""

    key: str  # "<split>/<số dòng>" — duy nhất
    split: str
    image_id: int
    filename: str  # tên như trong file nhãn
    question_id: str
    question: str
    answer: str


def _read_split_csv(annotations: Path, split: str, csv_prefix: str) -> str:
    """Nội dung CSV của một split, từ zip nhãn hoặc thư mục đã giải nén (vd Kaggle)."""
    if annotations.is_dir():
        name = f"{Path(csv_prefix).name}{split}.csv"
        found = sorted(annotations.rglob(name))
        if not found:
            raise FileNotFoundError(f"Không thấy {name} trong {annotations}")
        return found[0].read_text(encoding="utf-8-sig")
    with zipfile.ZipFile(annotations) as zf:
        return zf.read(f"{csv_prefix}{split}.csv").decode("utf-8-sig")


def load_samples(
    annotations: str | Path, split: str, csv_prefix: str = DEFAULT_CSV_PREFIX
) -> list[VQASample]:
    """Đọc toàn bộ câu hỏi của một split (từ zip nhãn hoặc thư mục đã giải nén)."""
    if split not in SPLITS:
        raise ValueError(f"split phải thuộc {SPLITS}, nhận '{split}'")
    raw = _read_split_csv(Path(annotations), split, csv_prefix)
    return [
        VQASample(
            key=f"{split}/{i}",
            split=split,
            image_id=int(row["image_id"]),
            filename=row["filename"].strip(),
            question_id=row["question_id"],
            question=row["question"].strip(),
            answer=row["answer"].strip(),
        )
        for i, row in enumerate(csv.DictReader(io.StringIO(raw)))
    ]


IMAGE_EXTS = (".jpg", ".jpeg", ".png")


class ImageZip:
    """Đọc ảnh theo yêu cầu từ zip hoặc từ thư mục đã giải nén (Kaggle tự giải nén zip).

    Zip: mở ZipFile lười, mỗi process một handle. Thư mục: tìm ảnh đệ quy, bỏ qua `prefix`.
    """

    def __init__(self, path: str | Path, prefix: str = DEFAULT_IMAGE_PREFIX) -> None:
        """`prefix`: thư mục chứa ảnh bên trong zip (không dùng khi `path` là thư mục)."""
        self.path = Path(path)
        self.prefix = prefix
        self._zf: zipfile.ZipFile | None = None
        self._pid: int | None = None
        self._names: dict[str, str] | None = None  # tên file -> entry zip hoặc đường dẫn
        self._by_stem: dict[str, str] | None = None  # số hiệu ảnh -> tên file

    def _index(self) -> None:
        if self._names is not None and (self.path.is_dir() or self._pid == os.getpid()):
            return
        if self.path.is_dir():
            files = [p for p in self.path.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
            self._names = {p.name: str(p) for p in files}
        else:
            self._zf = zipfile.ZipFile(self.path)
            self._pid = os.getpid()
            self._names = {
                n.removeprefix(self.prefix): n
                for n in self._zf.namelist()
                if n.startswith(self.prefix) and n.lower().endswith(IMAGE_EXTS)
            }
        self._by_stem = {n.rsplit(".", 1)[0].lstrip("0"): n for n in self._names}

    def resolve(self, filename: str, image_id: int | None = None) -> str | None:
        """Tên file ảnh trong kho: khớp tên trước, không có thì khớp theo số hiệu."""
        self._index()
        assert self._names is not None and self._by_stem is not None
        if filename in self._names:
            return filename
        stem = str(image_id) if image_id is not None else filename.rsplit(".", 1)[0]
        return self._by_stem.get(stem.lstrip("0"))

    def names(self) -> list[str]:
        """Tên file mọi ảnh trong kho."""
        self._index()
        assert self._names is not None
        return list(self._names)

    def load(self, filename: str, image_id: int | None = None) -> Image.Image:
        """Mở ảnh RGB (đã áp EXIF orientation nếu có); thiếu ảnh -> KeyError."""
        name = self.resolve(filename, image_id)
        if name is None:
            raise KeyError(f"Không có ảnh '{filename}' trong {self.path.name}")
        assert self._names is not None
        locator = self._names[name]
        if self._zf is None:
            img = Image.open(locator)
            img.load()
        else:
            with self._zf.open(locator) as f:
                img = Image.open(f)
                img.load()
        return ImageOps.exif_transpose(img).convert("RGB")

    def close(self) -> None:
        """Đóng handle zip (nếu đang mở)."""
        if self._zf is not None:
            self._zf.close()
        self._zf = self._pid = self._names = self._by_stem = None

    def __getstate__(self) -> dict[str, Any]:
        # không pickle handle zip: worker DataLoader tự mở lại
        return {"path": self.path, "prefix": self.prefix}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(state["path"], state["prefix"])  # type: ignore[misc]


def _subset_by_image(samples: list[VQASample], limit_images: int, seed: int) -> list[VQASample]:
    """Giữ mọi câu hỏi của `limit_images` ảnh chọn ngẫu nhiên (cố định theo seed)."""
    image_ids = sorted({s.image_id for s in samples})
    keep = set(random.Random(seed).sample(image_ids, min(limit_images, len(image_ids))))
    return [s for s in samples if s.image_id in keep]


@dataclass
class ReceiptVQADataset(Sequence[dict[str, Any]]):
    """Dataset một split ReceiptVQA; phần tử là dict ảnh + câu hỏi + đáp án.

    `limit_images`: lấy tập con theo ảnh (giữ đủ câu hỏi của mỗi ảnh) để chạy thử trên CPU.
    `transform`: hàm nhận PIL.Image, trả ảnh đã xử lý (vd thu nhỏ); None = giữ nguyên.
    """

    annotations_zip: str | Path
    images_zip: str | Path
    split: str
    images_prefix: str = DEFAULT_IMAGE_PREFIX
    csv_prefix: str = DEFAULT_CSV_PREFIX
    limit_images: int | None = None
    seed: int = 0
    transform: Callable[[Image.Image], Any] | None = None
    samples: list[VQASample] = field(init=False)
    images: ImageZip = field(init=False)

    def __post_init__(self) -> None:
        self.samples = load_samples(self.annotations_zip, self.split, self.csv_prefix)
        if self.limit_images is not None:
            self.samples = _subset_by_image(self.samples, self.limit_images, self.seed)
        self.images = ImageZip(self.images_zip, self.images_prefix)

    @classmethod
    def from_config(cls, data_cfg: dict[str, Any], split: str, **kwargs: Any) -> ReceiptVQADataset:
        """Tạo từ mục `data` của configs/vision_lora.yaml."""
        return cls(
            annotations_zip=data_cfg["annotations_zip"],
            images_zip=data_cfg["images_zip"],
            images_prefix=data_cfg.get("images_prefix", DEFAULT_IMAGE_PREFIX),
            split=split,
            **kwargs,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:  # type: ignore[override]
        s = self.samples[idx]
        image = self.images.load(s.filename, s.image_id)
        return {
            "key": s.key,
            "image_id": s.image_id,
            "image": self.transform(image) if self.transform else image,
            "question": s.question,
            "answer": s.answer,
        }

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return (self[i] for i in range(len(self)))

    def image_ids(self) -> list[int]:
        """Các ảnh có trong dataset (đã sắp xếp)."""
        return sorted({s.image_id for s in self.samples})


@dataclass
class IntegrityReport:
    """Kết quả đối chiếu nhãn với zip ảnh."""

    n_samples: dict[str, int]
    n_images: dict[str, int]
    resolved_by_id: list[str]  # tên trong nhãn chỉ khớp được theo số hiệu ảnh
    missing: list[str]  # ảnh trong nhãn không tìm thấy
    unlabeled: list[str]  # ảnh trong zip không có câu hỏi nào
    overlapping_images: int  # ảnh xuất hiện ở hơn một split (phải = 0)

    @property
    def ok(self) -> bool:
        return not self.missing and self.overlapping_images == 0


def check_integrity(
    annotations_zip: str | Path,
    images_zip: str | Path,
    images_prefix: str = DEFAULT_IMAGE_PREFIX,
    csv_prefix: str = DEFAULT_CSV_PREFIX,
) -> IntegrityReport:
    """Đối chiếu mọi split với zip ảnh: thiếu ảnh, khớp theo số hiệu, trùng ảnh giữa split."""
    images = ImageZip(images_zip, images_prefix)
    used: set[str] = set()
    split_images: dict[str, set[int]] = {}
    n_samples, by_id, missing = {}, set(), set()
    for split in SPLITS:
        samples = load_samples(annotations_zip, split, csv_prefix)
        n_samples[split] = len(samples)
        split_images[split] = {s.image_id for s in samples}
        for s in samples:
            name = images.resolve(s.filename, s.image_id)
            if name is None:
                missing.add(s.filename)
                continue
            used.add(name)
            if name != s.filename:
                by_id.add(s.filename)
    all_ids = [i for ids in split_images.values() for i in ids]
    report = IntegrityReport(
        n_samples=n_samples,
        n_images={k: len(v) for k, v in split_images.items()},
        resolved_by_id=sorted(by_id),
        missing=sorted(missing),
        unlabeled=sorted(set(images.names()) - used),
        overlapping_images=len(all_ids) - len(set(all_ids)),
    )
    images.close()
    return report


def locate_receiptvqa(root: str | Path) -> dict[str, str]:
    """Tìm nhãn và ảnh ReceiptVQA dưới `root` (zip hoặc thư mục đã giải nén, vd /kaggle/input).

    Trả dict cùng khóa với mục `data` của config: annotations_zip, images_zip, images_prefix.
    Ưu tiên zip gốc; không có thì dùng thư mục chứa CSV / thư mục có nhiều ảnh nhất.
    """
    root = Path(root)
    if not root.is_dir():
        siblings = sorted(p.name for p in root.parent.iterdir()) if root.parent.is_dir() else []
        raise FileNotFoundError(
            f"{root} không tồn tại. Trong {root.parent} có: {siblings or '(trống)'}"
        )
    ann_zip = next(iter(sorted(root.rglob("ReceiptVQA_annotations.zip"))), None)
    if ann_zip is not None:
        annotations = ann_zip
    else:
        csv_path = next(iter(sorted(root.rglob("ReceiptVQA_dev.csv"))), None)
        if csv_path is None:
            raise FileNotFoundError(f"Không thấy nhãn ReceiptVQA dưới {root}")
        annotations = csv_path.parent
    img_zip = next(iter(sorted(root.rglob("rotated_images.zip"))), None)
    if img_zip is not None:
        images = img_zip
    else:
        counts: dict[Path, int] = {}
        for p in root.rglob("*"):
            if p.suffix.lower() in IMAGE_EXTS:
                counts[p.parent] = counts.get(p.parent, 0) + 1
        if not counts:
            raise FileNotFoundError(f"Không thấy ảnh ReceiptVQA dưới {root}")
        images = max(counts, key=lambda d: counts[d])
    return {
        "annotations_zip": str(annotations),
        "images_zip": str(images),
        "images_prefix": DEFAULT_IMAGE_PREFIX,
    }


def fit_pixels(image: Image.Image, max_pixels: int) -> Image.Image:
    """Thu nhỏ (giữ tỉ lệ) để rộng*cao <= max_pixels; ảnh đã đủ nhỏ thì giữ nguyên."""
    w, h = image.size
    if w * h <= max_pixels:
        return image
    scale = (max_pixels / (w * h)) ** 0.5
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return image.resize(size, Image.Resampling.BICUBIC)
