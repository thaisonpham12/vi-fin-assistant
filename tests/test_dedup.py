"""Test eval.dedup: dHash chịu nén lại/đổi cỡ/xoay, phân biệt ảnh khác nhau."""

import io
import random

from PIL import Image, ImageDraw

from eval.dedup import dhash, dhash_rotations, find_matches, hamming


def _receipt(seed: int) -> Image.Image:
    """Ảnh giả lập hóa đơn: khối xám ngẫu nhiên (theo seed) trên nền sáng."""
    rng = random.Random(seed)
    img = Image.new("RGB", (320, 640), "white")
    draw = ImageDraw.Draw(img)
    for _ in range(60):
        x, y = rng.randrange(0, 280), rng.randrange(0, 600)
        shade = rng.randrange(0, 200)
        draw.rectangle(
            (x, y, x + rng.randrange(20, 120), y + rng.randrange(10, 60)), fill=(shade,) * 3
        )
    return img


def _reencode(img: Image.Image, quality: int = 60) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf)


def test_same_image_survives_jpeg_and_resize() -> None:
    a = _receipt(1)
    b = _reencode(a.resize((150, 300)))
    assert hamming(dhash(a), dhash(b)) <= 10


def test_different_images_are_far() -> None:
    assert hamming(dhash(_receipt(1)), dhash(_receipt(2))) > 40


def test_rotation_is_matched() -> None:
    a = _receipt(3)
    rotated = a.rotate(90, expand=True)
    matches = find_matches({"q": dhash_rotations(a)}, [("t", dhash(rotated))], max_distance=10)
    assert len(matches) == 1
    assert matches[0].rotation == 90


def test_find_matches_respects_threshold() -> None:
    queries = {"q1": dhash_rotations(_receipt(1)), "q2": dhash_rotations(_receipt(5))}
    targets = [("t1", dhash(_reencode(_receipt(1)))), ("t9", dhash(_receipt(9)))]
    matches = find_matches(queries, targets, max_distance=10)
    assert [(m.query, m.target) for m in matches] == [("q1", "t1")]
