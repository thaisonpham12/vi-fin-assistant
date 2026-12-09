"""Chuyển nhãn MC-OCR 2021 (anno_texts/anno_labels) sang `Receipt` để làm ground truth.

Nhãn MC-OCR là danh sách dòng chữ OCR, mỗi dòng gắn một nhãn; một trường có thể trải
nhiều dòng và lẫn chữ khóa ("Tổng tiền:"). Quy tắc chuyển (không sửa tay, chỉ code):
- SELLER  -> store_name: nối các dòng bằng khoảng trắng.
- ADDRESS -> address: nối các dòng bằng ", ".
- TIMESTAMP -> date (ISO) và time (HH:MM): ngày/giờ đầu tiên parse được.
- TOTAL_COST -> total: số tiền (chuỗi số nguyên); dòng chỉ có chữ khóa bị bỏ qua, số
  lẫn trong chữ ("Tiền hàng: 27.500") được tách ra.
Trường hợp mơ hồ không đoán: lấy theo luật cố định và gắn cờ để loại khỏi test-clean.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from eval.label_quality import parse_date, parse_time, parse_vnd
from vision.schema import Receipt

__all__ = ["MCOCR_LABELS", "McocrLabel", "convert_row", "split_annotations"]

MCOCR_LABELS = ("SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST")
SEP = "|||"

_COLON_SPACES_RE = re.compile(r"(?<=\d)\s*:\s*(?=\d)")  # "18 : 30 : 45" -> "18:30:45"
_SLASH_SPACES_RE = re.compile(r"(?<=\d)\s*/\s*(?=\d)")  # "25 / 07 / 2021" -> "25/07/2021"
_DATE_IN_TEXT_RE = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}")
# Cụm số dạng tiền trong chữ: có nhóm nghìn ("27.500", "1,234,000.00") hoặc >= 4 chữ số liền;
# không lấy số dính dấu / hoặc : (ngày, giờ)
_MONEY_TOKEN_RE = re.compile(
    r"(?<![\d/:])\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?(?![\d/:])|(?<![\d/:.,])\d{4,}(?![\d/:.,])"
)


@dataclass
class McocrLabel:
    """Kết quả chuyển một dòng nhãn: Receipt chuẩn + dòng gốc theo nhãn + cờ."""

    receipt: Receipt
    raw: dict[str, list[str]]
    flags: list[str] = field(default_factory=list)


def split_annotations(texts: str, labels: str) -> dict[str, list[str]]:
    """Tách chuỗi 'a|||b' thành {nhãn: [dòng, ...]} giữ thứ tự; nhãn lạ giữ nguyên tên."""
    text_list, label_list = texts.split(SEP), labels.split(SEP)
    if len(text_list) != len(label_list):
        raise ValueError(f"Số dòng ({len(text_list)}) khác số nhãn ({len(label_list)})")
    out: dict[str, list[str]] = {}
    for text, label in zip(text_list, label_list, strict=True):
        out.setdefault(label.strip(), []).append(text.strip())
    return out


def _timestamp(lines: list[str]) -> tuple[str | None, str | None, list[str]]:
    """Lấy ngày và giờ từ các dòng TIMESTAMP; cờ nếu có nhiều giá trị khác nhau."""
    dates: list[str] = []
    times: list[str] = []
    for line in lines:
        text = _SLASH_SPACES_RE.sub("/", _COLON_SPACES_RE.sub(":", line))
        if d := parse_date(text):
            dates.append(d)
        # bỏ phần ngày rồi mới tìm giờ, để "07.11.2021 10.05" ra 10:05
        rest = _DATE_IN_TEXT_RE.sub(" ", text).strip(" -,")
        last = rest.split()[-1].strip(" -,") if rest.split() else None
        if t := parse_time(rest) or parse_time(last):
            times.append(t)
    flags = []
    if len(set(dates)) > 1:
        flags.append("multi_date")
    if len(set(times)) > 1:
        flags.append("multi_time")
    if lines and not dates and not times:
        flags.append("unparseable:timestamp")
    return (dates[0] if dates else None), (times[0] if times else None), flags


def _money_values(line: str) -> tuple[list[float], bool]:
    """Số tiền trong một dòng: cả dòng nếu parse được, không thì các cụm số dạng tiền.

    Trả thêm cờ `noisy` khi cụm số dính liền chữ phía trước ("XYZ40,000", "K.205.300").
    """
    if (v := parse_vnd(line)) is not None:
        return [v], False
    values, noisy = [], False
    for m in _MONEY_TOKEN_RE.finditer(line):
        if (v := parse_vnd(m.group())) is not None:
            values.append(v)
            noisy |= m.start() > 0 and not line[m.start() - 1].isspace()
    return values, noisy


def _total(lines: list[str]) -> tuple[str | None, list[str]]:
    """Lấy tổng tiền: các dòng parse được thành số; nhiều giá trị khác nhau -> lấy max + cờ."""
    values: set[float] = set()
    flags = []
    for line in lines:
        found, noisy = _money_values(line)
        values.update(v for v in found if v > 0)
        if noisy and "noisy_total" not in flags:
            flags.append("noisy_total")
    if not values:
        if lines:
            flags.append("unparseable:total")
        return None, flags
    if len(values) > 1:
        flags.append("multi_total")
    best = max(values)
    return (str(int(best)) if best.is_integer() else str(best)), flags


def convert_row(texts: str, labels: str) -> McocrLabel:
    """Chuyển một dòng CSV MC-OCR (anno_texts, anno_labels) sang `McocrLabel`."""
    raw = split_annotations(texts, labels)
    flags = [f"unknown_label:{k or '<empty>'}" for k in raw if k not in MCOCR_LABELS]

    seller = raw.get("SELLER", [])
    address = raw.get("ADDRESS", [])
    date, time, ts_flags = _timestamp(raw.get("TIMESTAMP", []))
    total, total_flags = _total(raw.get("TOTAL_COST", []))
    flags += ts_flags + total_flags

    receipt = Receipt(
        store_name=" ".join(seller) or None,
        address=", ".join(address) or None,
        date=date,
        time=time,
        total=total,
    )
    return McocrLabel(receipt=receipt, raw=raw, flags=flags)
