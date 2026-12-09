"""Test scripts/check_no_data_leak.py với chuỗi tự đặt (không dùng dataset)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_no_data_leak as leak  # noqa: E402

CFG = {
    "min_len": 12,
    "long_len": 30,
    "blocked_suffixes": [".jpg", ".zip", ".jsonl"],
    "blocked_dirs": ["data/", "models/"],
    "allowlist": ".dataleak-allow",
}


def test_is_sensitive() -> None:
    assert not leak.is_sensitive("Tổng tiền:")  # chữ khóa ngắn
    assert not leak.is_sensitive("TỔNG TIỀN PHẢI THANH TOÁN")  # không số, < 30 ký tự
    assert leak.is_sensitive("01/02/2003 04:05")  # có số
    assert leak.is_sensitive("img_000123456.jpg")
    assert leak.is_sensitive("Một câu hỏi dài về cửa hàng giả định ABC nào đó?")


def test_find_in_text_reports_line() -> None:
    index = leak.build_index(["01/02/2003 04:05", "img_000123456.jpg"])
    text = "dòng 1\nví dụ: 01/02/2003 04:05\nfile img_000123456.jpg"
    assert sorted(leak.find_in_text(text, index)) == [
        (2, "01/02/2003 04:05"),
        (3, "img_000123456.jpg"),
    ]


def test_nfc_and_nfd_match() -> None:
    import unicodedata

    needle = "Cửa hàng giả định số 12345"
    index = leak.build_index([unicodedata.normalize("NFD", needle)])
    assert list(leak.find_in_text(needle, index))


def test_scan_blocks_files_and_respects_allowlist() -> None:
    needle = "01/02/2003 04:05"
    index = leak.build_index([needle])
    files = [
        ("src/a.py", f"x = '{needle}'"),
        ("data/x.csv", "a,b"),
        ("tests/img.JPG", None),
        ("README.md", "sạch"),
    ]
    blocked, leaks = leak.scan(files, [("commit abc", needle)], index, CFG, set())
    assert blocked == ["data/x.csv", "tests/img.JPG"]
    assert [x.where for x in leaks] == ["src/a.py:1", "commit abc"]
    assert all(x.preview == needle[:15] for x in leaks)

    _, leaks = leak.scan(files, [], index, CFG, {leak.digest(needle)})
    assert leaks == []


def test_pushed_commits_ignores_branch_deletion() -> None:
    assert leak.pushed_commits([f"refs/heads/x {leak.ZERO_SHA} refs/heads/x abc"]) == []
