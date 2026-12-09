"""Chặn nội dung dataset lên git: đối chiếu file/commit message với chuỗi trong dataset.

Cách dùng (PowerShell):
    uv run python scripts/check_no_data_leak.py              # quét working tree
    uv run python scripts/check_no_data_leak.py --pre-push   # do .githooks/pre-push gọi
    uv run python scripts/check_no_data_leak.py --allow <sha256>  # duyệt một chuỗi trùng ngẫu nhiên

Bật hook (một lần mỗi máy): git config core.hooksPath .githooks
Không tìm thấy dataset để đối chiếu -> chặn (fail closed). Chỉ in vị trí và vài ký tự đầu
của chuỗi trùng, không in toàn bộ.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import subprocess
import sys
import unicodedata
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
KEY_LEN = 12  # độ dài khóa chỉ mục; phải <= min_len
ZERO_SHA = "0" * 40


@dataclass(frozen=True)
class Leak:
    """Một chỗ trùng: `where` là file:dòng hoặc commit, `digest` là sha256 của chuỗi trùng."""

    where: str
    preview: str
    digest: str


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def digest(text: str) -> str:
    """sha256 của chuỗi (NFC) — dùng cho allowlist, không lưu chữ."""
    return hashlib.sha256(_nfc(text).encode("utf-8")).hexdigest()


def is_sensitive(needle: str, min_len: int = 12, long_len: int = 30) -> bool:
    """Chuỗi đủ đặc trưng để coi là dữ liệu: dài, hoặc vừa đủ dài và có chữ số."""
    if len(needle) < max(min_len, KEY_LEN):
        return False
    return len(needle) >= long_len or any(c.isdigit() for c in needle)


def build_index(needles: Iterable[str]) -> dict[str, set[str]]:
    """Chỉ mục theo KEY_LEN ký tự đầu để quét văn bản trong O(độ dài văn bản)."""
    index: dict[str, set[str]] = {}
    for n in needles:
        n = _nfc(n)
        if len(n) >= KEY_LEN:
            index.setdefault(n[:KEY_LEN], set()).add(n)
    return index


def find_in_text(text: str, index: dict[str, set[str]]) -> Iterator[tuple[int, str]]:
    """Trả (số dòng, chuỗi dataset) cho mọi chuỗi trong chỉ mục xuất hiện trong `text`."""
    text = _nfc(text)
    for i in range(len(text) - KEY_LEN + 1):
        bucket = index.get(text[i : i + KEY_LEN])
        if bucket:
            for n in bucket:
                if text.startswith(n, i):
                    yield text.count("\n", 0, i) + 1, n


# ---------- thu thập chuỗi từ dataset ----------


def _mcocr(spec: dict) -> Iterator[str]:
    with zipfile.ZipFile(ROOT / spec["zip"]) as zf:
        for name in spec["csvs"]:
            for row in csv.DictReader(io.StringIO(zf.read(name).decode("utf-8-sig"))):
                yield row["img_id"]
                yield from (t.strip() for t in row.get("anno_texts", "").split("|||"))


def _receiptvqa(spec: dict) -> Iterator[str]:
    with zipfile.ZipFile(ROOT / spec["zip"]) as zf:
        for split in ("train", "dev", "test"):
            raw = zf.read(f"{spec['csv_prefix']}{split}.csv").decode("utf-8-sig")
            for row in csv.DictReader(io.StringIO(raw)):
                yield from (row["filename"], row["question"].strip(), row["answer"].strip())


def _legal_qa(spec: dict) -> Iterator[str]:
    from datasets import load_from_disk

    ds = load_from_disk(str(ROOT / spec["dir"]))
    for split in ds.values():
        for row in split:
            yield row["doc_name"]
            yield from (line.strip() for line in row["article_content"].splitlines())
            try:  # chuỗi literal của Python; literal_eval không chạy code
                pairs = ast.literal_eval(row["generated_qa_pairs"] or "[]")
            except (ValueError, SyntaxError):
                continue
            for qa in pairs if isinstance(pairs, list) else []:
                if isinstance(qa, dict):
                    yield from (str(qa.get("question", "")), str(qa.get("answer", "")))


SOURCES = {"mcocr": _mcocr, "receiptvqa": _receiptvqa, "legal_qa": _legal_qa}


def collect_needles(cfg: dict) -> set[str]:
    """Mọi chuỗi đặc trưng từ các dataset trong config; thiếu nguồn -> FileNotFoundError."""
    needles: set[str] = set()
    for name, spec in cfg["sources"].items():
        path = ROOT / (spec.get("zip") or spec["dir"])
        if not path.exists():
            raise FileNotFoundError(f"Không có dataset '{name}' để đối chiếu: {path}")
        needles.update(
            n
            for n in SOURCES[name](spec)
            if is_sensitive(n.strip(), cfg["min_len"], cfg["long_len"])
        )
    return needles


# ---------- những gì sẽ lên git ----------


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout


def working_tree_files() -> Iterator[tuple[str, str | None]]:
    """(đường dẫn, nội dung) của file được track hoặc chưa bị ignore; nhị phân -> None."""
    for path in _git("ls-files", "-co", "--exclude-standard").splitlines():
        p = ROOT / path
        if p.is_file():
            try:
                yield path, p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                yield path, None


def commit_files(sha: str) -> Iterator[tuple[str, str | None]]:
    """(đường dẫn, nội dung) của toàn bộ cây file tại commit `sha`."""
    for path in _git("ls-tree", "-r", "--name-only", sha).splitlines():
        raw = subprocess.run(
            ["git", "show", f"{sha}:{path}"], cwd=ROOT, capture_output=True, check=True
        ).stdout
        try:
            yield path, raw.decode("utf-8")
        except UnicodeDecodeError:
            yield path, None


def pushed_commits(stdin_lines: Iterable[str]) -> list[str]:
    """Các commit sắp push, từ stdin của pre-push: '<local ref> <sha> <remote ref> <sha>'."""
    shas: list[str] = []
    for line in stdin_lines:
        parts = line.split()
        if len(parts) != 4 or parts[1] == ZERO_SHA:  # xóa nhánh trên remote: không có gì
            continue
        local, remote = parts[1], parts[3]
        rng = [local, "--not", "--remotes"] if remote == ZERO_SHA else [f"{remote}..{local}"]
        shas += _git("rev-list", *rng).split()
    return shas


# ---------- quét ----------


def scan(
    files: Iterable[tuple[str, str | None]],
    messages: Iterable[tuple[str, str]],
    index: dict[str, set[str]],
    cfg: dict,
    allow: set[str],
) -> tuple[list[str], list[Leak]]:
    """Trả (file bị cấm theo đuôi/thư mục, các chỗ trùng chuỗi dataset)."""
    blocked, leaks = [], []
    skip = {"uv.lock", cfg["allowlist"]}
    for path, text in files:
        low = path.lower()
        if low.endswith(tuple(cfg["blocked_suffixes"])) or low.startswith(
            tuple(cfg["blocked_dirs"])
        ):
            blocked.append(path)
            continue
        if text is None or path in skip:
            continue
        for line, n in find_in_text(text, index):
            if (d := digest(n)) not in allow:
                leaks.append(Leak(f"{path}:{line}", n[:15], d))
    for where, msg in messages:
        for _, n in find_in_text(msg, index):
            if (d := digest(n)) not in allow:
                leaks.append(Leak(where, n[:15], d))
    return blocked, leaks


def load_allow(path: Path) -> set[str]:
    """sha256 trong allowlist (bỏ dòng trống, chú thích sau dấu #)."""
    if not path.exists():
        return set()
    lines = path.read_text(encoding="utf-8").splitlines()
    return {line.split("#")[0].strip() for line in lines if line.split("#")[0].strip()}


def main() -> int:
    """Quét working tree hoặc các commit sắp push; exit 1 nếu có gì bị chặn."""
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "leak_check.yaml")
    parser.add_argument("--pre-push", action="store_true", help="đọc ref từ stdin (git hook)")
    parser.add_argument("--allow", metavar="SHA256", help="thêm sha256 vào allowlist rồi thoát")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    allow_path = ROOT / cfg["allowlist"]

    if args.allow:
        with allow_path.open("a", encoding="utf-8") as f:
            f.write(f"{args.allow}\n")
        print(f"Đã thêm vào {cfg['allowlist']}")
        return 0

    try:
        needles = collect_needles(cfg)
    except FileNotFoundError as exc:
        print(f"CHẶN: {exc}. Không kiểm tra được thì không push.", file=sys.stderr)
        return 1
    index = build_index(needles)

    if args.pre_push:
        shas = pushed_commits(sys.stdin.read().splitlines())
        files = {p: t for sha in shas for p, t in commit_files(sha)}.items()
        messages = [(f"commit {s[:7]}", _git("log", "-1", "--format=%B", s)) for s in shas]
        what = f"{len(shas)} commit sắp push"
    else:
        files, messages, what = list(working_tree_files()), [], "working tree"

    blocked, leaks = scan(files, messages, index, cfg, load_allow(allow_path))
    print(f"Đối chiếu {what} với {len(needles):,} chuỗi dataset.")
    for path in blocked:
        print(f"CHẶN file dữ liệu: {path}", file=sys.stderr)
    for leak in leaks:
        print(f"CHẶN {leak.where}: '{leak.preview}...' (sha256 {leak.digest})", file=sys.stderr)
    if blocked or leaks:
        print(
            "Sửa các chỗ trên (dùng giá trị tự đặt). Nếu chắc chắn là trùng ngẫu nhiên: "
            "--allow <sha256>.",
            file=sys.stderr,
        )
        return 1
    print("OK: không có nội dung dataset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
