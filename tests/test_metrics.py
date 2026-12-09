"""Test eval.metrics (giá trị tự đặt, không chép từ dataset)."""

import random

import pytest

from eval.metrics import (
    anls,
    exact_match,
    field_f1,
    field_report,
    levenshtein,
    mrr_at_k,
    normalize_field,
    recall_at_k,
    token_f1,
    vqa_report,
)
from vision.schema import Receipt


@pytest.mark.parametrize(
    ("a", "b", "d"),
    [("", "", 0), ("abc", "", 3), ("kitten", "sitting", 3), ("hóa", "hoá", 2), ("ab", "ba", 2)],
)
def test_levenshtein(a: str, b: str, d: int) -> None:
    assert levenshtein(a, b) == d
    assert levenshtein(b, a) == d


def test_anls_exact_and_normalized() -> None:
    assert anls("CỬA HÀNG MẪU", "cửa  hàng mẫu.") == 1.0
    assert anls("Số hoá đơn", "số hóa đơn") == 1.0  # dấu thanh kiểu cũ/mới


def test_anls_partial_and_threshold() -> None:
    assert anls("12.300", "12.500") == pytest.approx(1 - 1 / 6)
    assert anls("abc", "xyz") == 0.0  # NL = 1 >= 0.5
    assert anls("abcd", "abxy", threshold=0.5) == 0.0  # NL = 0.5, không < 0.5


def test_anls_takes_best_gold_and_handles_empty() -> None:
    assert anls("tiền mặt", ["chuyển khoản", "Tiền mặt"]) == 1.0
    assert anls("", "") == 1.0
    assert anls(None, "có đáp án") == 0.0


def test_exact_match() -> None:
    assert exact_match(" Tiền Mặt ", "tiền mặt") == 1.0
    assert exact_match("tiền mặt", ["thẻ", "momo"]) == 0.0


def test_official_mode_is_stricter() -> None:
    # official: chỉ lower + gộp khoảng trắng cho ANLS; Accuracy/F1 phân biệt hoa thường
    assert anls("Số hoá đơn", "số hóa đơn", mode="official") < 1.0  # không chuẩn hóa dấu thanh
    assert anls("  CỬA  HÀNG ", "cửa hàng", mode="official") == 1.0
    assert exact_match("Tiền mặt", "tiền mặt", mode="official") == 0.0
    assert exact_match(" tiền mặt ", "tiền mặt", mode="official") == 1.0
    assert token_f1("Tiền mặt", "tiền mặt", mode="official") == pytest.approx(0.5)
    assert token_f1("Tiền mặt", "tiền mặt", mode="vi") == 1.0


def test_token_f1() -> None:
    assert token_f1("12 Đường Thử", "Số 12 Đường Thử") == pytest.approx(2 * 0.75 * 1 / 1.75)
    assert token_f1("", "") == 1.0
    assert token_f1("", "có") == 0.0
    assert token_f1("a b", "c d") == 0.0
    # như bản gốc: token chung đếm theo tập hợp, mẫu số là số token -> P=2/3, R=1
    assert token_f1("a a b", "a b") == pytest.approx(0.8)


# --- Bản tham chiếu: chép logic gói `anls` (shunk031/ANLS) và evaluation/ của LiGT_VQA ---


def _ref_lev(s1: str, s2: str) -> int:
    if len(s1) > len(s2):
        s1, s2 = s2, s1
    distances = list(range(len(s1) + 1))
    for i2, c2 in enumerate(s2):
        dists = [i2 + 1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                dists.append(distances[i1])
            else:
                dists.append(1 + min((distances[i1], distances[i1 + 1], dists[-1])))
        distances = dists
    return distances[-1]


def _ref_anls(pred: str, gold: str) -> float:
    p, g = " ".join(pred.strip().lower().split()), " ".join(gold.strip().lower().split())
    length = max(len(p), len(g))
    nl = 0.0 if length == 0 else _ref_lev(p, g) / length
    return 1 - nl if nl < 0.5 else 0.0


def _ref_acc(pred: str, gold: str) -> float:
    return float(pred.strip() == gold.strip())


def _ref_f1(pred: str, gold: str) -> float:
    r, gt = pred.strip().split(), gold.strip().split()
    if not r or not gt:
        return float(r == gt)
    common = set(r) & set(gt)
    if not common:
        return 0.0
    prec, rec = len(common) / len(r), len(common) / len(gt)
    return 2 * prec * rec / (prec + rec)


def test_official_mode_matches_reference_implementation() -> None:
    rng = random.Random(0)
    alphabet = ["a", "B", "ố", "Ố", "1", ".", " ", "  ", "hoá", "hóa", ","]
    for _ in range(500):
        pred = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 8)))
        gold = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 8)))
        assert anls(pred, gold, mode="official") == pytest.approx(_ref_anls(pred, gold))
        assert exact_match(pred, gold, mode="official") == _ref_acc(pred, gold)
        assert token_f1(pred, gold, mode="official") == pytest.approx(_ref_f1(pred, gold))


def test_vqa_report_scale_and_modes() -> None:
    rep = vqa_report(["Tiền mặt", "125.000"], ["tiền mặt", "125.000"])
    assert rep["vi"] == {"anls": 100.0, "f1": 100.0, "accuracy": 100.0}
    assert rep["official"]["anls"] == 100.0
    assert rep["official"]["accuracy"] == 50.0  # "Tiền" khác "tiền"
    with pytest.raises(ValueError):
        vqa_report(["a"], [])


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("date", "Ngày: 03/02/2021", "2021-02-03"),
        ("time", "09 giờ, 09:15:30", "09:15"),
        ("total", "125.000 đ", "125000"),
        ("total", "khoảng một trăm", "khoảng một trăm"),  # không parse được: giữ chữ
        ("store_name", "  TẠP HÓA  MẪU ", "tạp hóa mẫu"),
        ("address", "   ", None),
        ("address", None, None),
    ],
)
def test_normalize_field(name: str, value: str | None, expected: str | None) -> None:
    assert normalize_field(name, value) == expected


GOLD = Receipt(
    store_name="TẠP HÓA MẪU",
    address="Số 1 Đường Thử",
    date="2021-02-03",
    time="09:15",
    total="125000",
)


def test_field_f1_perfect_with_different_formats() -> None:
    pred = Receipt(
        store_name="tạp hóa mẫu",
        address="Số 1 Đường  Thử",
        date="03/02/2021",
        time="9h15",
        total="125,000đ",
    )
    assert field_f1(pred, GOLD) == 1.0


def test_field_report_counts_missing_and_wrong() -> None:
    pred = Receipt(store_name="TẠP HÓA MẪU", date="04/02/2021", total="125.000")  # thiếu 2, sai 1
    rep = field_report([(pred, GOLD)])
    assert (rep.tp, rep.n_pred, rep.n_gold) == (2, 3, 5)
    assert rep.precision == pytest.approx(2 / 3)
    assert rep.recall == pytest.approx(2 / 5)
    assert rep.per_field["date"]["accuracy"] == 0.0
    assert rep.per_field["total"]["accuracy"] == 1.0
    assert set(rep.as_dict()) >= {"precision", "recall", "f1", "per_field"}


def test_field_report_ignores_fields_without_gold() -> None:
    gold = Receipt(total="50000")  # các trường khác không có nhãn
    pred = Receipt(store_name="bất kỳ", total="50.000")
    rep = field_report([(pred, gold)])
    assert (rep.tp, rep.n_pred, rep.n_gold) == (1, 1, 1)
    assert set(rep.per_field) == {"total"}


def test_field_report_accepts_dicts_and_empty() -> None:
    assert field_report([({"total": "1.000"}, {"total": "1000"})], fields=("total",)).f1 == 1.0
    assert field_report([]).f1 == 0.0


def test_recall_and_mrr() -> None:
    retrieved = ["d3", "d1", "d7", "d2"]
    assert recall_at_k(retrieved, ["d1", "d2"], k=2) == 0.5
    assert recall_at_k(retrieved, ["d1", "d2"], k=4) == 1.0
    assert recall_at_k(retrieved, [], k=4) == 0.0
    assert mrr_at_k(retrieved, ["d1"], k=10) == 0.5
    assert mrr_at_k(retrieved, ["d9"], k=10) == 0.0
