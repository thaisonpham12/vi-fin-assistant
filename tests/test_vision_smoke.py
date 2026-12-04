"""Smoke test cho vision module: import được, API stub đúng hình dạng."""

import pytest

from vision import LineItem, Receipt, ReceiptExtractor, canonicalize
from vision.schema import DEFAULT_KEY_MAP, normalize_key


def test_receipt_schema_defaults() -> None:
    receipt = Receipt(items=[LineItem(name="Kiwi", amount="113.400")])
    assert receipt.total is None
    assert receipt.items[0].name == "Kiwi"


def test_key_map_config_exists() -> None:
    assert DEFAULT_KEY_MAP.is_file()


def test_schema_stubs_raise() -> None:
    with pytest.raises(NotImplementedError):
        normalize_key("Số hoá đơn")
    with pytest.raises(NotImplementedError):
        canonicalize({"Tên cửa hàng": "Vincommerce"})


def test_extractor_stub_raises() -> None:
    extractor = ReceiptExtractor(model_name="dummy")
    assert extractor.model is None
    with pytest.raises(NotImplementedError):
        extractor.extract(image=None)
