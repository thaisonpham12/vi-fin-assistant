"""Smoke test cho serving module. Bỏ qua phần HTTP nếu chưa cài extra `serve`."""

import pytest

import serving.app


def test_module_imports_without_fastapi() -> None:
    assert callable(serving.app.create_app)


def test_health_endpoint() -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    client = TestClient(serving.app.create_app())
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
