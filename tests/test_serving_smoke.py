"""Test serving: /health và /chat với agent giả (không cần GPU). Bỏ qua nếu thiếu fastapi."""

import io

import pytest

import serving.app


def test_module_imports_without_fastapi() -> None:
    assert callable(serving.app.create_app)


class FakeAgent:
    def invoke(self, state):  # noqa: ANN001, ANN201
        has_image = state.get("image") is not None
        return {
            "answer": "ok",
            "plan": ["ask_receipt"] if has_image else ["search_regulations"],
            "retrieved": [{"doc_name": "Luật Thử", "article_id": 1}],
        }


@pytest.fixture
def client():  # noqa: ANN201
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")
    from fastapi.testclient import TestClient

    app = serving.app.create_app(agent=FakeAgent(), info={"rag": True})
    with TestClient(app) as c:
        yield c


def test_health(client) -> None:  # noqa: ANN001
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_chat_text_and_image(client) -> None:  # noqa: ANN001
    from PIL import Image

    r = client.post("/chat", data={"question": "Theo luật thì sao?"})
    assert r.status_code == 200
    assert r.json()["tools"] == ["search_regulations"]
    assert r.json()["sources"] == [{"doc_name": "Luật Thử", "article_id": 1}]

    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    r = client.post(
        "/chat",
        data={"question": "Tổng tiền?"},
        files={"image": ("x.png", buf.getvalue(), "image/png")},
    )
    assert r.json()["tools"] == ["ask_receipt"]

    bad = client.post(
        "/chat", data={"question": "?"}, files={"image": ("x.png", b"no", "image/png")}
    )
    assert bad.status_code == 400
