from __future__ import annotations

import io
import threading

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from PIL import Image

from serving.api import create_app


class _StubPredictor:
    def predict_product(self, image, sale_date_iso: str, first_k_sales=None):
        if first_k_sales is not None:
            raise NotImplementedError("Mode B is not supported by this model.")
        return {
            "lifecycle_verdict": "active",
            "expected_lifespan_weeks": 18.0,
            "weekly_forecast": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "total_6w_forecast": 6.0,
            "similar_products": [{"article_id": "0000000000", "similarity": 0.9}],
            "redundancy_score": 0.25,
        }


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(20, 120, 160)).save(buf, format="PNG")
    return buf.getvalue()


def test_version_and_health_contract(monkeypatch) -> None:
    monkeypatch.setenv("FASHION_FORENSIC_DATA_HASH", "deadbeef")
    app = create_app()
    app.state.predictor = _StubPredictor()
    app.state.model_ref = "registry/forecast:production"

    client = TestClient(app)
    health = client.get("/health/live")
    assert health.status_code == 200

    ver = client.get("/version")
    assert ver.status_code == 200
    payload = ver.json()
    assert payload["model_ref"] == "registry/forecast:production"
    assert payload["data_hash"] == "deadbeef"
    assert payload["mode_b_supported"] is False


def test_mode_b_rejected_with_422() -> None:
    app = create_app()
    app.state.predictor = _StubPredictor()
    app.state.model_ref = "registry/forecast:production"
    app.state.prediction_lock = threading.Lock()

    client = TestClient(app)
    resp = client.post(
        "/predict",
        files={"image": ("item.png", _png_bytes(), "image/png")},
        data={"first_sale_date": "2020-01-06", "first_k_sales": "[1, 2, 3, 4]"},
    )
    assert resp.status_code == 422
