"""FastAPI service for single-product and batch cold-start predictions."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from contextlib import asynccontextmanager
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any, Literal

import anyio
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from serving.model import load_predictor

LOGGER = logging.getLogger("fashion_forensic.serving")
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_BATCH_ITEMS = 8
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


class SalesPrediction(BaseModel):
    model: str
    weekly_units: list[float] = Field(min_length=6, max_length=6)
    total_units: float


class LifecyclePrediction(BaseModel):
    model: str
    median_weeks: int | None
    beyond_week: int | None
    weeks: list[int]
    survival_probability: list[float]


class SimilarProduct(BaseModel):
    article_id: str
    first_sale_date: date
    cosine_similarity: float


class SimilarityPrediction(BaseModel):
    matches: list[SimilarProduct]
    visual_redundancy_score: float | None


class PredictionResponse(BaseModel):
    model_ref: str
    first_sale_date: date
    sales: SalesPrediction
    lifecycle: LifecyclePrediction
    similarity: SimilarityPrediction


class ItemError(BaseModel):
    code: str
    message: str


class BatchResult(BaseModel):
    index: int
    status: Literal["ok", "error"]
    prediction: PredictionResponse | None = None
    error: ItemError | None = None


class BatchResponse(BaseModel):
    results: list[BatchResult]


def _decode_image(data: bytes) -> Image.Image:
    if not data:
        raise ValueError("The uploaded image is empty.")
    try:
        with Image.open(BytesIO(data)) as opened:
            if opened.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("Upload a JPEG, PNG, or WebP product image.")
            if opened.width * opened.height > MAX_IMAGE_PIXELS:
                raise ValueError("The image dimensions are too large.")
            opened.verify()
        with Image.open(BytesIO(data)) as opened:
            return opened.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The uploaded file is not a valid supported image.") from exc


async def _read_upload(upload: UploadFile) -> Image.Image:
    data = await upload.read(MAX_IMAGE_BYTES + 1)
    await upload.close()
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit.")
    return _decode_image(data)


def _parse_first_k_sales(value: str | None) -> list[float] | None:
    if value is None or not value.strip():
        return None
    try:
        raw = json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=422,
            detail="first_k_sales must be a JSON array of nonnegative numbers.",
        ) from exc
    if not isinstance(raw, list):
        raise HTTPException(
            status_code=422,
            detail="first_k_sales must be a JSON array of nonnegative numbers.",
        )
    try:
        values = [float(item) for item in raw]
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail="first_k_sales must contain only nonnegative numbers.",
        ) from exc
    if any(not math.isfinite(item) or item < 0 for item in values):
        raise HTTPException(
            status_code=422,
            detail="first_k_sales must contain only finite, nonnegative numbers.",
        )
    return values or None


def _clean_prediction(raw: dict[str, Any], model_ref: str, sale_date: date) -> PredictionResponse:
    similarity = raw["similarity"]
    matches = [
        {
            "article_id": item["article_id"],
            "first_sale_date": item["first_sale_date"],
            "cosine_similarity": item["cosine_similarity"],
        }
        for item in similarity["matches"]
    ]
    return PredictionResponse.model_validate(
        {
            "model_ref": model_ref,
            "first_sale_date": sale_date,
            "sales": raw["sales"],
            "lifecycle": raw["lifecycle"],
            "similarity": {
                "matches": matches,
                "visual_redundancy_score": similarity["visual_redundancy_score"],
            },
        }
    )


def _run_prediction(
    request: Request,
    image: Image.Image,
    sale_date: date,
    first_k_sales: list[float] | None,
) -> PredictionResponse:
    predictor = request.app.state.predictor
    if predictor is None:
        raise RuntimeError("The prediction model is not ready.")

    if first_k_sales:
        import inspect

        parameters = inspect.signature(predictor.predict_product).parameters
        if "first_k_sales" not in parameters:
            raise NotImplementedError(
                "The active M4 H6/W4 model accepts an image and first-sale date; "
                "it does not support Mode B sales history yet."
            )
        raw = predictor.predict_product(
            image, sale_date.isoformat(), first_k_sales=first_k_sales
        )
    else:
        raw = predictor.predict_product(image, sale_date.isoformat())
    return _clean_prediction(raw, request.app.state.model_ref, sale_date)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    app.state.predictor = None
    app.state.model_ref = None
    app.state.model_error = None
    app.state.prediction_lock = threading.Lock()
    try:
        app.state.predictor, app.state.model_ref = load_predictor()
        LOGGER.info("Loaded prediction bundle %s", app.state.model_ref)
    except Exception as exc:  # Keep liveness available while readiness reports the missing bundle.
        app.state.model_error = str(exc)
        LOGGER.exception("Could not load the M4 prediction bundle")
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Fashion Forensic Prediction Service",
        description=(
            "Image and first-sale-date inference for six-week sales, lifecycle, "
            "and visual similarity. Interactive API docs are available at /docs."
        ),
        version="1.0.0",
        lifespan=_lifespan,
    )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def demo_page() -> HTMLResponse:
        page = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
        return HTMLResponse(page)

    @app.get("/health/live", tags=["health"])
    def live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health/ready", tags=["health"])
    def ready(request: Request) -> dict[str, str]:
        if request.app.state.predictor is None:
            raise HTTPException(
                status_code=503,
                detail="Prediction model bundle is unavailable; see service logs.",
            )
        return {
            "status": "ready",
            "model_ref": request.app.state.model_ref,
        }


    @app.get("/version", tags=["health"])
    def version(request: Request) -> dict[str, Any]:
        return {
            "service_version": app.version,
            "model_ref": getattr(request.app.state, "model_ref", None),
            "data_hash": os.environ.get("FASHION_FORENSIC_DATA_HASH") or None,
            "mode_b_supported": False,
        }

    @app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
    async def predict(
        request: Request,
        image: Annotated[UploadFile, File(description="JPEG, PNG, or WebP product photo.")],
        first_sale_date: Annotated[date, Form(description="First observed sale, YYYY-MM-DD.")],
        first_k_sales: Annotated[
            str | None,
            Form(description="Optional JSON array for Mode B; requires a model that supports it."),
        ] = None,
    ) -> PredictionResponse:
        if request.app.state.predictor is None:
            raise HTTPException(status_code=503, detail="Prediction model bundle is unavailable.")
        history = _parse_first_k_sales(first_k_sales)
        try:
            photo = await _read_upload(image)
        except (ValueError, NotImplementedError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            return await anyio.to_thread.run_sync(
                _run_prediction_locked,
                request,
                photo,
                first_sale_date,
                history,
            )
        except NotImplementedError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("Single-item prediction failed")
            raise HTTPException(status_code=500, detail="Prediction failed.") from exc

    @app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
    async def predict_batch(
        request: Request,
        images: Annotated[
            list[UploadFile],
            File(description="Product photos; one per first_sale_dates entry, in order."),
        ],
        first_sale_dates: Annotated[
            list[date],
            Form(description="Repeat one YYYY-MM-DD date for each uploaded image."),
        ],
        first_k_sales: Annotated[
            list[str] | None,
            Form(description="Optional repeated JSON arrays aligned with the uploaded images."),
        ] = None,
    ) -> BatchResponse:
        if request.app.state.predictor is None:
            raise HTTPException(status_code=503, detail="Prediction model bundle is unavailable.")
        if not images:
            raise HTTPException(status_code=422, detail="Upload at least one image.")
        if len(images) > MAX_BATCH_ITEMS:
            raise HTTPException(
                status_code=413,
                detail=f"A batch can contain at most {MAX_BATCH_ITEMS} images.",
            )
        if len(images) != len(first_sale_dates):
            raise HTTPException(
                status_code=422,
                detail="Provide one first_sale_dates value for each uploaded image, in order.",
            )
        if first_k_sales is not None and len(first_k_sales) != len(images):
            raise HTTPException(
                status_code=422,
                detail="When supplied, first_k_sales must contain one JSON array per image.",
            )

        results: list[BatchResult] = []
        for index, (upload, sale_date) in enumerate(zip(images, first_sale_dates, strict=True)):
            try:
                history = _parse_first_k_sales(first_k_sales[index]) if first_k_sales else None
                photo = await _read_upload(upload)
                prediction = await anyio.to_thread.run_sync(
                    _run_prediction_locked,
                    request,
                    photo,
                    sale_date,
                    history,
                )
                results.append(
                    BatchResult(index=index, status="ok", prediction=prediction)
                )
            except HTTPException as exc:
                results.append(
                    BatchResult(
                        index=index,
                        status="error",
                        error=ItemError(code="invalid_input", message=str(exc.detail)),
                    )
                )
            except ValueError as exc:
                results.append(
                    BatchResult(
                        index=index,
                        status="error",
                        error=ItemError(code="invalid_image", message=str(exc)),
                    )
                )
            except NotImplementedError as exc:
                results.append(
                    BatchResult(
                        index=index,
                        status="error",
                        error=ItemError(code="mode_b_not_supported", message=str(exc)),
                    )
                )
            except Exception:
                LOGGER.exception("Batch item %s prediction failed", index)
                results.append(
                    BatchResult(
                        index=index,
                        status="error",
                        error=ItemError(code="prediction_failed", message="Prediction failed."),
                    )
                )
        return BatchResponse(results=results)

    return app


def _run_prediction_locked(
    request: Request,
    image: Image.Image,
    sale_date: date,
    first_k_sales: list[float] | None,
) -> PredictionResponse:
    with request.app.state.prediction_lock:
        return _run_prediction(request, image, sale_date, first_k_sales)


app = create_app()
