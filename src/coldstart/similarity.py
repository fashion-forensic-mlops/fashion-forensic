"""Point-in-time visual similarity and the public two-input predictor."""

import json
import os
import re
from contextlib import contextmanager
from datetime import date
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.neighbors import NearestNeighbors


def validate_date(first_sale_date):
    if not isinstance(first_sale_date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", first_sale_date):
        raise ValueError("first_sale_date must be YYYY-MM-DD")
    return date.fromisoformat(first_sale_date)


def _image_locations(record, raw_source, source_repo):
    """Resolve archived paths by article ID, prioritizing the active data roots."""
    repo = Path(os.environ.get("FASHION_FORENSIC_REPO", source_repo or Path(__file__).resolve().parents[2]))
    raw = Path(os.environ.get("FASHION_FORENSIC_RAW", raw_source or repo / "data/raw"))
    stored = str(record["image_path"]).replace("\\", "/")
    basename = PurePosixPath(stored)
    article_id = str(record.get("article_id", basename.stem)).zfill(10)
    if not re.fullmatch(r"[0-9]{10}", article_id) or basename.stem.zfill(10) != article_id:
        raise ValueError("The requested image path does not match its article ID.")
    filename = f"{article_id}.jpg"
    processed = repo / "data/processed/images" / filename
    raw_images = raw if raw.name.lower() == "images" else raw / "images"
    raw_path = raw_images / article_id[:3] / filename
    zip_path = raw if raw.suffix.lower() == ".zip" else raw.with_suffix(".zip")
    if record["image_source"] == "processed":
        yield processed, None
    if raw.suffix.lower() != ".zip":
        yield raw_path, None
    yield zip_path, f"images/{article_id[:3]}/{filename}"
    if record["image_source"] != "processed":
        yield processed, None
    if source_repo is None and not any(os.environ.get(key) for key in ("FASHION_FORENSIC_REPO", "FASHION_FORENSIC_RAW")):
        yield Path(stored), None


@contextmanager
def open_reference_image(record, raw_source, source_repo=None):
    for path, suffix in _image_locations(record, raw_source, source_repo):
        if not path.is_file():
            continue
        if suffix is None:
            with Image.open(path) as image:
                yield image
                return
        with ZipFile(path) as archive:
            try:
                member = archive.getinfo(suffix)
            except KeyError:
                filename = PurePosixPath(suffix).name
                candidates = [item for item in archive.infolist() if item.filename.rsplit("/", 1)[-1] == filename]
                if not candidates:
                    continue
                if len(candidates) > 1:
                    raise ValueError("Ambiguous product image in the raw ZIP.")
                member = candidates[0]
            with archive.open(member) as stream, Image.open(stream) as image:
                yield image
                return
    raise FileNotFoundError(f"Product image unavailable for {record.get('article_id', record['image_path'])}.")


class VisualCatalog:
    def __init__(self, references, embeddings, top_k=5):
        self.references = references.reset_index(drop=True)
        vectors = np.asarray(embeddings, dtype=np.float32)
        if len(self.references) != len(vectors) or vectors.ndim != 2:
            raise ValueError("Reference rows and embeddings must be aligned")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or (norms == 0).any():
            raise ValueError("Reference embeddings must be finite and nonzero")
        self.vectors = vectors / norms
        self.dates = pd.to_datetime(self.references["first_sale_date"]).to_numpy(dtype="datetime64[D]")
        self.ids = self.references["article_id"].astype(str).to_numpy()
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self.top_k = top_k

    def search(self, embedding, first_sale_date, article_id=None):
        eligible = self.dates < np.datetime64(first_sale_date, "D")
        if article_id is not None:
            eligible &= self.ids != str(article_id).zfill(10)
        positions = np.flatnonzero(eligible)
        if not len(positions):
            return {"matches": [], "visual_redundancy_score": None}

        embedding = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        norm = np.linalg.norm(embedding)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Query embedding must be finite and nonzero")
        index = self.fit_index(positions)
        distances, indices = index.kneighbors(embedding / norm, n_neighbors=min(self.top_k, len(positions)))
        scores = np.clip(1 - distances[0], -1, 1)
        matches = []
        for position, score in zip(positions[indices[0]], scores, strict=True):
            reference = self.references.iloc[position]
            matches.append({
                "article_id": str(reference["article_id"]),
                "first_sale_date": str(pd.Timestamp(reference["first_sale_date"]).date()),
                "image_source": str(reference["image_source"]),
                "image_path": str(reference["image_path"]),
                "cosine_similarity": float(score),
            })
        score = float(100 * np.clip(scores.mean(dtype=np.float64), 0, 1))
        return {"matches": matches, "visual_redundancy_score": score}

    def fit_index(self, positions):
        index = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=1)
        return index.fit(self.vectors[positions])

    def validation_counts(self, embeddings, query_dates, query_ids):
        """Use one eligible index per date for queries disjoint from the catalog."""
        if np.intersect1d(query_ids, self.ids).size:
            raise ValueError("Validation queries and references must be disjoint")
        query_dates = pd.to_datetime(query_dates).to_numpy(dtype="datetime64[D]")
        counts = np.zeros(len(query_dates), dtype=np.int32)
        for query_date in np.unique(query_dates):
            reference_rows = np.flatnonzero(self.dates < query_date)
            if len(reference_rows) == 0:
                continue
            query_rows = np.flatnonzero(query_dates == query_date)
            index = self.fit_index(reference_rows)
            top_k = min(self.top_k, len(reference_rows))
            for start in range(0, len(query_rows), 128):
                rows = query_rows[start:start + 128]
                queries = embeddings[rows]
                norms = np.linalg.norm(queries, axis=1, keepdims=True)
                neighbors = index.kneighbors(queries / norms, n_neighbors=top_k, return_distance=False)
                counts[rows] = neighbors.shape[1]
        return counts


def load_archived_encoder(output, source_repo):
    """Load and verify the archived image encoder for inference."""
    from torchvision.models import ResNet18_Weights

    from .features import ImageEncoder

    weights = output / "cache/weights"
    checkpoint = weights / Path(ResNet18_Weights.DEFAULT.url).name
    # Fail before initializing the encoder if the archived weights are absent.
    with checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    schema = json.loads((output / "artifacts/input_output_schema.json").read_text(encoding="utf-8"))
    expected = schema["image_features"]
    if digest != expected["weights_sha256"]:
        raise ValueError("The local ResNet18 checkpoint differs from the archived image schema.")
    encoder = ImageEncoder(Path(source_repo), weights)
    for field in ("model", "weights", "weights_sha256", "transform", "image_config", "output_dim"):
        if encoder.metadata[field] != expected[field]:
            raise ValueError(f"Archived image pipeline mismatch in {field}.")
    return encoder


class ProductPredictor:
    def __init__(self, output, source_repo):
        output = Path(output)
        self.artifact = joblib.load(output / "artifacts" / "candidate.joblib")
        self._load_retrieval(output, source_repo)

    @classmethod
    def from_candidates(cls, sales, lifecycle, output, source_repo):
        """Use the two already-verified model payloads and the local visual catalog."""
        for candidate in (sales, lifecycle):
            if not {"model", "transform", "horizon"} <= candidate.keys():
                raise ValueError("Candidate payload lacks a model, transform or horizon.")
            if not callable(getattr(candidate["transform"], "transform", None)):
                raise TypeError("A fitted feature transform is required for each candidate.")
        if sales["horizon"] != lifecycle["horizon"] or int(sales["horizon"]) < 1:
            raise ValueError("Candidate horizons disagree or are invalid.")
        regressor = sales["model"]
        estimator = regressor.steps[-1][1] if hasattr(regressor, "steps") else regressor
        names = {
            "MLPRegressor": "mlp", "KNeighborsRegressor": "knn",
            "MultiOutputRegressor": "lgbm", "DummyRegressor": "mean",
        }
        predictor = cls.__new__(cls)
        predictor.artifact = {
            "sales_model": regressor,
            "sales_name": names.get(type(estimator).__name__, type(estimator).__name__),
            "transform": sales["transform"],
            "lifecycle": lifecycle["model"],
            "lifecycle_transform": lifecycle["transform"],
            "horizon": int(sales["horizon"]),
        }
        predictor._load_retrieval(Path(output), source_repo)
        return predictor

    def _load_retrieval(self, output, source_repo):
        self.encoder = load_archived_encoder(output, source_repo)
        self.catalog = joblib.load(output / "cache" / "visual_catalog.joblib")

    def predict_product(self, image, first_sale_date):
        from .lifecycle import predict_survival, survival_medians
        from .sales import predict_sales

        sale_date = validate_date(first_sale_date)
        vector = np.asarray(self.encoder.encode(image), dtype=np.float32)
        vector = vector.reshape(1, -1)
        features = self.artifact["transform"].transform(vector, [sale_date])
        forecast = predict_sales(self.artifact["sales_model"], features)[0].astype(float)
        if len(forecast) != self.artifact.get("horizon", len(forecast)):
            raise ValueError("Candidate forecast length differs from the recorded horizon.")
        survival = self.artifact["lifecycle"]
        if "lifecycle_transform" in self.artifact:
            features = self.artifact["lifecycle_transform"].transform(vector, [sale_date])
        curve = predict_survival(survival, features)
        weeks = np.asarray(survival["weeks"])
        median = survival_medians(curve, weeks)[0]
        same_id = Path(image).stem if isinstance(image, (str, Path)) else None
        return {
            "sales": {
                "model": self.artifact["sales_name"],
                "weekly_units": forecast.tolist(),
                "total_units": float(forecast.sum()),
            },
            "lifecycle": {
                "model": survival["winner"],
                "median_weeks": None if median is None else int(median),
                "beyond_week": int(weeks[-1]) if median is None else None,
                "weeks": weeks.tolist(),
                "survival_probability": curve[0].astype(float).tolist(),
            },
            "similarity": self.catalog.search(vector, sale_date, article_id=same_id),
        }
