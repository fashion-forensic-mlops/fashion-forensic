"""Shared pretrained image and first-sale date features for the cold-start study."""

import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
import torchvision
import yaml
from PIL import Image, ImageOps
from sklearn.decomposition import PCA
from torchvision.models import ResNet18_Weights, resnet18


@dataclass
class EmbeddingData:
    frame: pd.DataFrame
    matrix: np.ndarray
    audit: dict


class ImageEncoder:
    """Use the team's canvas and torchvision's published preprocessing weights."""

    def __init__(self, repo, weights_dir, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if torch.get_num_threads() > 2:
            torch.set_num_threads(2)
        with (Path(repo) / "configs/images.yaml").open(encoding="utf-8") as handle:
            self.image_config = yaml.safe_load(handle)["images"]
        cfg = self.image_config
        self.size = (int(cfg["output_size"]["width"]), int(cfg["output_size"]["height"]))
        self.padding = tuple(cfg["padding_color"])
        if (cfg["color_mode"], cfg["format"], cfg["resize_method"], cfg["padding"], cfg["preserve_aspect_ratio"]) != (
            "RGB", "JPEG", "contain", True, True,
        ):
            raise ValueError("Expected the team's RGB JPEG, contained, padded image preprocessing.")

        weights = ResNet18_Weights.DEFAULT
        filename = Path(urlparse(weights.url).path).name
        expected_prefix = Path(filename).stem.rsplit("-", 1)[-1]
        weights_dir = Path(weights_dir)
        weights_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = weights_dir / filename
        if not checkpoint.is_file():
            common_cache = Path(torch.hub.get_dir()) / "checkpoints" / filename
            if common_cache.is_file():
                checkpoint = common_cache
            else:
                try:
                    torch.hub.download_url_to_file(weights.url, str(checkpoint), hash_prefix=expected_prefix, progress=False)
                except (OSError, RuntimeError) as exc:
                    raise RuntimeError(f"Pretrained weights are required and could not be fetched from {weights.url}.") from exc
        with checkpoint.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
        if not digest.startswith(expected_prefix):
            raise ValueError(f"The pretrained checkpoint hash is invalid: {checkpoint}")

        self.model = resnet18(weights=None)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model.fc = torch.nn.Identity()
        self.model = self.model.eval().to(device=self.device, memory_format=torch.channels_last)
        self.transform = weights.transforms()
        self.metadata = {
            "model": "resnet18",
            "weights": weights.name,
            "weights_url": weights.url,
            "weights_sha256": digest,
            "torch_version": str(torch.__version__),
            "torchvision_version": torchvision.__version__,
            "transform": repr(self.transform),
            "image_config": self.image_config,
            "output_dim": 512,
            "device": str(self.device),
            "proprietary_images_uploaded": False,
        }

    def prepare(self, image, *, processed=False):
        if processed:
            if (image.mode, image.size, image.format) != ("RGB", self.size, "JPEG"):
                raise ValueError("Processed image is not an RGB JPEG of the configured size.")
            return self.transform(image)
        resized = ImageOps.contain(image.convert("RGB"), self.size, method=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", self.size, self.padding)
        left = (self.size[0] - resized.width) // 2
        top = (self.size[1] - resized.height) // 2
        canvas.paste(resized, (left, top))
        with io.BytesIO() as stream:
            canvas.save(stream, format="JPEG")
            stream.seek(0)
            with Image.open(stream) as reopened:
                return self.transform(reopened)

    @torch.inference_mode()
    def encode_batch(self, batch):
        inputs = torch.stack(batch).to(device=self.device, memory_format=torch.channels_last)
        values = self.model(inputs).float().cpu().numpy()
        if values.shape != (len(batch), 512) or not np.isfinite(values).all():
            raise ValueError("The encoder did not produce finite 512-dimensional vectors.")
        return values

    def encode(self, image):
        """Return one 512-dimensional vector from an upload, path, or Pillow image."""
        if isinstance(image, Image.Image):
            ready = self.prepare(image)
        else:
            if isinstance(image, (bytes, bytearray)):
                image = io.BytesIO(image)
            with Image.open(image) as opened:
                ready = self.prepare(opened)
        return self.encode_batch([ready])[0]


class ImageSources:
    def __init__(self, repo, raw_root):
        self.repo = repo
        self.roots = [repo / "data/raw/images"]
        self.zip_path = None
        if raw_root is not None:
            if raw_root.is_file():
                self.zip_path = raw_root
            else:
                self.roots.append(raw_root / "images")
                sibling = raw_root.with_suffix(".zip")
                if sibling.is_file():
                    self.zip_path = sibling
        self.archive = None
        self.zip_ids = {}
        self.duplicate_zip_ids = set()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.archive is not None:
            self.archive.close()

    def _index_zip(self):
        self.archive = ZipFile(self.zip_path)
        for name in self.archive.namelist():
            member = PurePosixPath(name)
            article_id = member.stem
            if not (member.suffix.lower() == ".jpg" and len(article_id) == 10 and article_id.isascii() and article_id.isdigit()):
                continue
            if article_id in self.zip_ids:
                self.duplicate_zip_ids.add(article_id)
            self.zip_ids[article_id] = name

    def read_processed(self, article):
        """Read only JPEG bytes in the I/O pool, keeping all image transforms serial."""
        article_id, mapped_path = article
        filename = f"{article_id}.jpg"
        canonical = self.repo / "data/processed/images" / filename
        processed = [canonical]
        if pd.notna(mapped_path):
            path = self.repo / str(mapped_path)
            if path != canonical and path.name.lower() == filename:
                processed.insert(0, path)
        candidates = []
        for path in processed:
            try:
                candidates.append((path.read_bytes(), str(path), None))
            except FileNotFoundError:
                pass
            except OSError as exc:
                candidates.append((None, str(path), f"processed:{type(exc).__name__}"))
        return candidates

    def prepare(self, encoder, article_id, candidates):
        errors = []
        for payload, path, read_error in candidates:
            if read_error is not None:
                errors.append(read_error)
                continue
            try:
                with Image.open(io.BytesIO(payload)) as image:
                    return encoder.prepare(image, processed=True), "processed", path, "|".join(errors)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                errors.append(f"processed:{type(exc).__name__}")

        filename = f"{article_id}.jpg"
        for root in self.roots:
            path = root / article_id[:3] / filename
            try:
                with Image.open(path) as image:
                    return encoder.prepare(image), "raw_folder", str(path), "|".join(errors)
            except FileNotFoundError:
                pass
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                errors.append(f"raw_folder:{type(exc).__name__}")

        if self.zip_path is not None:
            if self.archive is None:
                self._index_zip()
            member = self.zip_ids.get(article_id)
            if article_id in self.duplicate_zip_ids:
                errors.append("raw_zip:duplicate_id")
            elif member is not None:
                try:
                    with self.archive.open(member) as handle, Image.open(handle) as image:
                        return encoder.prepare(image), "raw_zip", member, "|".join(errors)
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    errors.append(f"raw_zip:{type(exc).__name__}")
        return None, "missing", "", "|".join(errors)


def _chunk_plan(articles, repo, raw_root, encoder, chunk_size):
    # The DVC image ID and local root/mapping identity keep distinct snapshots apart.
    with (repo / "dvc.lock").open(encoding="utf-8") as handle:
        locked = yaml.safe_load(handle)["stages"]["process_images"]["outs"]
    tracked_images = next(entry.get("md5") for entry in locked if entry["path"] == "data/processed/images")
    sources = {
        "repo": str(repo), "raw_root": str(raw_root), "dvc_image_directory": tracked_images,
        "chunk_size": chunk_size, "encoder": encoder.metadata, "cache_format": 1,
    }
    for path in (repo / "data/processed/images", repo / "data/processed/article_processed_image_mapping.parquet", raw_root):
        if path is not None and path.exists():
            stat = path.stat()
            sources[str(path)] = [stat.st_size, stat.st_mtime_ns]
    identity = sha256(json.dumps(sources, sort_keys=True).encode())
    identity.update(pd.util.hash_pandas_object(articles, index=False).values.tobytes())
    return identity.hexdigest()[:20], sources


def _run_batch(encoder, ready, batch_size):
    try:
        return encoder.encode_batch(ready), batch_size
    except torch.cuda.OutOfMemoryError:
        if len(ready) <= 1:
            raise
    torch.cuda.empty_cache()
    split_at = len(ready) // 2
    smaller = split_at
    batches = []
    for start in range(0, len(ready), split_at):
        values, smaller = _run_batch(encoder, ready[start:start + split_at], smaller)
        batches.append(values)
    return np.concatenate(batches), min(batch_size, smaller)


def _extract_chunk(articles, sources, encoder, batch_size, reader=None):
    kinds, paths, errors, ready = [], [], [], []
    vectors = []
    rows = list(articles.itertuples(index=False, name=None))
    read = map if reader is None else reader.map
    payloads = read(sources.read_processed, rows)
    for (article_id, _), payload in zip(rows, payloads, strict=True):
        tensor, kind, path, failure = sources.prepare(encoder, article_id, payload)
        kinds.append(kind)
        paths.append(path)
        errors.append(failure)
        if tensor is not None:
            ready.append(tensor)
        if len(ready) == batch_size:
            values, batch_size = _run_batch(encoder, ready, batch_size)
            vectors.append(values)
            ready = []
    if ready:
        values, batch_size = _run_batch(encoder, ready, batch_size)
        vectors.append(values)
    matrix = np.concatenate(vectors) if vectors else np.empty((0, 512), dtype=np.float32)
    return kinds, paths, errors, matrix, batch_size


def extract_embeddings(articles, repo, raw_root, cache_dir, batch_size=32, *, chunk_size=512, device=None, read_threads=16):
    """Extract a full local snapshot with atomic, resumable, verified image chunks."""
    if batch_size < 1 or chunk_size < 1 or read_threads < 1:
        raise ValueError("Batch size, chunk size and JPEG read thread count must be positive.")
    repo = Path(repo).resolve()
    raw_root = Path(raw_root).resolve() if raw_root is not None else None
    cache_dir = Path(cache_dir).resolve()
    encoder = ImageEncoder(repo, cache_dir / "weights", device=device)
    articles = articles[["article_id", "processed_image_path"]].sort_values("article_id", ignore_index=True)
    if articles.empty:
        raise ValueError("Embedding inventory must contain at least one article.")
    if articles["article_id"].duplicated().any():
        raise ValueError("Embedding inventory must contain unique article IDs.")
    cache_key, provenance = _chunk_plan(articles, repo, raw_root, encoder, chunk_size)
    chunks_dir = cache_dir / f"embeddings-{cache_key}"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    frames, vectors = [], []
    cached_chunks = 0
    chunks_total = (len(articles) + chunk_size - 1) // chunk_size
    readers = ThreadPoolExecutor(max_workers=read_threads) if read_threads > 1 else nullcontext()
    with readers as reader, ImageSources(repo, raw_root) as sources:
        for index, start in enumerate(range(0, len(articles), chunk_size)):
            chunk = articles.iloc[start:start + chunk_size]
            ids = chunk["article_id"].to_numpy(dtype="U10")
            path = chunks_dir / f"{index:04d}.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as cached:
                    if not np.array_equal(cached["ids"], ids):
                        raise ValueError(f"Cached article IDs mismatch in {path.name}.")
                    kinds, locations, errors, matrix = (cached[name] for name in ["kinds", "locations", "errors", "matrix"])
                cached_chunks += 1
            else:
                kinds, locations, errors, matrix, batch_size = _extract_chunk(chunk, sources, encoder, batch_size, reader)
                temporary = path.with_suffix(f".{os.getpid()}.tmp")
                with temporary.open("wb") as handle:
                    np.savez(handle, ids=ids, kinds=kinds, locations=locations, errors=errors, matrix=matrix)
                os.replace(temporary, path)
            if matrix.shape != (int((np.asarray(kinds) != "missing").sum()), 512) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid embedding matrix in {path.name}.")
            frames.append(pd.DataFrame({"article_id": ids, "image_source": kinds, "image_path": locations, "image_error": errors}))
            vectors.append(matrix)
            if index == 0 or (index + 1) % 10 == 0 or index + 1 == chunks_total:
                print(f"Embedding chunks {index + 1}/{chunks_total} ({cached_chunks} cached)", flush=True)
    frame = pd.concat(frames, ignore_index=True).set_index("article_id")
    valid = frame.loc[frame["image_source"] != "missing"].copy()
    audit = {
        "requested_articles": len(frame),
        "valid_embeddings": len(valid),
        "missing_images": int(len(frame) - len(valid)),
        "articles_with_image_errors": int((frame["image_error"] != "").sum()),
        "image_sources": {key: int(value) for key, value in frame["image_source"].value_counts().items()},
        "cache_directory": str(chunks_dir),
        "embedding_chunks": chunks_total,
        "cached_chunks": cached_chunks,
        "effective_final_batch_size": batch_size,
        "num_workers": 0,
        "jpeg_read_threads": read_threads,
        **provenance,
    }
    if valid.empty:
        raise ValueError("No valid product images were available.")
    return EmbeddingData(valid, np.concatenate(vectors), audit)


def _date_features(dates):
    if isinstance(dates, (str, pd.Timestamp, np.datetime64)):
        dates = [dates]
    dates = pd.DatetimeIndex(dates)
    if dates.isna().any():
        raise ValueError("The first observed sale date is required for every article.")
    weeks = dates.isocalendar().week.to_numpy(dtype=np.float64)
    weekdays = dates.weekday.to_numpy()
    week_angle = 2 * np.pi * (weeks - 1) / 52.1775
    day_angle = 2 * np.pi * weekdays / 7
    return np.column_stack((np.sin(week_angle), np.cos(week_angle), np.sin(day_angle), np.cos(day_angle)))


class FeatureTransform:
    """Fit image PCA on training rows and append cyclical first-sale features."""

    def __init__(self, n_components=32, seed=42):
        self.pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)

    @classmethod
    def fit(cls, embeddings, dates, n_components=32, seed=42):
        transform = cls(n_components, seed)
        if len(embeddings) != len(_date_features(dates)):
            raise ValueError("Each training embedding needs an aligned first-sale date.")
        transform.pca.fit(embeddings)
        return transform

    def transform(self, embeddings, dates):
        reduced = self.pca.transform(np.atleast_2d(embeddings))
        seasonal = _date_features(dates)
        if len(reduced) != len(seasonal):
            raise ValueError("Each embedding needs an aligned first-sale date.")
        return np.column_stack((reduced, seasonal)).astype(np.float32)
