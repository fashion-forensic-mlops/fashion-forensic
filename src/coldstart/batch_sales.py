"""Export weekly predictions from the frozen H6 MLP v02 candidate."""

import argparse
import csv
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.neural_network import MLPRegressor

from .experiment import ROOT, sha256
from .sales import predict_sales
from .similarity import load_archived_encoder, validate_date

HORIZON = 6
# Verified local equivalent of fashion-forensic-coldstart-sales:v0, run bybhem1j.
CANDIDATE_SHA256 = "45083520a14533609f26239682839136d857370865e0cf5e102724280088ca17"
INPUT_FIELDS = ("article_id", "first_sale_date", "image_path")
OUTPUT_FIELDS = ("article_id", "week_start", "y_pred")
ROW_ERRORS = (OSError, ValueError, OverflowError, SyntaxError, Image.DecompressionBombError)


def load_frozen_sales(archive):
    path = Path(archive) / "artifacts/sales-candidate.joblib"
    if sha256(path) != CANDIDATE_SHA256:
        raise ValueError("The sales artifact differs from the frozen H6 MLP v02 export.")
    candidate = joblib.load(path)
    model = candidate["model"]
    mlp = model.steps[-1][1] if hasattr(model, "steps") else model
    if (candidate["horizon"] != HORIZON or not isinstance(mlp, MLPRegressor)
            or mlp.hidden_layer_sizes != (128, 64) or mlp.n_outputs_ != HORIZON):
        raise ValueError("Expected the fitted six-week MLP v02.")
    return candidate


def canonical_article_id(value, catalog_ids=None):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,10}", value):
        raise ValueError("article_id must contain one to ten ASCII digits")
    article_id = value.zfill(10)
    if catalog_ids is not None and article_id not in catalog_ids:
        raise ValueError(f"canonical article_id {article_id} is absent from the catalog")
    return article_id


def load_catalog_ids(path):
    import pandas as pd

    from .data import normalize_ids

    ids = normalize_ids(pd.read_parquet(path, columns=["article_id"])["article_id"])
    if not ids.is_unique:
        raise ValueError("The catalog has duplicate canonical article IDs.")
    return frozenset(ids)


def make_predictor(repo, *, reader=map):
    """Return a batched photo predictor using the frozen encoder and model once."""
    from .features import _run_batch

    archive = repo / "reports/coldstart"
    candidate = load_frozen_sales(archive)
    encoder = load_archived_encoder(archive, repo)
    processed_dir = (repo / encoder.image_config["output_directory"]).resolve()

    def prepare(request):
        image_path, first_sale_date = request
        try:
            processed = image_path.resolve().is_relative_to(processed_dir)
            with Image.open(image_path) as image:
                tensor = encoder.prepare(image, processed=processed)
            return tensor, validate_date(first_sale_date)
        except ROW_ERRORS as exc:
            return exc

    def forecast(requests):
        prepared = list(reader(prepare, requests))
        ready = [item for item in prepared if not isinstance(item, Exception)]
        if not ready:
            return prepared
        images, dates = zip(*ready, strict=True)
        embeddings, _ = _run_batch(encoder, list(images), len(images))
        features = candidate["transform"].transform(embeddings, dates)
        predictions = iter(predict_sales(candidate["model"], features))
        return [item if isinstance(item, Exception) else next(predictions) for item in prepared]

    return forecast


def week_starts(first_sale_date):
    day = validate_date(first_sale_date)
    monday = day - timedelta(days=day.weekday())
    return [monday + timedelta(weeks=week) for week in range(HORIZON)]


def export_batch(input_path, output_path, predict, *, catalog_ids=None, predict_many=None, batch_size=32):
    """Write complete canonical article forecasts and report rejected rows on stderr."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    input_path, output_path = Path(input_path), Path(output_path)
    written_ids, pending_ids = set(), set()
    pending = []
    failures = 0

    def reject(line, article_id, exc):
        nonlocal failures
        failures += 1
        print(f"CSV line {line}, article_id {article_id or '<missing>'!r}: {exc}", file=sys.stderr)

    def predict_one(image, first_sale_date):
        try:
            return predict(image, first_sale_date)
        except ROW_ERRORS as exc:
            return exc

    def flush(writer):
        if not pending:
            return
        requests = [(image, first_sale_date) for _, _, image, first_sale_date, _ in pending]
        outputs = (predict_many(requests) if predict_many is not None else
                   (predict_one(*request) for request in requests))
        for (line, article_id, _, _, dates), value in zip(pending, outputs, strict=True):
            try:
                if isinstance(value, Exception):
                    raise value
                numbers = np.asarray(value, dtype=np.float64)
                if (numbers.shape != (HORIZON,) or not np.isfinite(numbers).all() or (numbers < 0).any()):
                    raise ValueError("expected six finite, nonnegative weekly predictions")
            except ROW_ERRORS as exc:
                reject(line, article_id, exc)
                continue
            writer.writerows((article_id, date.isoformat(), float(amount))
                             for date, amount in zip(dates, numbers, strict=True))
            written_ids.add(article_id)
        pending.clear()
        pending_ids.clear()

    with input_path.open(encoding="utf-8-sig", newline="") as incoming:
        rows = csv.DictReader(incoming, strict=True)
        fields = rows.fieldnames or []
        if len(fields) != len(set(fields)) or not set(INPUT_FIELDS).issubset(fields):
            raise ValueError("Input CSV requires distinct columns article_id, first_sale_date, image_path.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("x", encoding="utf-8", newline="") as outgoing:
            writer = csv.writer(outgoing, lineterminator="\n")
            writer.writerow(OUTPUT_FIELDS)
            for row in rows:
                article_id = row["article_id"]
                try:
                    if None in row or any(row[field] is None for field in INPUT_FIELDS):
                        raise ValueError("wrong number of CSV fields")
                    article_id = canonical_article_id(article_id, catalog_ids)
                    if article_id in pending_ids:
                        flush(writer)
                    if article_id in written_ids:
                        raise ValueError("duplicate article_id")
                    dates = week_starts(row["first_sale_date"])
                    if not row["image_path"].strip():
                        raise ValueError("image_path is required")
                    image = input_path.parent / row["image_path"]
                    if not image.is_file():
                        raise FileNotFoundError(f"image file does not exist: {row['image_path']}")
                except ROW_ERRORS as exc:
                    reject(rows.line_num, article_id, exc)
                    continue
                pending.append((rows.line_num, article_id, image, row["first_sale_date"], dates))
                pending_ids.add(article_id)
                if len(pending) == batch_size:
                    flush(writer)
            flush(writer)
    return len(written_ids), failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", required=True, action="append", type=Path, help="Input article CSV, repeatable.")
    parser.add_argument("--output", required=True, action="append", type=Path, help="Paired new output CSV path.")
    parser.add_argument("--catalog", type=Path, help="Optional snapshot article_splits.parquet for ID membership.")
    parser.add_argument("--batch-size", type=int, default=32, help="Maximum number of photos per inference call.")
    args = parser.parse_args(argv)
    if len(args.articles) != len(args.output):
        parser.error("Provide one --output per --articles.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if len({path.resolve() for path in args.output}) != len(args.output):
        parser.error("Output paths must be distinct.")
    repo = Path(os.environ.get("FASHION_FORENSIC_REPO", ROOT)).expanduser().resolve()
    rejected = 0
    try:
        catalog = load_catalog_ids(args.catalog) if args.catalog is not None else None
        with ThreadPoolExecutor(max_workers=8) as executor:
            predict_many = make_predictor(repo, reader=executor.map)
            for source, target in zip(args.articles, args.output, strict=True):
                articles, failures = export_batch(source, target, None, catalog_ids=catalog,
                                                  predict_many=predict_many, batch_size=args.batch_size)
                rejected += failures
                print(f"Exported {articles} articles, {articles * HORIZON} rows, {failures} rejected rows: {target}",
                      flush=True)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 1
    return 2 if rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
