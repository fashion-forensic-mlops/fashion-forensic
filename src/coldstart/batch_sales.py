"""Export weekly predictions from the frozen H6 MLP v02 candidate."""

import argparse
import csv
import os
import sys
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


def make_predictor(repo):
    archive = repo / "reports/coldstart"
    candidate = load_frozen_sales(archive)
    encoder = load_archived_encoder(archive, repo)

    def forecast(image_path, first_sale_date):
        day = validate_date(first_sale_date)
        vector = np.asarray(encoder.encode(image_path), dtype=np.float32).reshape(1, -1)
        features = candidate["transform"].transform(vector, [day])
        return predict_sales(candidate["model"], features)[0]

    return forecast


def week_starts(first_sale_date):
    day = validate_date(first_sale_date)
    monday = day - timedelta(days=day.weekday())
    return [monday + timedelta(weeks=week) for week in range(HORIZON)]


def export_batch(input_path, output_path, predict):
    """Write complete article forecasts to a new CSV and report rejected rows on stderr."""
    input_path, output_path = Path(input_path), Path(output_path)
    written_ids = set()
    failures = 0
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
                    if not article_id or article_id != article_id.strip():
                        raise ValueError("article_id must be a nonempty string without surrounding whitespace")
                    if None in row or any(row[field] is None for field in INPUT_FIELDS):
                        raise ValueError("wrong number of CSV fields")
                    if article_id in written_ids:
                        raise ValueError("duplicate article_id")
                    dates = week_starts(row["first_sale_date"])
                    if not row["image_path"].strip():
                        raise ValueError("image_path is required")
                    image = input_path.parent / row["image_path"]
                    if not image.is_file():
                        raise FileNotFoundError(f"image file does not exist: {row['image_path']}")
                    predictions = np.asarray(predict(image, row["first_sale_date"]), dtype=np.float64)
                    if (predictions.shape != (HORIZON,) or not np.isfinite(predictions).all()
                            or (predictions < 0).any()):
                        raise ValueError("expected six finite, nonnegative weekly predictions")
                except (OSError, ValueError, OverflowError, SyntaxError, Image.DecompressionBombError) as exc:
                    failures += 1
                    print(f"CSV line {rows.line_num}, article_id {article_id or '<missing>'!r}: {exc}", file=sys.stderr)
                    continue
                writer.writerows((article_id, date.isoformat(), float(value))
                                 for date, value in zip(dates, predictions, strict=True))
                written_ids.add(article_id)
    return len(written_ids), failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", required=True, type=Path, help="Input article CSV with local image paths.")
    parser.add_argument("--output", required=True, type=Path, help="New output CSV path.")
    args = parser.parse_args(argv)
    repo = Path(os.environ.get("FASHION_FORENSIC_REPO", ROOT)).expanduser().resolve()
    try:
        predict = make_predictor(repo)
        articles, failures = export_batch(args.articles, args.output, predict)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 1
    print(f"Exported {articles} articles, {articles * HORIZON} rows, {failures} rejected rows: {args.output}")
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
