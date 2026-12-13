"""Check H6 handoff CSVs and score complete article-level forecasts."""

import argparse
import csv
import hashlib
import json
import math
from datetime import date, timedelta
from pathlib import Path

HORIZON = 6
ARTICLE_FIELDS = ["article_id", "first_sale_date", "image_path"]
PREDICTION_FIELDS = ["article_id", "week_start", "y_pred"]
ACTUAL_FIELDS = ["article_id", "week_start", "units_sold"]


def _records(path, header):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != header:
            raise ValueError(f"{path}: expected header {','.join(header)}")
        for row in reader:
            location = f"{path}:{reader.line_num}"
            if len(row) != len(header):
                raise ValueError(f"{location}: expected {len(header)} fields")
            article_id = row[0]
            if len(article_id) != 10 or not (article_id.isascii() and article_id.isdigit()):
                raise ValueError(f"{location}: article_id must contain exactly ten ASCII digits")
            yield location, row


def _day(text, location):
    try:
        parsed = date.fromisoformat(text)
        if parsed.isoformat() == text:
            return parsed
    except ValueError:
        pass
    raise ValueError(f"{location}: invalid YYYY-MM-DD date {text!r}")


def _expected_weeks(path):
    expected = {}
    for location, (article_id, first_sale, image) in _records(path, ARTICLE_FIELDS):
        if article_id in expected:
            raise ValueError(f"{location}: duplicate article_id {article_id}")
        if not image.strip():
            raise ValueError(f"{location}: empty image_path for {article_id}")
        day = _day(first_sale, location)
        monday = day - timedelta(days=day.weekday())
        expected[article_id] = tuple(monday + timedelta(weeks=offset) for offset in range(HORIZON))
    if not expected:
        raise ValueError("The input article list is empty.")
    return expected


def _weekly_values(path, header, expected):
    values, last_week = {}, {}
    for location, (article_id, week_start, raw) in _records(path, header):
        week = _day(week_start, location)
        key = article_id, week
        if week not in expected.get(article_id, ()):
            raise ValueError(f"{location}: unexpected article/week key {article_id}, {week_start}")
        if key in values:
            raise ValueError(f"{location}: duplicate article/week key {article_id}, {week_start}")
        if article_id in last_week and week <= last_week[article_id]:
            raise ValueError(f"{location}: dates for {article_id} must increase")
        try:
            value = float(raw)
        except ValueError as error:
            raise ValueError(f"{location}: invalid {header[-1]} for {article_id}") from error
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{location}: {header[-1]} must be finite and nonnegative for {article_id}")
        if header == ACTUAL_FIELDS and not value.is_integer():
            raise ValueError(f"{location}: units_sold must be a whole number for {article_id}")
        values[key] = value
        last_week[article_id] = week
    return values


def _archived_scores(archive, split):
    archive = Path(archive)
    frozen = json.loads((archive / "frozen_selection.json").read_text(encoding="utf-8"))
    if (frozen["sales"], frozen["horizon"]) != ("mlp", HORIZON):
        raise ValueError("Expected the archived H6 MLP selection.")
    if split == "validation":
        with (archive / "sales_validation.csv").open(encoding="utf-8-sig", newline="") as stream:
            scores = list(csv.DictReader(stream))
        selected = [
            row for row in scores if row["selected"].lower() == "true"
            and (row["model"], int(row["version"]), int(row["horizon"])) == ("mlp", 2, HORIZON)
        ]
        decision = json.loads((archive / "horizon_decision.json").read_text(encoding="utf-8"))
        articles = decision["cohorts"]["validation"]["used"]
    else:
        scores = json.loads((archive / "test_results.json").read_text(encoding="utf-8"))["sales"]
        selected = [row for row in scores if row["model"] == "mlp"]
        articles = selected[0]["n_articles"] if selected else None
    if len(selected) != 1:
        raise ValueError(f"Expected one archived H6 MLP result for {split}.")
    baseline = [float(row["wape_total_pct"]) for row in scores if row["model"] == "mean"]
    report = {"articles": articles, "wape_total_pct": float(selected[0]["wape_total_pct"])}
    if len(baseline) == 1:
        report["train_mean_wape_total_pct"] = baseline[0]
    return report


def verify_handoff(articles_path, predictions_path, actuals_path, *, split, archive=None):
    """Match the three CSVs by article ID and calendar week, retaining observed zeros."""
    if split not in {"validation", "test"}:
        raise ValueError("Choose the validation or test split.")
    expected = _expected_weeks(articles_path)
    predicted = _weekly_values(predictions_path, PREDICTION_FIELDS, expected)
    actual = _weekly_values(actuals_path, ACTUAL_FIELDS, expected)
    actual_totals, predicted_totals, errors = [], [], []
    matched_rows = zero_weeks = missing_actual_articles = missing_prediction_articles = 0
    failed_ids = []
    for article_id, weeks in expected.items():
        keys = [(article_id, week) for week in weeks]
        missing_actuals = any(key not in actual for key in keys)
        missing_predictions = any(key not in predicted for key in keys)
        missing_actual_articles += missing_actuals
        missing_prediction_articles += missing_predictions
        matched_rows += sum(key in actual and key in predicted for key in keys)
        if missing_actuals or missing_predictions:
            failed_ids.append(article_id)
            continue
        zero_weeks += sum(actual[key] == 0 for key in keys)
        actual_total = math.fsum(actual[key] for key in keys)
        predicted_total = math.fsum(predicted[key] for key in keys)
        actual_totals.append(actual_total)
        predicted_totals.append(predicted_total)
        errors.append(predicted_total - actual_total)

    matched_articles = len(errors)
    expected_rows = len(expected) * HORIZON
    actual_units = math.fsum(actual_totals)
    error_units = math.fsum(abs(error) for error in errors)
    wape = error_units / actual_units if actual_units > 0 else None
    report = {
        "split": split,
        "horizon": HORIZON,
        "status": "complete" if not failed_ids and wape is not None else "incomplete",
        "metrics_population": "complete_matched_articles",
        "selected_articles": len(expected),
        "expected_rows": expected_rows,
        "prediction_articles": len({article_id for article_id, _ in predicted}),
        "prediction_rows": len(predicted),
        "actual_articles": len({article_id for article_id, _ in actual}),
        "actual_rows": len(actual),
        "matched_rows": matched_rows,
        "matched_articles": matched_articles,
        "scored_rows": matched_articles * HORIZON,
        "failed_articles": len(failed_ids),
        "failed_article_ids": failed_ids,
        "missing_prediction_articles": missing_prediction_articles,
        "missing_actual_articles": missing_actual_articles,
        "missing_prediction_rows": expected_rows - len(predicted),
        "missing_actual_rows": expected_rows - len(actual),
        "zero_sales_weeks": zero_weeks,
        "actual_total_units": actual_units,
        "predicted_total_units": math.fsum(predicted_totals),
        "absolute_error_total_units": error_units,
        "wape_total": wape,
        "wape_total_pct": 100 * wape if wape is not None else None,
        "mae_total": error_units / matched_articles if matched_articles else None,
        "bias_total": math.fsum(errors) / matched_articles if matched_articles else None,
        "article_ids_sha256": hashlib.sha256("\n".join(sorted(expected)).encode("ascii")).hexdigest(),
    }
    if archive is not None:
        reference = _archived_scores(archive, split)
        report["archived"] = reference
        if report["status"] == "complete" and matched_articles == reference["articles"]:
            report["wape_delta_percentage_points"] = report["wape_total_pct"] - reference["wape_total_pct"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=Path, required=True, help="Selected article manifest CSV.")
    parser.add_argument("--predictions", type=Path, required=True, help="H6 batch predictions CSV.")
    parser.add_argument("--actuals", type=Path, required=True, help="Observed weekly sales CSV for the same cohort.")
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--archive", type=Path, help="Original reports/coldstart directory to compare recorded metrics.")
    args = parser.parse_args(argv)
    try:
        report = verify_handoff(args.articles, args.predictions, args.actuals, split=args.split, archive=args.archive)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError, KeyError, csv.Error) as error:
        parser.exit(1, f"H6 verification failed: {error}\n")
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
