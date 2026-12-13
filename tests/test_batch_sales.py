import csv
from pathlib import Path

import numpy as np
import pytest

from coldstart.batch_sales import export_batch


def _input_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["article_id", "first_sale_date", "image_path"])
        writer.writerows(rows)
    return path


def _forecast_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        assert rows.fieldnames == ["article_id", "week_start", "y_pred"]
        return list(rows)


def _failure_reason(stderr, article_id):
    messages = [line for line in stderr.splitlines() if article_id in line]
    assert len(messages) == 1
    reason = messages[0].replace(article_id, "", 1).strip(" :\t")
    assert reason
    return reason.lower()


def test_exports_six_calendar_weeks_with_ids_and_precision_preserved(tmp_path):
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    image = incoming / "product,front.jpg"
    image.touch()
    source = _input_csv(incoming / "batch.csv", [("0000001042", "2020-02-29", image.name)])
    output = tmp_path / "forecast.csv"
    expected = np.array([0.0, 1.2345678901234567, 2e-15, 15.675, 14.5, 63.125])
    calls = []

    def predict(image_path, first_sale_date):
        assert isinstance(image_path, Path)
        calls.append((image_path, first_sale_date))
        return expected.copy()

    assert export_batch(source, output, predict) == (1, 0)
    assert calls == [(image.resolve(), "2020-02-29")]
    rows = _forecast_csv(output)
    assert [row["article_id"] for row in rows] == ["0000001042"] * 6
    assert [row["week_start"] for row in rows] == [
        "2020-02-24", "2020-03-02", "2020-03-09", "2020-03-16", "2020-03-23", "2020-03-30",
    ]
    np.testing.assert_array_equal([float(row["y_pred"]) for row in rows], expected)


@pytest.mark.parametrize(("bad_date", "reason"), [
    ("2020-02-30", "day"),
    ("2020-2-09", "date"),
    ("2020-W08-2", "date"),
])
def test_malformed_date_skips_row_before_prediction(tmp_path, capsys, bad_date, reason):
    image = tmp_path / "local.jpg"
    image.touch()
    source = _input_csv(tmp_path / "batch.csv", [
        ("0000000091", bad_date, image.name),
        ("0000000092", "2020-02-24", image.name),
    ])
    output = tmp_path / "forecast.csv"
    predicted_dates = []

    def predict(image_path, first_sale_date):
        predicted_dates.append(first_sale_date)
        return np.arange(1, 7, dtype=float)

    assert export_batch(source, output, predict) == (1, 1)
    assert predicted_dates == ["2020-02-24"]
    rows = _forecast_csv(output)
    assert [row["article_id"] for row in rows] == ["0000000092"] * 6
    assert rows[0]["week_start"] == "2020-02-24"
    assert reason in _failure_reason(capsys.readouterr().err, "0000000091")


def test_skips_missing_or_unreadable_images_and_duplicate_output_ids(tmp_path, capsys):
    good_image = tmp_path / "good.jpg"
    broken_image = tmp_path / "broken.jpg"
    duplicate_image = tmp_path / "duplicate.jpg"
    for image in (good_image, broken_image, duplicate_image):
        image.touch()
    source = _input_csv(tmp_path / "batch.csv", [
        ("0000000161", "2020-04-01", "missing.jpg"),
        ("0000000162", "2020-04-02", str(good_image.resolve())),
        ("0000000163", "2020-04-03", broken_image.name),
        ("0000000162", "2020-04-04", duplicate_image.name),
        ("0000000164", "2020-04-05", good_image.name),
    ])
    output = tmp_path / "forecast.csv"
    calls = []

    def predict(image_path, first_sale_date):
        calls.append((image_path.name, first_sale_date))
        if image_path.name == broken_image.name:
            raise OSError("invalid image data")
        return np.arange(1, 7, dtype=float)

    assert export_batch(source, output, predict) == (2, 3)
    assert calls == [
        (good_image.name, "2020-04-02"),
        (broken_image.name, "2020-04-03"),
        (good_image.name, "2020-04-05"),
    ]
    assert [row["article_id"] for row in _forecast_csv(output)] == ["0000000162"] * 6 + ["0000000164"] * 6
    errors = capsys.readouterr().err
    assert "image" in _failure_reason(errors, "0000000161")
    assert "image" in _failure_reason(errors, "0000000163")
    assert "duplicate" in _failure_reason(errors, "0000000162")


@pytest.mark.parametrize("prediction", [
    np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0]),
    np.array([1.0, 2.0, np.inf, 4.0, 5.0, 6.0]),
    np.array([1.0, 2.0, -0.01, 4.0, 5.0, 6.0]),
    np.arange(5, dtype=float),
    np.arange(6, dtype=float).reshape(2, 3),
], ids=["nan", "inf", "negative", "five-weeks", "two-dimensional"])
def test_unusable_forecasts_do_not_emit_rows_or_fallback_zeros(tmp_path, capsys, prediction):
    image = tmp_path / "local.jpg"
    image.touch()
    source = _input_csv(tmp_path / "batch.csv", [
        ("0000000241", "2020-04-01", image.name),
        ("0000000242", "2020-04-02", image.name),
    ])
    output = tmp_path / "forecast.csv"
    valid = np.arange(1, 7, dtype=float)

    def predict(image_path, first_sale_date):
        return prediction if first_sale_date == "2020-04-01" else valid

    assert export_batch(source, output, predict) == (1, 1)
    rows = _forecast_csv(output)
    assert [row["article_id"] for row in rows] == ["0000000242"] * 6
    np.testing.assert_array_equal([float(row["y_pred"]) for row in rows], valid)
    _failure_reason(capsys.readouterr().err, "0000000241")
