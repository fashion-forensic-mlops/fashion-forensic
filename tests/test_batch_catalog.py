import csv

import numpy as np
import pandas as pd
import pytest

from coldstart.batch_sales import export_batch


def _write_input(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("article_id", "first_sale_date", "image_path"))
        writer.writerows(rows)
    return path


def _read_output(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["article_id", "week_start", "y_pred"]
        return list(reader)


def test_catalog_lookup_and_duplicate_check_use_canonical_id(tmp_path, capsys):
    photo = tmp_path / "photo.jpg"
    photo.touch()
    source = _write_input(tmp_path / "articles.csv", [
        ("289834016", "2020-03-07", photo.name),
        ("0289834016", "2020-03-08", photo.name),
        ("289834017", "2020-03-09", photo.name),
    ])
    output = tmp_path / "predictions.csv"
    calls = []

    def predict(image_path, first_sale_date):
        calls.append((image_path, first_sale_date))
        return np.arange(6, dtype=float)

    assert export_batch(source, output, predict, catalog_ids={"0289834016"}) == (1, 2)
    assert calls == [(photo, "2020-03-07")]
    assert [row["article_id"] for row in _read_output(output)] == ["0289834016"] * 6
    table = pd.read_csv(output, dtype={"article_id": "string"}, keep_default_na=False)
    assert table["article_id"].tolist() == ["0289834016"] * 6
    errors = capsys.readouterr().err.lower()
    assert "duplicate" in errors
    assert "catalog" in errors


@pytest.mark.parametrize("invalid_id", ["", " 1", "1.0", "12345678901", "１２"])
def test_rejects_invalid_article_ids_without_calling_predictor(tmp_path, invalid_id):
    photo = tmp_path / "photo.jpg"
    photo.touch()
    source = _write_input(tmp_path / "articles.csv", [
        (invalid_id, "2020-03-07", photo.name),
        ("1", "2020-03-08", photo.name),
    ])
    output = tmp_path / "predictions.csv"
    calls = []

    def predict(_image_path, first_sale_date):
        calls.append(first_sale_date)
        return np.zeros(6)

    assert export_batch(source, output, predict) == (1, 1)
    assert calls == ["2020-03-08"]
    assert [row["article_id"] for row in _read_output(output)] == ["0000000001"] * 6


def test_batch_predictor_preserves_order_and_rejects_only_the_failed_rows(tmp_path, capsys):
    photos = {name: tmp_path / f"{name}.jpg" for name in ("first", "bad", "third", "last")}
    for photo in photos.values():
        photo.touch()
    source = _write_input(tmp_path / "articles.csv", [
        ("289834016", "2020-03-07", photos["first"].name),
        ("0289834016", "2020-03-08", photos["first"].name),
        ("289834017", "2020-03-09", photos["bad"].name),
        ("289834018", "2020-03-10", photos["third"].name),
        ("289834019", "2020-03-11", photos["last"].name),
    ])
    output = tmp_path / "predictions.csv"
    calls = []
    outcomes = {
        "first": np.arange(6, dtype=float),
        "bad": OSError("cannot decode photo"),
        "third": np.full(6, 18.25),
        "last": np.full(6, 19.75),
    }

    def predict_many(items):
        calls.append(list(items))
        return [outcomes[path.stem] for path, _ in items]

    def predict_one(*_args):
        pytest.fail("The single-item predictor should not be used for batch inference.")

    assert export_batch(
        source,
        output,
        predict_one,
        catalog_ids={"0289834016", "0289834017", "0289834018", "0289834019"},
        predict_many=predict_many,
        batch_size=2,
    ) == (3, 2)
    assert max(map(len, calls)) == 2
    assert [request for batch in calls for request in batch] == [
        (photos["first"], "2020-03-07"),
        (photos["bad"], "2020-03-09"),
        (photos["third"], "2020-03-10"),
        (photos["last"], "2020-03-11"),
    ]
    rows = _read_output(output)
    expected = ["0289834016"] * 6 + ["0289834018"] * 6 + ["0289834019"] * 6
    assert [row["article_id"] for row in rows] == expected
    np.testing.assert_array_equal(
        [float(row["y_pred"]) for row in rows],
        np.concatenate([outcomes["first"], outcomes["third"], outcomes["last"]]),
    )
    errors = capsys.readouterr().err.lower()
    assert "duplicate" in errors
    assert "cannot decode photo" in errors
