import csv

import pytest

from coldstart.verify_h6_handoff import verify_handoff


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


@pytest.fixture
def handoff_csvs(tmp_path):
    articles = tmp_path / "articles.csv"
    predictions = tmp_path / "predictions.csv"
    actuals = tmp_path / "actuals.csv"
    _write_csv(articles, [
        ("article_id", "first_sale_date", "image_path"),
        ("0000000001", "2020-02-29", "a.jpg"),
        ("0000000002", "2020-02-24", "b.jpg"),
    ])
    weeks = ["2020-02-24", "2020-03-02", "2020-03-09", "2020-03-16", "2020-03-23", "2020-03-30"]
    predicted_units = [[0, 2, 0, 0, 0, 0], [1, 5, 0, 0, 0, 0]]
    observed_units = [[2, 0, 0, 0, 0, 0], [3, 1, 0, 0, 0, 0]]
    for path, field, quantities in (
        (predictions, "y_pred", predicted_units),
        (actuals, "units_sold", observed_units),
    ):
        rows = [
            (article_id, week, units)
            for article_id, series in zip(("0000000001", "0000000002"), quantities, strict=True)
            for week, units in zip(weeks, series, strict=True)
        ]
        _write_csv(path, [("article_id", "week_start", field), *rows])
    return articles, predictions, actuals


def test_wape_aggregates_each_articles_six_weeks_before_absolute_error(handoff_csvs):
    report = verify_handoff(*handoff_csvs, split="validation")

    assert report["status"] == "complete"
    assert report["matched_articles"] == 2
    assert report["matched_rows"] == report["scored_rows"] == 12
    assert report["zero_sales_weeks"] == 9
    assert report["actual_total_units"] == 6
    assert report["absolute_error_total_units"] == 2
    assert report["wape_total"] == pytest.approx(2 / 6)
    assert report["mae_total"] == report["bias_total"] == 1


def test_missing_week_leaves_the_article_out_of_the_score(handoff_csvs):
    _, predictions, _ = handoff_csvs
    rows = _read_csv(predictions)
    _write_csv(predictions, rows[:-1])

    report = verify_handoff(*handoff_csvs, split="test")

    assert report["status"] == "incomplete"
    assert report["failed_article_ids"] == ["0000000002"]
    assert report["failed_articles"] == report["missing_prediction_rows"] == 1
    assert report["matched_rows"] == 11 and report["scored_rows"] == 6
    assert report["wape_total"] == 0


@pytest.mark.parametrize(("bad_row", "error"), [
    (("1", "2020-02-24", "0"), "ten ASCII digits"),
    (("0000000001", "2020-02-24", "0"), "duplicate article/week"),
    (("0000000002", "2020-04-06", "0"), "unexpected article/week"),
], ids=["noncanonical-id", "duplicate-key", "unmatched-week"])
def test_rejects_invalid_join_keys(handoff_csvs, bad_row, error):
    _, predictions, _ = handoff_csvs
    _write_csv(predictions, [*_read_csv(predictions), bad_row])

    with pytest.raises(ValueError, match=error):
        verify_handoff(*handoff_csvs, split="validation")
