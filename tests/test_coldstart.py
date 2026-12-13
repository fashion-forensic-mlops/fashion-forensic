import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from coldstart.data import StudyData, sales_targets
from coldstart.sales import CategoryMean, predict_sales, sales_metrics
from coldstart.similarity import VisualCatalog, validate_date


def test_age_zero_and_observation_cutoff():
    articles = pd.DataFrame({"article_id": ["0000000001", "0000000002", "0000000003"], "split": ["train"] * 3})
    panel = pd.DataFrame({
        "article_id": ["0000000001"] * 2 + ["0000000002"] * 2 + ["0000000003"],
        "age_week": [0, 1, 0, 1, 0],
        "week_start": pd.to_datetime(["2020-01-06", "2020-01-13", "2020-01-13", "2020-01-20", "2020-01-06"]),
        "units_sold": [3, 0, 5, 1, 2],
    })
    study = StudyData(articles, panel, {"train": pd.Timestamp("2020-01-20")}, {})

    targets = sales_targets(study, 2)

    assert list(targets.columns) == [0, 1]
    assert list(targets.index) == ["0000000001"]
    assert targets.loc["0000000001"].tolist() == [3, 0]


def test_sales_predictions_reload_and_clip(tmp_path):
    features = np.zeros((2, 1))
    targets = np.repeat([[2, 3, 1, 2]], 2, axis=0)
    model = DummyRegressor(strategy="constant", constant=[1, -2, 5, 0]).fit(features, targets)
    path = tmp_path / "sales.joblib"
    joblib.dump(model, path)

    predictions = predict_sales(joblib.load(path), features)

    assert predictions.shape == (2, 4)
    assert np.isfinite(predictions).all()
    assert predictions[0].tolist() == [1, 0, 5, 0]
    assert predictions[0].sum() == sum(predictions[0].tolist())
    metrics = sales_metrics(targets, predictions)
    assert metrics["wape_total_pct"] == 25
    assert metrics["mae_total"] == 2
    assert metrics["bias_total"] == -2


def test_category_baseline_uses_global_mean_for_unseen_and_missing_categories():
    model = CategoryMean().fit(["Tops", "Shoes", None], [[2, 4], [6, 8], [4, 6]])

    np.testing.assert_allclose(model.predict(["Tops", "Accessories", None]), [[2, 4], [4, 6], [4, 6]])


def test_visual_catalog_filters_dates_and_self_before_ranking():
    ids = [str(number).zfill(10) for number in range(1, 9)]
    references = pd.DataFrame({
        "article_id": ids,
        "first_sale_date": pd.to_datetime(["2020-01-01"] * 6 + ["2020-01-02", "2020-01-03"]),
        "image_source": ["processed"] * len(ids),
        "image_path": [f"{article_id}.jpg" for article_id in ids],
    })
    vectors = [[1, 0], [1, 1], [1, 2], [1, 3], [1, 4], [1, 5], [1, 0], [1, 0]]
    catalog = VisualCatalog(references, vectors)

    result = catalog.search([1, 0], "2020-01-02", article_id=1)

    assert [match["article_id"] for match in result["matches"]] == ids[1:6]
    assert all(match["first_sale_date"] < "2020-01-02" for match in result["matches"])
    assert result["visual_redundancy_score"] == pytest.approx(
        100 * np.mean([match["cosine_similarity"] for match in result["matches"]])
    )
    assert catalog.search([1, 0], "2020-01-01") == {"matches": [], "visual_redundancy_score": None}
    assert VisualCatalog(references.iloc[:0], np.empty((0, 2))).search([1, 0], "2020-01-02") == {
        "matches": [], "visual_redundancy_score": None,
    }


@pytest.mark.parametrize("value", ["2020-1-01", "2020-02-30", "01/01/2020", None])
def test_first_sale_date_requires_a_real_iso_calendar_date(value):
    with pytest.raises(ValueError):
        validate_date(value)
