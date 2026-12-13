"""Check replay and missing evidence using only synthetic inputs and temporary paths."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from PIL import UnidentifiedImageError

from coldstart.demo_report import _show_archived_metrics
from coldstart.experiment import Experiment
from coldstart.similarity import ProductPredictor, VisualCatalog
from coldstart.verification import validate_prediction

QUERY = "0000000099"
DATE = "2020-01-10"


@pytest.fixture
def prediction():
    return {
        "sales": {"model": "mlp", "weekly_units": [1, 0, 3, 2, 1, 1], "total_units": 8},
        "lifecycle": {
            "model": "neural-surv",
            "weeks": list(range(1, 52)),
            "survival_probability": [0.8] * 20 + [0.5] * 2 + [0.2] * 29,
            "median_weeks": 21,
            "beyond_week": None,
        },
        "similarity": {
            "matches": [
                {"article_id": f"{i:010d}", "first_sale_date": "2020-01-01", "cosine_similarity": score}
                for i, score in enumerate([0.9, 0.8, 0.7, 0.6, 0.5], start=1)
            ],
            "visual_redundancy_score": 70.0,
        },
    }


def test_replay_accepts_first_exact_crossing_and_right_censored_median(prediction):
    validate_prediction(prediction, QUERY, DATE)
    prediction["lifecycle"].update(survival_probability=[0.51] * 51, median_weeks=None, beyond_week=51)
    validate_prediction(prediction, QUERY, DATE)
    prediction["lifecycle"]["beyond_week"] = 50
    with pytest.raises(ValueError, match="median"):
        validate_prediction(prediction, QUERY, DATE)


@pytest.mark.parametrize(("task", "key", "invalid"), [
    ("sales", "weekly_units", [1] * 5),
    ("sales", "weekly_units", [1] * 5 + [-1]),
    ("sales", "weekly_units", [1] * 5 + [np.inf]),
    ("lifecycle", "weeks", list(range(51))),
    ("lifecycle", "survival_probability", [0.8] * 20 + [0.5, 0.6] + [0.2] * 29),
    ("lifecycle", "survival_probability", [np.nan] + [0.7] * 50),
    ("lifecycle", "survival_probability", [1.1] + [0.7] * 50),
    ("lifecycle", "median_weeks", 22),
    ("similarity", "visual_redundancy_score", 101),
    ("similarity", "visual_redundancy_score", 69),
])
def test_replay_rejects_invalid_outputs(prediction, task, key, invalid):
    prediction[task][key] = invalid
    with pytest.raises(ValueError):
        validate_prediction(prediction, QUERY, DATE)


def test_replay_rejects_a_total_inconsistent_with_the_six_weeks(prediction):
    prediction["sales"]["total_units"] = 9
    with pytest.raises(AssertionError):
        validate_prediction(prediction, QUERY, DATE)


@pytest.mark.parametrize(("key", "invalid"), [
    ("article_id", QUERY),
    ("article_id", "0000000002"),
    ("first_sale_date", DATE),
    ("first_sale_date", "2020-01-11"),
    ("cosine_similarity", 0.4),
])
def test_replay_rejects_invalid_ranked_references(prediction, key, invalid):
    prediction["similarity"]["matches"][0][key] = invalid
    with pytest.raises(ValueError):
        validate_prediction(prediction, QUERY, DATE)


@pytest.mark.parametrize("invalid", ["2023-02-29", "2020-01-10T12:00:00", " 2020-01-10"])
def test_inference_rejects_bad_dates_before_decoding(invalid):
    predictor = ProductPredictor.__new__(ProductPredictor)
    predictor.encoder = Mock()
    with pytest.raises(ValueError):
        predictor.predict_product(b"broken image", invalid)
    predictor.encoder.encode.assert_not_called()


def test_damaged_image_rejected_by_the_real_decoder_before_inference():
    from coldstart.features import ImageEncoder

    predictor = ProductPredictor.__new__(ProductPredictor)
    predictor.encoder = ImageEncoder.__new__(ImageEncoder)
    with pytest.raises(UnidentifiedImageError):
        predictor.predict_product(b"damaged image bytes", DATE)


def test_missing_archived_metrics_cannot_trigger_scoring_or_create_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Experiment, "evaluate_test", Mock(side_effect=AssertionError("Unexpected scoring")))
    monkeypatch.setattr("coldstart.demo_report.read_json", Mock(side_effect=AssertionError("Missing archive")))
    _show_archived_metrics(tmp_path, {})
    output = capsys.readouterr().out
    assert "MISSING" in output and "test_results.json" in output
    assert not list(tmp_path.iterdir())


def test_candidate_inference_uses_both_payloads_and_allows_an_empty_catalog(tmp_path, monkeypatch):
    def synthetic_retrieval(predictor, output, source_repo):
        predictor.encoder = SimpleNamespace(encode=lambda image: np.array([1.0, 0.0]))
        refs = pd.DataFrame(columns=["article_id", "first_sale_date"])
        predictor.catalog = VisualCatalog(refs, np.empty((0, 2)))

    monkeypatch.setattr(ProductPredictor, "_load_retrieval", synthetic_retrieval)
    monkeypatch.setattr("coldstart.similarity.joblib.load", Mock(side_effect=AssertionError("Local fallback")))
    sales_model = SimpleNamespace(predict=Mock(return_value=np.array([[1, 0, 3, 2, 1, 1]])))
    sales_transform = SimpleNamespace(transform=Mock(return_value=np.array([[2.0]])))
    life_transform = SimpleNamespace(transform=Mock(return_value=np.array([[3.0]])))
    life_model = {"winner": "km", "weeks": [1, 2], "models": {"km": np.array([0.8, 0.7])}}
    sales = {"horizon": 6, "model": sales_model, "transform": sales_transform}
    life = {"horizon": 6, "model": life_model, "transform": life_transform}
    predictor = ProductPredictor.from_candidates(sales, life, tmp_path, tmp_path)
    result = predictor.predict_product(b"synthetic image", DATE)
    sales_transform.transform.assert_called_once()
    life_transform.transform.assert_called_once()
    np.testing.assert_array_equal(sales_model.predict.call_args.args[0], [[2.0]])
    assert result["sales"]["total_units"] == 8
    assert result["lifecycle"]["beyond_week"] == 2
    assert result["similarity"] == {"matches": [], "visual_redundancy_score": None}
    with pytest.raises(ValueError, match="horizons"):
        ProductPredictor.from_candidates(sales, {**life, "horizon": 12}, tmp_path, tmp_path)
