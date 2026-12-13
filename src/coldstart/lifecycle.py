"""Point-in-time lifecycle labels and discrete weekly survival models."""

from importlib.metadata import version
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit


def build_lifecycle_targets(panel, articles, cutoffs, *, split, include_observed_partial_week=False):
    """Rebuild W4 and W8 labels using the sales available before each cutoff."""
    cutoff = pd.Timestamp(cutoffs[split]).normalize()
    complete_end = cutoff - pd.Timedelta(days=cutoff.dayofweek)
    cohort = articles.loc[articles["split"].eq(split), ["article_id", "first_sale_date"]].copy()
    cohort["article_id"] = cohort["article_id"].astype("string").str.zfill(10)
    cohort = cohort.set_index("article_id", verify_integrity=True)
    first_sale = pd.to_datetime(cohort["first_sale_date"])
    missing_first_sale = first_sale.isna()
    before_cutoff = first_sale.lt(cutoff)
    has_followup = (complete_end - first_sale).dt.days.ge(7)
    eligible = before_cutoff & has_followup
    cohort = cohort.loc[eligible].copy()

    # Use a terminal partial week for positive sales only when the source itself
    # ends at the cutoff. A mid-history aggregate could include later sales.
    sales_end = cutoff if include_observed_partial_week else complete_end
    sales = panel.loc[panel["units_sold"].gt(0), ["article_id", "week_start"]].copy()
    sales["article_id"] = sales["article_id"].astype("string").str.zfill(10)
    sales["week_start"] = pd.to_datetime(sales["week_start"])
    sales = sales.loc[sales["week_start"].lt(sales_end) & sales["article_id"].isin(cohort.index)]
    cohort["last_positive_sales_week"] = sales.groupby("article_id", sort=False)["week_start"].max()
    if cohort["last_positive_sales_week"].isna().any():
        raise ValueError(f"Missing pre-cutoff positive sales in eligible {split} lifecycle rows")

    first_sale = first_sale.loc[eligible]
    birth_week = first_sale - pd.to_timedelta(first_sale.dt.dayofweek, unit="D")
    last_positive = cohort["last_positive_sales_week"]
    zero_weeks = ((complete_end - last_positive).dt.days // 7 - 1).clip(lower=0)
    death_age = (last_positive - birth_week).dt.days // 7 + 1
    censor_age = (complete_end - birth_week).dt.days // 7
    cohort["complete_zero_weeks_after_last_sale"] = zero_weeks
    for confirmation_window in (4, 8):
        event = zero_weeks.ge(confirmation_window)
        suffix = f"w{confirmation_window}"
        cohort[f"event_observed_{suffix}"] = event
        cohort[f"death_age_week_{suffix}"] = death_age.where(event).astype("Int32")
        cohort[f"censor_age_week_{suffix}"] = censor_age.where(~event).astype("Int32")
    cohort["event"] = cohort["event_observed_w4"]
    cohort["duration"] = death_age.where(cohort["event"], censor_age).astype("int32")
    if not cohort["duration"].gt(0).all():
        raise ValueError(f"Nonpositive lifecycle durations in {split}")

    audit = {
        "split": split,
        "exclusive_cutoff": cutoff.date().isoformat(),
        "last_complete_week": (complete_end - pd.Timedelta(days=7)).date().isoformat(),
        "includes_terminal_partial_sales": bool(include_observed_partial_week and sales_end > complete_end),
        "split_articles": len(eligible),
        "excluded_missing_first_sale": int(missing_first_sale.sum()),
        "excluded_at_or_after_cutoff": int((~before_cutoff & ~missing_first_sale).sum()),
        "excluded_under_one_week": int((before_cutoff & ~has_followup).sum()),
        "eligible_articles": len(cohort),
    }
    for window in (4, 8):
        event_count = int(cohort[f"event_observed_w{window}"].sum())
        audit[f"events_w{window}"] = event_count
        audit[f"censored_w{window}"] = len(cohort) - event_count
        audit[f"censored_pct_w{window}"] = 100 * (1 - event_count / len(cohort)) if len(cohort) else None
    return cohort, audit


def _step_curves(times, curves, weeks):
    """Map right-continuous survival steps onto the common integer grid."""
    columns = np.searchsorted(times, weeks, side="right") - 1
    selected = np.take(curves, np.maximum(columns, 0), axis=-1)
    selected[..., columns < 0] = 1
    return selected


def _kaplan_meier(event, duration, weeks):
    from sksurv.nonparametric import kaplan_meier_estimator

    times, curve = kaplan_meier_estimator(event, duration)
    return _step_curves(times, curve, weeks)


def _category_keys(categories):
    return pd.array(categories, dtype="string").fillna("").to_numpy(dtype=str)


def _category_km(event, duration, weeks, categories):
    keys = _category_keys(categories)
    curves = {}
    for key in np.unique(keys[keys != ""]):
        member = keys == key
        curves[str(key)] = _kaplan_meier(event[member], duration[member], weeks)
    return curves


def _person_period(x, durations):
    """Repeat feature rows only for weeks when the product is at risk."""
    row_indices = np.repeat(np.arange(len(x)), durations)
    row_starts = np.cumsum(durations, dtype=np.int64) - durations
    week = np.arange(len(row_indices)) - row_starts[row_indices] + 1
    matrix = np.empty((len(row_indices), x.shape[1] + 1), dtype=np.float32)
    matrix[:, :-1] = x[row_indices]
    matrix[:, -1] = week
    return matrix, row_indices, week


def _neural_fit(train_x, train_event, train_time, val_x, val_event, val_time, weeks, seed, params):
    import torch
    from sklearn.preprocessing import StandardScaler
    from torch import nn

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler = StandardScaler().fit(train_x)
    model = nn.Sequential(
        nn.Linear(train_x.shape[1], params["width"]),
        nn.ReLU(),
        nn.Linear(params["width"], len(weeks)),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    grid = torch.as_tensor(weeks, device=device)[None, :]

    def tensors(x, event, duration):
        features = torch.as_tensor(scaler.transform(x), device=device, dtype=torch.float32)
        dates = torch.as_tensor(duration, device=device)[:, None]
        status = torch.as_tensor(event, device=device)[:, None]
        at_risk = grid <= dates
        labels = (status & (grid == dates)).to(dtype=torch.float32)
        return features, at_risk, labels

    train = tensors(train_x, train_event, train_time)
    validation = tensors(val_x, val_event, val_time)
    best_value, best_state, best_epoch = np.inf, None, 0
    for epoch in range(1, params["max_epochs"] + 1):
        model.train()
        batches = torch.randperm(len(train_x), device=device).split(params["batch_size"])
        for indices in batches:
            x_batch, mask, labels = (tensor[indices] for tensor in train)
            loss = (loss_fn(model(x_batch), labels) * mask).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            vx, mask, labels = validation
            value = float((loss_fn(model(vx), labels) * mask).sum(dim=1).mean().item())
        if value < best_value:
            best_value, best_epoch = value, epoch
            best_state = {key: tensor.detach().cpu().numpy().copy() for key, tensor in model.state_dict().items()}
        if epoch - best_epoch >= params["patience"]:
            break
    if best_state is None:
        raise ValueError("Neural survival did not produce a finite validation loss")
    result = {"weights": best_state, "scaler": scaler}
    details = {"device": device.type, "epochs": epoch, "best_epoch": best_epoch, "validation_loss": best_value}
    return result, details


def _hazard_curves(model, x, weeks):
    curves = np.empty((len(x), len(weeks)), dtype=np.float64)
    for start in range(0, len(x), 1024):
        batch = x[start : start + 1024]
        matrix, _, _ = _person_period(batch, np.full(len(batch), len(weeks)))
        # A binary LightGBM booster returns the probability of class 1.
        probabilities = model.booster_.predict(matrix, num_threads=model.n_jobs)
        curves[start : start + len(batch)] = np.cumprod(1 - probabilities.reshape(len(batch), -1), axis=1)
    return curves


def _neural_curves(model, x):
    weights = model["weights"]
    features = model["scaler"].transform(x)
    hidden = np.maximum(features @ weights["0.weight"].T + weights["0.bias"], 0)
    logits = hidden @ weights["2.weight"].T + weights["2.bias"]
    return np.cumprod(expit(-logits.astype(np.float64)), axis=1)


def _features(x):
    array = np.asarray(x, dtype=np.float32)
    if array.ndim != 2 or not len(array) or not np.isfinite(array).all():
        raise ValueError("Expected a nonempty, finite two-dimensional feature matrix")
    return array


def _endpoints(targets, n_samples):
    event = targets["event"].to_numpy(dtype=bool)
    duration = targets["duration"].to_numpy(dtype=np.int32)
    if len(event) != n_samples or np.any(duration < 1):
        raise ValueError("Lifecycle endpoints must align with features and have positive durations")
    return event, duration


def _validate_curves(curves):
    if not np.isfinite(curves).all() or np.any((curves < 0) | (curves > 1)):
        raise ValueError("Survival probabilities must be finite and in [0, 1]")
    if np.any(np.diff(curves, axis=1) > 1e-10):
        raise ValueError("Survival probabilities must be non-increasing")


def predict_survival(bundle, x, model_name=None, categories=None):
    """Return one row of survival probabilities per article on bundle['weeks']."""
    x = _features(x)
    name = model_name or bundle["winner"]
    model, weeks = bundle["models"][name], bundle["weeks"]
    if name == "km":
        curves = np.broadcast_to(model, (len(x), len(weeks)))
    elif name == "km-category":
        if categories is None or len(categories) != len(x):
            raise ValueError("One category per row is required for the category KM baseline")
        fallback = model["global_curve"]
        curves = np.stack([model["category_curves"].get(key, fallback) for key in _category_keys(categories)])
    elif name == "rsf":
        transform = model["feature_bins"]
        if transform is not None:
            x = transform.transform(x)
        forest = model["estimator"]
        curves = _step_curves(forest.unique_times_, forest.predict_survival_function(x, return_array=True), weeks)
    elif name == "lgbm-hazard":
        curves = _hazard_curves(model, x, weeks)
    elif name == "neural-surv":
        curves = _neural_curves(model, x)
    else:
        raise ValueError(f"Unknown lifecycle model: {name}")
    _validate_curves(curves)
    return curves


def survival_medians(curves, weeks):
    """Return the first week at or below 0.5, or None within observed support."""
    curves, weeks = np.asarray(curves), np.asarray(weeks)
    if curves.ndim != 2 or len(weeks) != curves.shape[1] or not len(weeks):
        raise ValueError("Curves must have one probability per evaluation week")
    _validate_curves(curves)
    crossing = curves <= 0.5
    return [int(weeks[position]) if exists else None for position, exists in zip(crossing.argmax(axis=1), crossing.any(axis=1))]


def evaluate_lifecycle(bundle, x, targets, *, categories=None, model_names=None):
    """Compute C-index from common-grid survival and count comparable pairs."""
    from sksurv.metrics import concordance_index_censored

    x = _features(x)
    event, duration = _endpoints(targets, len(x))
    metrics = []
    names = model_names
    if names is None:
        names = [name for name in bundle["models"] if name != "km-category" or categories is not None]
    for name in names:
        start = perf_counter()
        curves = predict_survival(bundle, x, name, categories)
        c_index, concordant, discordant, tied_risk, tied_time = concordance_index_censored(
            event, duration, -curves.sum(axis=1, dtype=np.float64)
        )
        medians = survival_medians(curves, bundle["weeks"])
        metrics.append({
            "model": name,
            "n_samples": len(x),
            "n_events": int(event.sum()),
            "censored_pct": 100 * (1 - float(event.mean())),
            "c_index": float(c_index),
            "comparable_pairs": int(concordant + discordant + tied_risk),
            "tied_risk_pairs": int(tied_risk),
            "tied_time_pairs": int(tied_time),
            "median_beyond_grid_pct": 100 * sum(median is None for median in medians) / len(medians),
            "grid_max_week": int(bundle["weeks"][-1]),
            "evaluation_seconds": perf_counter() - start,
        })
    return metrics


def fit_lifecycle(train_x, train_targets, val_x, val_targets, *, train_categories=None, val_categories=None,
                  seed=42, settings=None):
    """Train on common articles and select on validation C-index only."""
    from lightgbm import LGBMClassifier
    from sklearn.preprocessing import KBinsDiscretizer
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv

    settings = settings or {}
    train_x, val_x = _features(train_x), _features(val_x)
    train_event, train_time = _endpoints(train_targets, len(train_x))
    val_event, val_time = _endpoints(val_targets, len(val_x))
    weeks = np.arange(1, int(train_time.max()) + 1, dtype=np.int32)
    bundle = {"models": {}, "weeks": weeks, "metrics": [], "model_details": {}}

    def record(name, model, params, library, start, **extra):
        bundle["models"][name] = model
        bundle["model_details"][name] = {
            "parameters": params,
            "library": library,
            "library_version": version(library),
            "fit_seconds": perf_counter() - start,
            "n_train": len(train_x),
            **extra,
        }
        row = evaluate_lifecycle(bundle, val_x, val_targets, categories=val_categories, model_names=[name])[0]
        row.update({"n_train": len(train_x), "fit_seconds": bundle["model_details"][name]["fit_seconds"]})
        bundle["metrics"].append(row)
        print(f"lifecycle {name}: validation C-index={row['c_index']:.6f}", flush=True)

    start = perf_counter()
    km_curve = _kaplan_meier(train_event, train_time, weeks)
    record("km", km_curve, {}, "scikit-survival", start)
    if train_categories is not None and val_categories is not None:
        if len(train_categories) != len(train_x):
            raise ValueError("One training category per article is required")
        start = perf_counter()
        categories = _category_km(train_event, train_time, weeks, train_categories)
        model = {"global_curve": km_curve, "category_curves": categories}
        record("km-category", model, {"categories": len(categories)}, "scikit-survival", start)

    print(f"lifecycle rsf: fitting {len(train_x):,} training articles", flush=True)
    start = perf_counter()
    params = {"n_estimators": 100, "min_samples_leaf": 20, "max_depth": 12, "n_jobs": 2, "random_state": seed}
    params.update(settings.get("rsf", {}))
    bins = settings.get("rsf_feature_bins")
    transform = None
    forest_x = train_x
    if bins is not None:
        # Bound the number of candidate log-rank cuts while retaining all articles.
        transform = KBinsDiscretizer(
            n_bins=bins, encode="ordinal", strategy="quantile",
            quantile_method="averaged_inverted_cdf", subsample=None,
        )
        forest_x = transform.fit_transform(train_x)
    rsf = RandomSurvivalForest(**params)
    rsf.fit(forest_x, Surv.from_arrays(train_event, train_time))
    record("rsf", {"estimator": rsf, "feature_bins": transform}, params, "scikit-survival", start,
           version=2 if bins else 1, ordinal_feature_bins=bins)

    print("lifecycle lgbm-hazard: expanding at-risk weeks", flush=True)
    start = perf_counter()
    params = {"n_estimators": 100, "objective": "binary", "n_jobs": 2, "random_state": seed, "verbosity": -1}
    params.update(settings.get("lgbm-hazard", {}))
    long_x, rows, time = _person_period(train_x, train_time)
    long_event = train_event[rows] & (time == train_time[rows])
    at_risk_rows = len(long_event)
    del rows, time
    if not long_event.any() or long_event.all():
        raise ValueError("Discrete hazard fitting requires both event and non-event intervals")
    hazard = LGBMClassifier(**params).fit(long_x, long_event.astype(np.uint8))
    del long_x, long_event
    record("lgbm-hazard", hazard, params, "lightgbm", start, at_risk_rows=at_risk_rows)

    print("lifecycle neural-surv: fitting masked discrete hazards", flush=True)
    start = perf_counter()
    params = {"width": 64, "learning_rate": 0.001, "max_epochs": 20, "patience": 3, "batch_size": 512}
    params.update(settings.get("neural-surv", {}))
    neural, detail = _neural_fit(train_x, train_event, train_time, val_x, val_event, val_time, weeks, seed, params)
    record("neural-surv", neural, params, "torch", start, **detail)

    candidates = [row for row in bundle["metrics"] if row["model"] != "km-category"]
    bundle["winner"] = max(candidates, key=lambda row: row["c_index"])["model"]
    return bundle
