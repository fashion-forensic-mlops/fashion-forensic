"""Read the team's H&M outputs without changing the original data or split."""

import json
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

SPLITS = ("train", "validation", "test")
WEEK = pd.Timedelta(days=7)
ID_DTYPE = pd.StringDtype(storage="pyarrow")


@dataclass
class StudyData:
    articles: pd.DataFrame
    panel: pd.DataFrame
    cutoffs: dict
    audit: dict


def normalize_ids(values):
    ids = pd.Series(values, dtype=ID_DTYPE).str.zfill(10)
    if ids.isna().any() or not ids.str.fullmatch(r"[0-9]{10}").all():
        raise ValueError("Article IDs must be numeric with at most ten digits.")
    return ids


def _read_categories(repo, raw_root):
    columns = ["article_id", "product_group_name"]
    path = repo / "data/raw/articles.csv"
    if not path.is_file() and raw_root is not None and raw_root.is_dir():
        path = raw_root / "articles.csv"
    archive_path = None
    if raw_root is not None:
        if raw_root.is_file():
            archive_path = raw_root
        elif raw_root.with_suffix(".zip").is_file():
            archive_path = raw_root.with_suffix(".zip")
    if path.is_file():
        categories = pd.read_csv(path, usecols=columns, dtype={"article_id": ID_DTYPE})
    elif archive_path is not None:
        with ZipFile(archive_path) as archive:
            matches = [name for name in archive.namelist() if PurePosixPath(name).name == "articles.csv"]
            if not matches:
                return None
            if len(matches) > 1:
                raise ValueError("The raw ZIP contains multiple articles.csv files.")
            with archive.open(matches[0]) as handle:
                categories = pd.read_csv(handle, usecols=columns, dtype={"article_id": ID_DTYPE})
    else:
        return None
    categories["article_id"] = normalize_ids(categories["article_id"])
    return categories


def load_articles(repo, raw_root=None):
    """Build the reference rows and report excluded IDs and duplicate image mappings."""
    repo = Path(repo)
    raw_root = Path(raw_root) if raw_root is not None else None
    root = repo / "data/processed"
    split_columns = ["article_id", "product_code", "birth_date", "split"]
    splits = pd.read_parquet(root / "article_splits.parquet", columns=split_columns)
    splits["article_id"] = normalize_ids(splits["article_id"])
    splits["birth_date"] = pd.to_datetime(splits["birth_date"])
    if splits["article_id"].duplicated().any():
        raise ValueError("The team split contains duplicate article IDs.")
    unfamiliar = set(splits["split"].dropna().unique()) - {*SPLITS, "unassigned"}
    if splits["split"].isna().any() or unfamiliar:
        raise ValueError(f"Unexpected team split labels {unfamiliar}.")
    group_split_counts = splits.groupby("product_code", dropna=False)["split"].nunique()
    if splits["product_code"].isna().any() or (group_split_counts > 1).any():
        raise ValueError("Each valid product code must belong to exactly one team split.")

    ages = pd.read_parquet(
        root / "weekly_panel.parquet",
        columns=["article_id", "birth_date", "week_start", "units_sold"],
        filters=[("age_week", "=", 0)],
    )
    ages["article_id"] = normalize_ids(ages["article_id"])
    ages["birth_date"] = pd.to_datetime(ages["birth_date"])
    ages["week_start"] = pd.to_datetime(ages["week_start"])
    expected_start = ages["birth_date"] - pd.to_timedelta(ages["birth_date"].dt.dayofweek, unit="D")
    if (ages["week_start"] != expected_start).any() or (ages["units_sold"] <= 0).any():
        raise ValueError("Age zero must be the calendar week containing the first observed sale.")
    scheduled = splits.loc[splits["split"].isin(SPLITS)]
    compared = scheduled.merge(
        ages[["article_id", "birth_date"]], on="article_id", validate="one_to_one",
        how="left", suffixes=("_split", ""),
    )
    if not compared["birth_date"].equals(compared["birth_date_split"]):
        raise ValueError("Team split and weekly panel disagree on first observed sales.")
    articles = compared.loc[compared["birth_date"].notna()].drop(columns="birth_date_split")
    articles = articles.rename(columns={"birth_date": "first_sale_date"})

    image_columns = ["article_id", "processed_image_path"]
    mapping = pd.read_parquet(root / "article_processed_image_mapping.parquet", columns=image_columns)
    mapping["article_id"] = normalize_ids(mapping["article_id"])
    duplicate_ids = mapping.loc[mapping["article_id"].duplicated(keep=False), "article_id"].nunique()
    mapping = mapping.drop_duplicates()
    # Ambiguous mappings are resolved only through the canonical filename or the raw dataset.
    mapping = mapping.loc[~mapping["article_id"].duplicated(keep=False)]
    articles = articles.merge(mapping, on="article_id", how="left", validate="one_to_one")

    categories = _read_categories(repo, raw_root)
    if categories is not None:
        articles = articles.merge(categories, on="article_id", how="left", validate="one_to_one")
    else:
        articles["product_group_name"] = pd.NA
    audit = {
        "team_split_rows": {split: int(count) for split, count in splits["split"].value_counts().items()},
        "unassigned_excluded": int((splits["split"] == "unassigned").sum()),
        "without_observed_sales_excluded": int(compared["birth_date"].isna().sum()),
        "mapping_duplicate_article_ids": int(duplicate_ids),
        "processed_mapping_missing": int(articles["processed_image_path"].isna().sum()),
        "category_column": "product_group_name" if categories is not None else None,
        "category_missing": int(articles["product_group_name"].isna().sum()),
    }
    return articles.sort_values("article_id", ignore_index=True), audit


def _observation_bounds(repo, panel):
    path = repo / "data/interim/observation_boundaries.parquet"
    latest_week = panel["week_start"].max()
    if path.is_file():
        timestamps = pd.read_parquet(path).iloc[0]
        last_transaction = pd.Timestamp(timestamps["last_transaction_date"])
        last_complete = pd.Timestamp(timestamps["last_complete_week"])
        cutoff_week = last_transaction - pd.Timedelta(days=last_transaction.dayofweek)
        expected = cutoff_week if last_transaction.dayofweek == 6 else cutoff_week - WEEK
        if last_complete != expected or cutoff_week != latest_week:
            raise ValueError("The observed transaction dates disagree with the weekly panel calendar.")
        return last_complete, last_transaction, "observation_boundaries.parquet"

    with (repo / "configs/forecasting.yaml").open(encoding="utf-8") as handle:
        observation = yaml.safe_load(handle)["forecasting"]["observation"]
    last_complete = pd.Timestamp(observation["last_complete_week"])
    if latest_week != pd.Timestamp(observation["partial_final_week"]) or last_complete + WEEK != latest_week:
        raise ValueError("Without observation boundaries, the configured final partial week must match the panel.")
    return last_complete, None, "forecasting.yaml verified against panel; transaction day unavailable"


def load_data(repo, raw_root=None):
    """Load compact targets, verify the calendar, and define exclusive label cutoffs."""
    repo = Path(repo)
    root = repo / "data/processed"
    articles, audit = load_articles(repo, raw_root)
    dates = ("birth_week", "week_start")
    panel_table = pq.read_table(
        root / "weekly_panel.parquet",
        columns=["article_id", *dates, "age_week", "units_sold"],
    )
    ids = pc.utf8_lpad(pc.cast(panel_table["article_id"], pa.string()), 10, "0")
    panel = panel_table.drop_columns(["article_id"]).to_pandas(date_as_object=False)
    panel.insert(0, "article_id", pd.Series(ids, dtype=ID_DTYPE))
    del panel_table
    if panel[["article_id", "week_start", "age_week", "units_sold"]].isna().any().any():
        raise ValueError("The weekly panel contains missing IDs or labels.")
    if panel.duplicated(["article_id", "age_week"]).any():
        raise ValueError("The weekly panel contains duplicate article-age rows.")
    if (panel["week_start"] != panel["birth_week"] + pd.to_timedelta(panel["age_week"] * 7, unit="D")).any():
        raise ValueError("A weekly panel row disagrees with its article-age calendar.")
    last_complete, last_transaction, boundary_basis = _observation_bounds(repo, panel)
    dates_by_split = articles.groupby("split")["first_sale_date"].agg(["min", "max"])
    if not set(SPLITS) <= set(dates_by_split.index):
        raise ValueError("Each team split must include products with observed sales.")
    test_cutoff = last_transaction + pd.Timedelta(days=1) if last_transaction is not None else last_complete + WEEK
    cutoffs = {
        "train": dates_by_split.loc["validation", "min"],
        "validation": dates_by_split.loc["test", "min"],
        "test": test_cutoff,
    }
    if not cutoffs["train"] < cutoffs["validation"] < cutoffs["test"]:
        raise ValueError("The observed split dates must be chronological.")

    names = (
        "weekly_panel.parquet", "article_splits.parquet", "article_lifecycle_labels.parquet",
        "article_processed_image_mapping.parquet",
    )
    with (repo / "dvc.lock").open(encoding="utf-8") as handle:
        stages = yaml.safe_load(handle)["stages"]
    dvc_md5 = {
        entry["path"]: entry["md5"] for stage in stages.values() for entry in stage.get("outs", [])
    }
    content = {}
    for name in names:
        relative = f"data/processed/{name}"
        with (root / name).open("rb") as handle:
            actual = file_digest(handle, "md5").hexdigest()
        expected = dvc_md5.get(relative)
        content[relative] = {"local_md5": actual, "dvc_lock_md5": expected, "matches_lock": actual == expected}
    content["data/processed/images"] = {"dvc_lock_md5": dvc_md5.get("data/processed/images")}

    audit["data_versions"] = content
    audit["panel_rows"] = len(panel)
    zero_sales = panel["units_sold"] == 0
    audit["panel_zero_sales_rows"] = int(zero_sales.sum())
    audit["zero_sales_complete_calendar_rows"] = int((zero_sales & (panel["week_start"] <= last_complete)).sum())
    audit["last_complete_week"] = last_complete.date().isoformat()
    audit["last_transaction_date"] = last_transaction.date().isoformat() if last_transaction is not None else None
    audit["observation_boundary_basis"] = boundary_basis
    audit["split_dates"] = {}
    for split, cutoff in cutoffs.items():
        dates_in_split = articles.loc[articles["split"] == split, "first_sale_date"]
        audit["split_dates"][split] = {
            "articles_with_sales": len(dates_in_split),
            "earliest_first_sale": dates_in_split.min().date().isoformat(),
            "latest_first_sale": dates_in_split.max().date().isoformat(),
            "label_cutoff_exclusive": cutoff.date().isoformat(),
            "first_sale_on_or_after_cutoff": int((dates_in_split >= cutoff).sum()),
        }
    return StudyData(articles, panel, cutoffs, audit)


def sales_targets(study, horizon):
    """Return consecutive observed targets indexed by ID, keeping genuine zero sales."""
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("A positive integer forecast horizon is required.")
    panel = study.panel
    eligible = panel.loc[panel["age_week"].between(0, horizon - 1)]
    eligible = eligible.merge(study.articles[["article_id", "split"]], on="article_id")
    closes = eligible["week_start"] + WEEK
    cutoffs = eligible["split"].map(study.cutoffs)
    eligible = eligible.loc[closes <= cutoffs]
    targets = eligible.pivot(index="article_id", columns="age_week", values="units_sold")
    targets = targets.reindex(columns=range(horizon)).dropna(how="any")
    return targets.astype("uint32")


@dataclass(frozen=True)
class HorizonInputs:
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    val_groups: np.ndarray
    train_ids: np.ndarray
    val_ids: np.ndarray
    audit: dict
    identity: dict


def _digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return file_digest(stream, algorithm).hexdigest()


def _id_digest(ids):
    return sha256("\n".join(ids).encode("ascii")).hexdigest()


def _horizon_versions(repo, archive, audit):
    """Validate the DVC outputs and original image pipeline used to create the cached features."""
    from torchvision.models import ResNet18_Weights

    lock_path = repo / "dvc.lock"
    stages = yaml.safe_load(lock_path.read_text(encoding="utf-8"))["stages"]
    tracked = {item["path"]: item["md5"] for stage in stages.values() for item in stage.get("outs", [])}
    original = audit["preparation"]["data"]["outputs"]
    versions = {}
    for name in ("weekly_panel.parquet", "article_splits.parquet", "article_processed_image_mapping.parquet"):
        relative = f"data/processed/{name}"
        # Opaque file hashing checks the DVC snapshot without deserializing a single test label.
        digest = _digest(repo / relative, "md5")
        if digest != tracked[relative] or digest != original[name]["local_md5"]:
            raise ValueError(f"The archived and local DVC versions disagree for {relative}.")
        versions[name] = digest

    images = audit["image_audit"]
    versions["images"] = tracked["data/processed/images"]
    if versions["images"] != images["dvc_image_directory"]:
        raise ValueError("The image DVC snapshot has changed since feature extraction.")
    image_dir = repo / "data/processed/images"
    original_dir = str(Path(images["repo"]) / "data/processed/images")
    if image_dir.is_dir() and original_dir in images:
        status = image_dir.stat()
        if [status.st_size, status.st_mtime_ns] != images[original_dir]:
            raise ValueError("The processed image inventory changed after the archived extraction.")
    encoder = images["encoder"]
    weights = ResNet18_Weights.DEFAULT
    weights_digest = _digest(archive / "cache/weights" / Path(weights.url).name)
    image_config = yaml.safe_load((repo / "configs/images.yaml").read_text(encoding="utf-8"))["images"]
    if (encoder["model"] != "resnet18" or encoder["weights"] != weights.name
            or encoder["weights_sha256"] != weights_digest or encoder["transform"] != repr(weights.transforms())
            or encoder["image_config"] != image_config or encoder["output_dim"] != 512):
        raise ValueError("The archived ResNet18 image transform or weights do not match the configured features.")
    return {
        "dvc_lock_sha256": _digest(lock_path),
        "dvc_outputs_md5": versions,
        "features_sha256": _digest(archive / "cache/features.joblib"),
        "feature_code_sha256": _digest(repo / "src/coldstart/features.py"),
        "weights_sha256": weights_digest,
        "encoder_transform": encoder["transform"],
        "image_config": image_config,
    }


def _horizon_panel(repo, maximum, audit):
    """Filter the parquet scan itself by authorized IDs, product age and completed calendar weeks."""
    root = repo / "data/processed"
    columns = ["article_id", "product_code", "birth_date", "split"]
    assigned = pd.read_parquet(
        root / "article_splits.parquet", columns=columns, filters=[("split", "in", ["train", "validation"])],
    )
    assigned["article_id"] = normalize_ids(assigned["article_id"])
    assigned["birth_date"] = pd.to_datetime(assigned["birth_date"])
    if assigned["article_id"].duplicated().any() or assigned["product_code"].isna().any():
        raise ValueError("Horizon articles need unique IDs and product codes.")
    if assigned.groupby("product_code")["split"].nunique().gt(1).any():
        raise ValueError("A product_code crosses the train and validation splits.")
    observed = assigned.loc[assigned["birth_date"].notna()].rename(columns={"birth_date": "first_sale_date"})
    articles = observed.set_index("article_id").sort_index()
    split_config = yaml.safe_load((repo / "configs/splits.yaml").read_text(encoding="utf-8"))["splits"]
    cutoffs = {
        "train": articles.loc[articles["split"] == "validation", "first_sale_date"].min(),
        "validation": pd.Timestamp(split_config["validation_end"]) + pd.Timedelta(days=1),
    }
    calendar = audit["data_audit"]["split_dates"]
    filters = []
    for split, cutoff in cutoffs.items():
        if cutoff != pd.Timestamp(calendar[split]["label_cutoff_exclusive"]):
            raise ValueError(f"Changed {split} cutoff invalidates the archived feature cohort.")
        visible = articles["split"].eq(split) & (articles["first_sale_date"] < cutoff)
        ids = articles.index[visible].astype("int64").tolist()
        if not ids:
            raise ValueError(f"Empty {split} horizon cohort.")
        filters.append([
            ("article_id", "in", ids), ("age_week", ">=", 0), ("age_week", "<", maximum),
            ("week_start", "<=", (cutoff - WEEK).date()),
        ])
    panel = pq.read_table(
        root / "weekly_panel.parquet", filters=filters,
        columns=["article_id", "birth_date", "week_start", "age_week", "units_sold"],
    ).to_pandas(date_as_object=False)
    panel["article_id"] = normalize_ids(panel["article_id"])
    if panel.isna().any().any() or panel.duplicated(["article_id", "age_week"]).any():
        raise ValueError("The horizon panel contains missing labels or repeated article ages.")
    linked = articles.loc[panel["article_id"]].reset_index(drop=True)
    if not panel["birth_date"].eq(linked["first_sale_date"]).all():
        raise ValueError("The panel and team split disagree on the first observed sale.")
    starts = panel["birth_date"] - pd.to_timedelta(panel["birth_date"].dt.dayofweek, unit="D")
    expected = starts + pd.to_timedelta(panel["age_week"] * 7, unit="D")
    if not panel["week_start"].eq(expected).all() or not panel["age_week"].between(0, maximum - 1).all():
        raise ValueError("A horizon age is outside the consecutive calendar from week zero.")
    if (panel["week_start"] + WEEK > linked["split"].map(cutoffs)).any():
        raise ValueError("A horizon label extends beyond its split boundary.")
    if (panel["units_sold"] < 0).any() or (panel.loc[panel["age_week"] == 0, "units_sold"] <= 0).any():
        raise ValueError("Sales must be nonnegative and week zero must contain the first sale.")
    return assigned, StudyData(articles.reset_index(), panel, cutoffs, {})


def _checked_horizon_features(archive, study, audit):
    """Confirm the archived training population and reproduce the saved projections without fitting."""
    saved = joblib.load(archive / "cache/features.joblib")
    metadata, features, transform = saved["articles"], saved["x"], saved["transform"]
    pca = transform.pca
    images = audit["image_audit"]
    if not metadata.index.is_unique or not metadata.index.equals(features.index):
        raise ValueError("Feature rows and archived image IDs have different order or duplicates.")
    if len(features) != images["valid_embeddings"] or features.shape[1] != pca.n_components_ + 4:
        raise ValueError("Archived feature dimensions or image coverage have changed.")
    articles = study.articles.set_index("article_id")
    visible = articles["first_sale_date"] < articles["split"].map(study.cutoffs)
    active = articles.loc[visible]
    selected = active.index.intersection(features.index, sort=False)
    verified = active.loc[selected]
    original = metadata.loc[selected]
    for field in ("split", "product_code", "first_sale_date"):
        if not original[field].eq(verified[field]).all():
            raise ValueError(f"The cached feature row has mismatched {field}.")
    is_train = verified["split"].eq("train").to_numpy()
    n_train = int(is_train.sum())
    plan = audit["preparation"]
    if (pca.n_samples_ != n_train or audit["pca_fit_articles"] != n_train
            or pca.n_components_ != plan["pca_components"] or pca.random_state != plan["seed"]):
        raise ValueError("The archived PCA does not match the pre-validation training population.")

    # The archive may have moved as a unit. Resolve its chunk directory from the current archive.
    chunks = archive / "cache" / Path(images["cache_directory"]).name
    embeddings = np.empty((len(selected), pca.n_features_in_), dtype=np.float32)
    seen = np.zeros(len(selected), dtype=bool)
    offset = 0
    for i in range(images["embedding_chunks"]):
        with np.load(chunks / f"{i:04d}.npz", allow_pickle=False) as chunk:
            ids = chunk["ids"][chunk["kinds"] != "missing"]
            if not np.array_equal(ids, features.index[offset:offset + len(ids)].to_numpy()):
                raise ValueError(f"The image and feature order differs in embedding chunk {i}.")
            offset += len(ids)
            positions = selected.get_indexer(ids)
            keep = positions >= 0
            embeddings[positions[keep]] = chunk["matrix"][keep]
            seen[positions[keep]] = True
    if offset != len(features) or not seen.all() or not np.isfinite(embeddings).all():
        raise ValueError("Image embeddings are incomplete or invalid.")
    if not np.allclose(embeddings[is_train].mean(axis=0), pca.mean_, atol=2e-5, rtol=1e-5):
        raise ValueError("The PCA mean differs from the archived pre-validation training embeddings.")
    projection = transform.transform(embeddings, verified["first_sale_date"])
    cached = features.loc[selected]
    if not np.isfinite(projection).all() or not np.allclose(projection, cached.to_numpy(), atol=5e-5, rtol=1e-5):
        raise ValueError("The saved features do not match the IDs, dates and embedding transform.")
    return cached, {
        "pca_fit_articles": n_train,
        "pca_fit_ids_sha256": _id_digest(selected[is_train]),
        "pca_components": int(pca.n_components_),
        "pca_seed": int(pca.random_state),
    }


def load_horizon_inputs(repo, archive, maximum=12):
    """Read one complete train/validation cohort at a single maximum horizon, without writing to the archive."""
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
        raise ValueError("The maximum horizon must be a positive integer.")
    repo, archive = Path(repo), Path(archive)
    audit = json.loads((archive / "audit.json").read_text(encoding="utf-8"))
    identity = _horizon_versions(repo, archive, audit)
    assigned, study = _horizon_panel(repo, maximum, audit)
    features, pca_info = _checked_horizon_features(archive, study, audit)
    identity.update(pca_info)
    identity["maximum"] = maximum
    identity["data_code_sha256"] = _digest(Path(__file__))
    articles = study.articles.set_index("article_id")
    targets = sales_targets(study, maximum)
    earlier = {n: sales_targets(study, n).index for n in (1, 6) if n < maximum}
    audit = {"age_weeks": list(range(maximum)), "pca": pca_info, "label_splits": list(study.cutoffs)}
    blocks = {}
    for split, cutoff in study.cutoffs.items():
        original = assigned.loc[assigned["split"] == split]
        observed = articles.loc[articles["split"] == split]
        complete = observed.index.intersection(targets.index, sort=False)
        ids = complete.intersection(features.index, sort=False)
        if not len(ids):
            raise ValueError(f"No image-covered {split} articles have {maximum} complete weeks.")
        x = features.loc[ids].to_numpy(dtype=np.float32)
        y = targets.loc[ids].to_numpy(dtype=np.float64)
        groups = observed.loc[ids, "product_code"]
        blocks[split] = x, y, ids.to_numpy(dtype=str), groups.to_numpy()
        n_groups = int(groups.nunique())
        identity[f"{split}_ids_sha256"] = _id_digest(ids)
        lost = {}
        for n, earlier_ids in earlier.items():
            base = observed.index.intersection(earlier_ids, sort=False).intersection(features.index, sort=False)
            base_groups = int(observed.loc[base, "product_code"].nunique())
            lost[str(n)] = {
                "articles": len(base), "groups": base_groups,
                "lost_articles": len(base) - len(ids), "lost_groups": base_groups - n_groups,
                "coverage_lost_pct": 100 * (1 - len(ids) / len(base)),
            }
        audit[split] = {
            "label_cutoff_exclusive": cutoff.date().isoformat(),
            "articles_in_split": len(original), "articles_with_sales": len(observed),
            "groups_in_split": int(original["product_code"].nunique()),
            "complete_label_window": len(complete), "used": len(ids), "groups_used": n_groups,
            "product_groups": n_groups,
            "excluded_no_sale_date": len(original) - len(observed),
            "excluded_incomplete_window": len(observed) - len(complete),
            "excluded_without_image": len(complete) - len(ids),
            "image_coverage_pct": 100 * len(ids) / len(complete),
            "coverage_of_observed_pct": 100 * len(ids) / len(observed),
            "earlier_horizons": lost,
            "zero_unit_weeks": int((y == 0).sum()),
            "partial_first_weeks": int(observed.loc[ids, "first_sale_date"].dt.dayofweek.ne(0).sum()),
        }
    train_x, train_y, train_ids, _ = blocks["train"]
    val_x, val_y, val_ids, val_groups = blocks["validation"]
    return HorizonInputs(train_x, train_y, val_x, val_y, val_groups, train_ids, val_ids, audit, identity)
