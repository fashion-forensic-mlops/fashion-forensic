"""Rebuild the original H6 validation and test inputs for the M6 handoff."""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .data import WEEK, StudyData, _horizon_versions, _id_digest, normalize_ids
from .experiment import ROOT, Experiment, read_json

HORIZON = 6
COHORTS = {"validation": ("reference", "2020-03-15", 8514), "test": ("replay", "2020-09-23", 8865)}
FEATURES_SHA256 = "83f70e6da6f68f840fdf198ef8ed7fcbe4db68707fa80ee62e472fbecc602fd4"
VALIDATION_IDS_SHA256 = "96f62c3e038b03d44995e514f448f614c1a97c11a96c8cb36434acc50adbf306"
PROCESSED_IMAGES = Path("data/processed/images")


def _h6_study(repo, audit):
    processed = repo / "data/processed"
    assigned = pd.read_parquet(
        processed / "article_splits.parquet",
        columns=["article_id", "product_code", "split", "birth_date"],
        filters=[("split", "in", list(COHORTS))],
    )
    assigned["article_id"] = normalize_ids(assigned["article_id"])
    assigned["birth_date"] = pd.to_datetime(assigned["birth_date"])
    if (assigned["article_id"].duplicated().any() or assigned["product_code"].isna().any()
            or assigned.groupby("product_code")["split"].nunique().gt(1).any()):
        raise ValueError("The validation and test article IDs and product codes must be disjoint.")
    articles = assigned.loc[assigned["birth_date"].notna()].rename(columns={"birth_date": "first_sale_date"})
    articles = articles.sort_values("article_id").reset_index(drop=True)
    observation = pd.read_parquet(
        repo / "data/interim/observation_boundaries.parquet", columns=["last_transaction_date"],
    )["last_transaction_date"]
    if len(observation) != 1 or pd.isna(observation.iloc[0]):
        raise ValueError("Expected one observed end date for the original panel.")
    cutoffs = {
        "validation": articles.loc[articles["split"].eq("test"), "first_sale_date"].min(),
        "test": pd.Timestamp(observation.iloc[0]) + pd.Timedelta(days=1),
    }
    filters = []
    for split, (_, expected_cutoff, _) in COHORTS.items():
        cutoff = cutoffs[split]
        audited = audit["data_audit"]["split_dates"][split]["label_cutoff_exclusive"]
        if cutoff != pd.Timestamp(expected_cutoff) or audited != expected_cutoff:
            raise ValueError(f"The {split} exclusive cutoff differs from the original H6 archive.")
        visible = articles["split"].eq(split) & articles["first_sale_date"].lt(cutoff)
        filters.append([
            ("article_id", "in", articles.loc[visible, "article_id"].astype("int64").tolist()),
            ("age_week", ">=", 0), ("age_week", "<", HORIZON),
            ("week_start", "<=", (cutoff - WEEK).date()),
        ])

    panel = pq.read_table(
        processed / "weekly_panel.parquet", filters=filters,
        columns=["article_id", "birth_date", "week_start", "age_week", "units_sold"],
    ).to_pandas(date_as_object=False)
    panel["article_id"] = normalize_ids(panel["article_id"])
    if panel.isna().any().any() or panel.duplicated(["article_id", "age_week"]).any():
        raise ValueError("The eligible panel contains missing values or duplicate article weeks.")
    linked = articles.set_index("article_id").loc[panel["article_id"]].reset_index(drop=True)
    monday = linked["first_sale_date"] - pd.to_timedelta(linked["first_sale_date"].dt.dayofweek, unit="D")
    weeks = monday + pd.to_timedelta(panel["age_week"] * 7, unit="D")
    if (not panel["birth_date"].eq(linked["first_sale_date"]).all()
            or not panel["week_start"].eq(weeks).all()
            or (panel["week_start"] + WEEK > linked["split"].map(cutoffs)).any()
            or (panel["units_sold"] < 0).any()
            or (panel.loc[panel["age_week"] == 0, "units_sold"] <= 0).any()):
        raise ValueError("The six-week sales panel violates the original split boundaries or sales calendar.")
    return StudyData(articles, panel, cutoffs, {})


def _archived_photo_paths(repo, archive, audit, article_ids):
    image_audit = audit["image_audit"]
    root = repo / PROCESSED_IMAGES
    archived_root = Path(image_audit["repo"]) / PROCESSED_IMAGES
    chunks = archive / "cache" / Path(image_audit["cache_directory"]).name
    paths = {}
    for chunk_index in range(image_audit["embedding_chunks"]):
        with np.load(chunks / f"{chunk_index:04d}.npz", allow_pickle=False) as chunk:
            ids = chunk["ids"]
            positions = [index for index, value in enumerate(ids) if str(value) in article_ids]
            if not positions:
                continue
            for article_id, kind, location in zip(ids[positions], chunk["kinds"][positions],
                                                   chunk["locations"][positions], strict=True):
                filename = f"{article_id}.jpg"
                if kind != "processed" or Path(location) != archived_root / filename or article_id in paths:
                    raise ValueError(f"Unexpected archived image source or repeated image for {article_id}.")
                paths[str(article_id)] = root / filename
    if set(paths) != article_ids:
        raise ValueError("The archived image metadata does not cover exactly the selected articles.")
    expected_filenames = {path.name for path in paths.values()}
    with os.scandir(root) as entries:
        available = {entry.name for entry in entries if entry.name in expected_filenames and entry.is_file()}
    if available != expected_filenames:
        raise FileNotFoundError(f"Missing {len(expected_filenames - available)} archived processed JPEG files.")
    return paths


def _handoff_frames(metadata, targets, photos):
    dates = metadata["first_sale_date"]
    ids = metadata.index.to_numpy(dtype=str)
    monday = dates - pd.to_timedelta(dates.dt.dayofweek, unit="D")
    dates_by_week = (np.repeat(monday.to_numpy(dtype="datetime64[D]"), HORIZON)
                     + np.tile(np.arange(HORIZON) * np.timedelta64(7, "D"), len(ids)))
    articles = pd.DataFrame({
        "article_id": ids, "first_sale_date": dates.dt.strftime("%Y-%m-%d").to_numpy(),
        "image_path": [str(photos[article_id]) for article_id in ids],
    })
    actuals = pd.DataFrame({
        "article_id": np.repeat(ids, HORIZON), "week_start": pd.DatetimeIndex(dates_by_week).strftime("%Y-%m-%d"),
        "units_sold": targets.ravel(),
    })
    return articles, actuals


def prepare_handoff(experiment, output, actuals_dir):
    output, actuals_dir = Path(output).resolve(), Path(actuals_dir).resolve()
    for root in (output, actuals_dir):
        if root.is_relative_to(experiment.repo):
            raise ValueError("Write H6 handoff files outside the source repository.")
    destinations = {
        split: (output / f"{name}_articles.csv", actuals_dir / f"{name}_actuals.csv")
        for split, (name, _, _) in COHORTS.items()
    }
    for paths in destinations.values():
        for path in paths:
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Use a fresh handoff path: {path}")
    archive = experiment.archive
    audit = read_json(archive / "audit.json")
    print("Verifying the archived DVC inputs and feature snapshot", flush=True)
    identity = _horizon_versions(experiment.repo, archive, audit)
    if identity["features_sha256"] != FEATURES_SHA256:
        raise ValueError("The archived H6 feature snapshot failed SHA-256 verification.")
    decision = read_json(archive / "horizon_decision.json")
    if decision["selected_horizon"] != HORIZON:
        raise ValueError("The frozen cohort must have six weeks.")
    expected = {
        "validation": decision["cohorts"]["validation"],
        "test": read_json(archive / "test_results.json")["sales_cohorts"]["test"],
    }
    print("Rebuilding archived H6 validation and held-out test targets", flush=True)
    study = _h6_study(experiment.repo, audit)
    prepared = joblib.load(archive / "cache/features.joblib")
    blocks, counts = experiment.sales_data(study, prepared, HORIZON, tuple(COHORTS))
    if counts != expected:
        raise ValueError(f"The reconstructed H6 cohorts differ from the archive: {counts}")
    source_dates = study.articles.set_index("article_id")["first_sale_date"]
    for split, (_, _, count) in COHORTS.items():
        _, targets, metadata = blocks[split]
        if (targets.shape != (count, HORIZON) or not metadata.index.is_unique
                or not metadata["split"].eq(split).all()
                or not metadata["first_sale_date"].eq(source_dates.loc[metadata.index]).all()):
            raise ValueError(f"The reconstructed H6 {split} metadata differs from the archived feature snapshot.")
    if _id_digest(blocks["validation"][2].index) != VALIDATION_IDS_SHA256:
        raise ValueError("The H6 validation roster differs from the verified original cohort.")

    print("Resolving the exact archived processed JPEGs", flush=True)
    ids = {str(article_id) for _, _, metadata in blocks.values() for article_id in metadata.index}
    photos = _archived_photo_paths(experiment.repo, archive, audit, ids)
    output.mkdir(parents=True, exist_ok=True)
    actuals_dir.mkdir(parents=True, exist_ok=True)
    summary = {"horizon": HORIZON, "dvc_lock_sha256": identity["dvc_lock_sha256"],
               "features_sha256": identity["features_sha256"], "cohorts": {}}
    for split, (articles_path, actuals_path) in destinations.items():
        _, targets, metadata = blocks[split]
        articles, actuals = _handoff_frames(metadata, targets, photos)
        articles.to_csv(articles_path, index=False, mode="x")
        actuals.to_csv(actuals_path, index=False, mode="x")
        summary["cohorts"][split] = {
            "articles_csv": str(articles_path), "actuals_csv": str(actuals_path),
            "articles": len(articles), "weekly_actuals": len(actuals),
            "cutoff_exclusive": study.cutoffs[split].date().isoformat(),
            "processed_images": len(articles), "zero_sales_weeks": int((targets == 0).sum()),
            "actual_total_units": int(targets.sum()), "article_ids_sha256": _id_digest(metadata.index),
        }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Directory for the two article rosters.")
    parser.add_argument("--actuals-dir", required=True, type=Path, help="Directory for temporary weekly actuals.")
    args = parser.parse_args(argv)
    repo = Path(os.environ.get("FASHION_FORENSIC_REPO", ROOT)).expanduser().resolve()
    experiment = Experiment(repo / "configs/coldstart_h12.yaml")
    print(json.dumps(prepare_handoff(experiment, args.output, args.actuals_dir), indent=2))


if __name__ == "__main__":
    main()
