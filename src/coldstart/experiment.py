"""Run the experiment stages against the original read-only data."""

import argparse
import hashlib
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "coldstart.yaml"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, default=str, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def save_artifact(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(data, temporary, compress=3)
    temporary.replace(path)


def data_provenance(repo):
    tracked = [
        "weekly_panel.parquet", "article_splits.parquet", "article_lifecycle_labels.parquet",
        "article_processed_image_mapping.parquet", "images",
    ]
    lock_path = repo / "dvc.lock"
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    versions = {}
    for stage in lock["stages"].values():
        for output in stage.get("outs", []):
            name = Path(output["path"]).name
            if name not in tracked or not output["path"].startswith("data/processed/"):
                continue
            path = repo / output["path"]
            actual_md5 = None
            if path.is_file():
                with path.open("rb") as stream:
                    actual_md5 = hashlib.file_digest(stream, "md5").hexdigest()
            versions[name] = {
                "dvc_md5": output.get("md5"),
                "local_md5": actual_md5,
                "matches_lockfile": actual_md5 == output.get("md5") if actual_md5 else None,
            }
    revision = subprocess.run(
        ["git", "--git-dir", str(repo / ".git"), "rev-parse", "HEAD"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {"git_sha": revision, "dvc_lock_sha256": sha256(lock_path), "outputs": versions}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Experiment:
    def __init__(self, config_path=CONFIG_PATH):
        self.config_path = Path(config_path)
        if not self.config_path.is_absolute():
            self.config_path = ROOT / self.config_path
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.repo = Path(os.environ.get("FASHION_FORENSIC_REPO", ROOT)).expanduser().resolve()
        raw_name = "h-and-m-personalized-fashion-recommendations"
        local = self.repo / "data/raw"
        sources = [local, local / raw_name, self.repo.parent.parent / raw_name]
        self.raw = next((folder for folder in sources if (folder / "images").is_dir()), None)
        if self.raw is None:
            self.raw = next((p.with_suffix(".zip") for p in sources if p.with_suffix(".zip").is_file()), local)
        if "FASHION_FORENSIC_RAW" in os.environ:
            self.raw = Path(os.environ["FASHION_FORENSIC_RAW"]).expanduser().resolve()
        self.output = (self.repo / self.config["output"]).resolve()
        self.archive = (self.repo / "reports/coldstart").resolve()
        self.validation_only = self.config.get("validation_only", False)
        self.cache = self.output / "cache"
        self.artifacts = self.output / "artifacts"
        self.seed = self.config["seed"]
        self.jobs = self.config["model_jobs"]

    def study(self):
        self._guard_legacy_write()
        from .data import load_data

        return load_data(self.repo, self.raw)

    def prepare(self, study):
        self._guard_legacy_write()
        from .features import FeatureTransform, extract_embeddings

        provenance = data_provenance(self.repo)
        plan = {
            "data": provenance,
            "pca_components": self.config["pca_components"],
            "seed": self.seed,
        }
        prep_path = self.output / "audit.json"
        features_path = self.cache / "features.joblib"
        catalog_path = self.cache / "visual_catalog.joblib"
        self.check_plan()
        if prep_path.exists() and features_path.exists() and catalog_path.exists():
            if read_json(prep_path)["preparation"] != plan:
                raise RuntimeError("Source data or preparation settings changed. Use a fresh output directory.")
            return joblib.load(features_path)

        embeddings = extract_embeddings(
            study.articles, self.repo, self.raw, self.cache, batch_size=self.config["image_batch_size"],
        )
        articles = study.articles.set_index("article_id").loc[embeddings.frame.index].copy()
        dates = articles["first_sale_date"]
        train = ((articles["split"] == "train") & (dates < study.cutoffs["train"])).to_numpy()
        transform = FeatureTransform.fit(
            embeddings.matrix[train], dates[train], n_components=self.config["pca_components"], seed=self.seed,
        )
        tabular = pd.DataFrame(transform.transform(embeddings.matrix, dates), index=articles.index)
        save_artifact(features_path, {"articles": articles, "x": tabular, "transform": transform})

        self.make_catalog(articles, embeddings)
        write_json(prep_path, {
            "preparation": plan, "data_audit": study.audit, "image_audit": embeddings.audit,
            "pca_fit_articles": int(train.sum()),
        })
        return joblib.load(features_path)

    def make_catalog(self, articles, embeddings):
        self._guard_legacy_write()
        from .similarity import VisualCatalog

        if self.config["similarity"]["reference_split"] != "train":
            raise ValueError("The approved reference split for this experiment is train")
        references = articles["split"].eq("train").to_numpy()
        metadata = articles.loc[references, ["first_sale_date"]].join(
            embeddings.frame[["image_source", "image_path"]], how="left",
        ).reset_index()
        catalog = VisualCatalog(metadata, embeddings.matrix[references], self.config["similarity"]["top_k"])
        save_artifact(self.cache / "visual_catalog.joblib", catalog)
        return catalog

    def check_plan(self):
        self._guard_legacy_write()
        plan = {k: v for k, v in self.config.items() if k not in {"wandb", "sales"}}
        plan["sales"] = {k: v for k, v in self.config["sales"].items() if k != "selected_horizon"}
        path = self.output / "experiment_plan.json"
        if path.exists() and read_json(path) != plan:
            raise RuntimeError("Experiment settings changed. Use a fresh output directory.")
        if not path.exists():
            write_json(path, plan)

    def sales_data(self, study, prepared, horizon, splits):
        from .data import sales_targets

        article_ids = prepared["articles"].index
        cohort = replace(study, articles=study.articles.loc[study.articles["split"].isin(splits)])
        targets = sales_targets(cohort, horizon)
        blocks, counts = {}, {}
        for split in splits:
            split_ids = study.articles.loc[study.articles["split"] == split, "article_id"]
            complete = targets.index.intersection(split_ids, sort=False)
            ids = complete.intersection(article_ids, sort=False)
            counts[split] = {
                "articles_in_split": len(split_ids),
                "complete_label_window": len(complete),
                "used": len(ids),
                "excluded_incomplete_window": len(split_ids) - len(complete),
                "excluded_without_image": len(complete) - len(ids),
            }
            if not len(ids):
                raise ValueError(f"Empty {split} cohort for {horizon} weeks")
            blocks[split] = prepared["x"].loc[ids].to_numpy(), targets.loc[ids].to_numpy(), prepared["articles"].loc[ids]
        return blocks, counts

    def run_horizon(self, *, allow_fit=False):
        from .horizon import study_horizons
        from .sales import validate_horizons

        candidates = validate_horizons(self.config["sales"]["horizon_candidates"])
        if self.output == self.archive:
            if allow_fit:
                raise PermissionError("The original experiment is read-only.")
            rows = pd.read_csv(self.archive / "horizon_validation.csv")
            if tuple(rows.horizon) != candidates:
                raise ValueError("Archived horizons and configuration differ.")
            print("LOADED historical comparison from the frozen archive")
            return rows, read_json(self.archive / "horizon_decision.json")
        if not self.validation_only or not self.output.is_relative_to((self.repo / "reports").resolve()):
            raise ValueError("Use a separate validation-only output under reports/.")
        if self.archive in self.output.parents or self.output in self.archive.parents:
            raise ValueError("A new experiment must be disjoint from the archive.")
        return study_horizons(self, candidates, allow_fit=allow_fit)

    def _guard_legacy_write(self):
        if self.validation_only or self.output == self.archive or self.archive in self.output.parents:
            raise PermissionError("Historical training, test and archive writes are disabled.")

    def selected_horizon(self):
        decision = read_json(self.output / "horizon_decision.json")
        horizon = self.config["sales"]["selected_horizon"]
        if horizon is None or decision["selected_horizon"] != horizon:
            raise RuntimeError("Run the horizon stage before model training")
        return horizon

    def run_sales(self):
        self._guard_legacy_write()
        from .sales import fit_sales

        self.check_plan()
        horizon = self.selected_horizon()
        path = self.artifacts / "sales-validation.joblib"
        comparison = self.output / "sales_validation.csv"
        if path.exists():
            saved = joblib.load(path)
        else:
            study = self.study()
            prepared = self.prepare(study)
            blocks, counts = self.sales_data(study, prepared, horizon, ("train", "validation"))
            train_x, train_y, train_articles = blocks["train"]
            val_x, val_y, val_articles = blocks["validation"]
            winner, models, results = fit_sales(
                train_x, train_y, val_x, val_y,
                train_categories=train_articles.get("product_group_name"),
                val_categories=val_articles.get("product_group_name"), seed=self.seed, n_jobs=self.jobs,
            )
            saved = {"winner": winner, "models": models, "metrics": results, "cohorts": counts}
            save_artifact(path, saved)
        saved["metrics"].to_csv(comparison, index=False)
        return saved["metrics"], saved["winner"], saved["cohorts"]

    def lifecycle_data(self, study, prepared, splits):
        from .lifecycle import build_lifecycle_targets

        blocks, audit = {}, {}
        for split in splits:
            labels, counts = build_lifecycle_targets(
                study.panel, study.articles, study.cutoffs, split=split,
                include_observed_partial_week=split == "test" and study.audit.get("last_transaction_date") is not None,
            )
            ids = labels.index.intersection(prepared["articles"].index, sort=False)
            eligible = len(labels)
            labels = labels.loc[ids]
            audit[split] = counts | {
                "without_image": eligible - len(ids),
                "used": len(ids), "events_used": int(labels["event"].sum()),
                "percent_censored_used": float(100 * (1 - labels["event"].mean())),
            }
            metadata = prepared["articles"].loc[ids]
            blocks[split] = prepared["x"].loc[ids].to_numpy(), labels, metadata.get("product_group_name")
        return blocks, audit

    def run_lifecycle(self):
        self._guard_legacy_write()
        from .lifecycle import fit_lifecycle

        self.check_plan()
        self.selected_horizon()
        path = self.artifacts / "lifecycle-validation.joblib"
        comparison = self.output / "lifecycle_validation.csv"
        if path.exists():
            saved = joblib.load(path)
        else:
            study = self.study()
            prepared = self.prepare(study)
            blocks, counts = self.lifecycle_data(study, prepared, ("train", "validation"))
            train_x, train_y, train_category = blocks["train"]
            val_x, val_y, val_category = blocks["validation"]
            saved = fit_lifecycle(
                train_x, train_y, val_x, val_y, train_categories=train_category,
                val_categories=val_category, seed=self.seed,
                settings={"rsf_feature_bins": self.config["lifecycle"].get("rsf_feature_bins")},
            )
            saved["cohorts"] = counts
            save_artifact(path, saved)
        results = pd.DataFrame(saved["metrics"])
        results.to_csv(comparison, index=False)
        return results, saved["winner"], saved["cohorts"]

    def evaluate_test(self):
        """Compatibility reader. Absence of an archive must never trigger scoring."""
        if self.validation_only:
            raise PermissionError("No test stage exists for validation-only studies.")
        return read_json(self.archive / "test_results.json")

    def validate_similarity(self):
        self._guard_legacy_write()
        stats_path = self.output / "similarity_validation.json"
        query_path = self.cache / "similarity_query.json"
        if stats_path.exists() and query_path.exists():
            return read_json(stats_path), read_json(query_path)

        prepared = joblib.load(self.cache / "features.joblib")
        study = self.study()
        from .features import extract_embeddings

        embeddings = extract_embeddings(
            study.articles, self.repo, self.raw, self.cache, batch_size=self.config["image_batch_size"],
        )
        catalog = joblib.load(self.cache / "visual_catalog.joblib")
        if len(catalog.references) != int(prepared["articles"]["split"].eq("train").sum()):
            catalog = self.make_catalog(prepared["articles"], embeddings)
        articles = prepared["articles"].join(embeddings.frame[["image_source", "image_path"]])
        in_validation = (articles["split"] == "validation") & (articles["first_sale_date"] < study.cutoffs["validation"])
        validation = articles.loc[in_validation].sort_index()
        positions = embeddings.frame.index.get_indexer(validation.index)
        started = perf_counter()
        counts = catalog.validation_counts(
            embeddings.matrix[positions], validation["first_sale_date"], validation.index.to_numpy(),
        )
        durations = []
        sample = np.linspace(0, len(validation) - 1, num=min(64, len(validation)), dtype=int)
        for position in sample:
            article_id = validation.index[position]
            row = validation.iloc[position]
            query_started = perf_counter()
            query = embeddings.matrix[positions[position]]
            match = catalog.search(query, row["first_sale_date"], article_id)
            durations.append(1000 * (perf_counter() - query_started))
            if len(match["matches"]) != counts[position]:
                raise AssertionError("Batch and single-query retrieval disagree")
        stats = {
            "queries": len(counts), "reference_articles": len(catalog.references),
            "coverage_pct": float(100 * np.mean(np.asarray(counts) > 0)),
            "mean_matches": float(np.mean(counts)), "full_top5_pct": float(100 * np.mean(np.asarray(counts) == 5)),
            "median_latency_ms": float(np.median(durations)), "p95_latency_ms": float(np.percentile(durations, 95)),
            "latency_sample_size": len(durations),
            "runtime_seconds": perf_counter() - started,
        }
        example = validation.iloc[0].copy()
        example_id = validation.index[0]
        raw_image = self.raw / "images" / example_id[:3] / f"{example_id}.jpg"
        if raw_image.is_file():
            example["image_source"] = "raw_folder"
            example["image_path"] = str(raw_image)
        query = {
            "query_article": example_id,
            "query_image": {
                "image_source": example["image_source"], "image_path": example["image_path"],
                "first_sale_date": str(example["first_sale_date"].date()),
            },
        }
        write_json(query_path, query)
        write_json(stats_path, stats)
        return stats, query

    def similarity_demo(self):
        self._guard_legacy_write()
        from .similarity import ProductPredictor

        stats, query = self.validate_similarity()
        example_path = self.output / "example_output.json"
        if example_path.exists():
            return stats, read_json(example_path)["prediction"]
        predictor = ProductPredictor(self.output, self.repo)
        image_details = query["query_image"]
        with self.image_file(image_details) as image:
            prediction = predictor.predict_product(image, image_details["first_sale_date"])
        write_json(example_path, {**query, "prediction": prediction})
        return stats, prediction

    def image_file(self, row):
        from .similarity import open_reference_image

        return open_reference_image(row, self.raw)

    def consolidate(self):
        self._guard_legacy_write()
        records = []
        for stage in ("horizon", "sales", "lifecycle"):
            rows = pd.read_csv(self.output / f"{stage}_validation.csv")
            if stage == "horizon":
                rows["model"] = "lgbm"
            rows["task"] = stage
            rows["split"] = "validation"
            records.append(rows)
        test = read_json(self.output / "test_results.json")
        for stage in ("sales", "lifecycle"):
            records.append(pd.DataFrame(test[stage]).assign(task=stage, split="test"))
        records.append(pd.DataFrame([read_json(self.output / "similarity_validation.json")]).assign(
            task="similarity", split="validation", model="resnet18-top5",
        ))
        metrics = pd.concat(records, ignore_index=True)
        organization = ["task", "split", "model"]
        metrics[organization + metrics.columns.difference(organization, sort=False).tolist()].to_csv(
            self.output / "metrics.csv", index=False,
        )
        return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["horizon"])
    parser.add_argument("--config", default=CONFIG_PATH, type=Path)
    parser.add_argument("--fit", action="store_true", help="Allow first fit of the new horizon study only.")
    args = parser.parse_args()
    comparison, decision = Experiment(args.config).run_horizon(allow_fit=args.fit)
    print(comparison[["horizon", "wape_total_pct", "selected"]].to_string(index=False))
    print(decision["reason"])


if __name__ == "__main__":
    main()
