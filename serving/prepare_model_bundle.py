"""Assemble downloaded M4 candidates and local inference assets for serving."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from serving.model import WEIGHTS_NAME


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Required M4 bundle input is missing: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def build_bundle(args: argparse.Namespace) -> Path:
    output = args.output.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a new or empty output directory: {output}")
    if not args.sales_model_ref.strip() or not args.lifecycle_model_ref.strip():
        raise ValueError("Both explicit M4 model references are required.")

    targets = {
        "artifacts/sales-candidate.joblib": args.sales_candidate,
        "artifacts/lifecycle-candidate.joblib": args.lifecycle_candidate,
        "artifacts/input_output_schema.json": args.input_schema,
        "cache/visual_catalog.joblib": args.visual_catalog,
        f"cache/weights/{WEIGHTS_NAME}": args.resnet_weights,
    }
    resolved_sources = {
        relative: source.expanduser().resolve()
        for relative, source in targets.items()
    }
    missing = [str(source) for source in resolved_sources.values() if not source.is_file()]
    if missing:
        raise FileNotFoundError("Missing model bundle inputs:\n  - " + "\n  - ".join(missing))
    if any(source == output / relative for relative, source in resolved_sources.items()):
        raise ValueError("The output directory must not overwrite one of its source files.")

    output.mkdir(parents=True, exist_ok=True)
    for relative, source in resolved_sources.items():
        _copy(source, output / relative)

    manifest = {
        "format_version": 1,
        "sales_model_ref": args.sales_model_ref.strip(),
        "lifecycle_model_ref": args.lifecycle_model_ref.strip(),
        "files": {
            relative: sha256(output / relative)
            for relative in sorted(targets)
        },
    }
    manifest_path = output / "model_bundle.json"
    if manifest_path.exists():
        raise FileExistsError(f"Bundle manifest already exists: {manifest_path}")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales-candidate", type=Path, required=True)
    parser.add_argument("--lifecycle-candidate", type=Path, required=True)
    parser.add_argument("--input-schema", type=Path, required=True)
    parser.add_argument("--visual-catalog", type=Path, required=True)
    parser.add_argument("--resnet-weights", type=Path, required=True)
    parser.add_argument("--sales-model-ref", required=True)
    parser.add_argument("--lifecycle-model-ref", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build_bundle(args))


if __name__ == "__main__":
    main()
