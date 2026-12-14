"""Load the frozen M4 predictor from a mounted model bundle."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_NAME = "resnet18-f37072fd.pth"
MANIFEST_NAME = "model_bundle.json"


def _configured_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_manifest(model_dir: Path, manifest_path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read model bundle manifest: {manifest_path}") from exc
    if manifest.get("format_version") != 1:
        raise RuntimeError("Unsupported production bundle manifest version.")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise RuntimeError("The production bundle manifest has no file checksums.")
    expected_files = {
        "artifacts/sales-candidate.joblib",
        "artifacts/lifecycle-candidate.joblib",
        "artifacts/input_output_schema.json",
        "cache/visual_catalog.joblib",
        f"cache/weights/{WEIGHTS_NAME}",
    }
    if not expected_files.issubset(files):
        raise RuntimeError("The production bundle manifest does not cover every required model file.")
    root = model_dir.resolve()
    for relative, expected in files.items():
        relative_path = Path(relative)
        path = (root / relative_path).resolve()
        if relative_path.is_absolute() or ".." in relative_path.parts or not path.is_relative_to(root):
            raise RuntimeError("The production bundle manifest contains an unsafe file path.")
        if not path.is_file() or _sha256(path) != expected:
            raise RuntimeError(f"Production bundle checksum failed for {relative}.")
    for key in ("sales_model_ref", "lifecycle_model_ref"):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise RuntimeError(f"The production bundle manifest is missing {key}.")
    return manifest


def load_predictor() -> tuple[Any, str]:
    """Load the combined archive or the separately versioned M4 candidates.

    Large model artifacts, the visual catalog and ResNet weights are deployment
    inputs. They are intentionally not copied into the source repository/image.
    """
    repository = _configured_path("FASHION_FORENSIC_REPO", PROJECT_ROOT)
    model_dir = _configured_path(
        "FASHION_FORENSIC_MODEL_DIR", repository / "reports" / "coldstart"
    )
    environment = os.environ.get("FASHION_FORENSIC_ENV", "development").lower()
    sales_ref = os.environ.get("FASHION_FORENSIC_SALES_MODEL_REF", "").strip()
    lifecycle_ref = os.environ.get("FASHION_FORENSIC_LIFECYCLE_MODEL_REF", "").strip()
    production = environment in {"production", "prod"}

    if production and (not sales_ref or not lifecycle_ref):
        raise RuntimeError(
            "Production requires FASHION_FORENSIC_SALES_MODEL_REF and "
            "FASHION_FORENSIC_LIFECYCLE_MODEL_REF to identify the registered "
            "model versions used to build the mounted bundle."
        )

    combined = model_dir / "artifacts" / "candidate.joblib"
    sales = model_dir / "artifacts" / "sales-candidate.joblib"
    lifecycle = model_dir / "artifacts" / "lifecycle-candidate.joblib"
    manifest_path = model_dir / MANIFEST_NAME
    required = [
        model_dir / "artifacts" / "input_output_schema.json",
        model_dir / "cache" / "visual_catalog.joblib",
        model_dir / "cache" / "weights" / WEIGHTS_NAME,
        repository / "configs" / "images.yaml",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    has_pair = sales.is_file() and lifecycle.is_file()
    if production and not has_pair:
        missing.append(
            "both registered candidate files "
            f"{sales} and {lifecycle} (production does not accept the local combined archive)"
        )
    elif not combined.is_file() and not has_pair:
        missing.append(
            f"{combined} or both {sales} and {lifecycle}"
        )
    if production and not manifest_path.is_file():
        missing.append(str(manifest_path))
    if missing:
        joined = "\n  - ".join(missing)
        raise RuntimeError(
            "The M4 inference bundle is incomplete. Restore the trusted model "
            "artifacts, image schema, visual catalog and ResNet weights. Missing:\n"
            f"  - {joined}"
        )

    manifest = _verify_manifest(model_dir, manifest_path) if manifest_path.is_file() else None
    if production:
        if manifest["sales_model_ref"] != sales_ref:
            raise RuntimeError("Sales model ref does not match the mounted production bundle.")
        if manifest["lifecycle_model_ref"] != lifecycle_ref:
            raise RuntimeError("Lifecycle model ref does not match the mounted production bundle.")

    source = repository / "src"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

    from coldstart.similarity import ProductPredictor

    if has_pair:
        import joblib

        predictor = ProductPredictor.from_candidates(
            joblib.load(sales),
            joblib.load(lifecycle),
            model_dir,
            repository,
        )
    else:
        predictor = ProductPredictor(model_dir, repository)

    if manifest:
        model_ref = (
            f"sales={manifest['sales_model_ref']}; "
            f"lifecycle={manifest['lifecycle_model_ref']}"
        )
    elif production:
        model_ref = f"sales={sales_ref}; lifecycle={lifecycle_ref}"
    else:
        model_ref = "local-unregistered-bundle"
    return predictor, model_ref
