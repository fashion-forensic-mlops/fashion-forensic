from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _ensure_monitoring_history() -> None:
    """Generate synthetic monitoring history once if no report artifacts exist yet."""
    cfg_path = ROOT_DIR / "configs" / "monitoring.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["monitoring"]

    history_path = ROOT_DIR / cfg["paths"]["history_jsonl"]
    if history_path.exists() and history_path.read_text(encoding="utf-8").strip():
        return

    from monitoring.run_monitoring import main as run_monitoring_main

    original_argv = sys.argv
    try:
        sys.argv = ["monitoring.run_monitoring", "--demo-synthetic"]
        run_monitoring_main()
    finally:
        sys.argv = original_argv


def main() -> None:
    _ensure_monitoring_history()
    from monitoring.dashboard import main as dashboard_main

    dashboard_main()


if __name__ == "__main__":
    main()
