from __future__ import annotations

from typing import Any


def evaluate_retraining_trigger(
    history: list[dict[str, Any]],
    baseline_val_wape: float,
    drift_share_threshold: float = 0.30,
    consecutive_drift_runs: int = 2,
    wape_degradation_threshold: float = 0.15,
) -> dict[str, Any]:
    """Evaluate whether model retraining should be triggered.

    Rules:
    1. `drift_share > drift_share_threshold` for `consecutive_drift_runs` consecutive runs, OR
    2. For H6 replay, `horizon_total_wape > baseline_val_wape * (1 + wape_degradation_threshold)`.
       Older/demo records without that field use `clean_rolling_wape` for compatibility.
    """
    if not history:
        return {
            "retrain": False,
            "reasons": [],
            "latest_drift_share": 0.0,
            "latest_clean_wape": None,
            "latest_horizon_wape": None,
            "wape_limit": baseline_val_wape * (1.0 + wape_degradation_threshold),
        }

    reasons: list[str] = []
    latest = history[-1]
    latest_drift = float(latest.get("drift_share", 0.0))
    latest_clean_wape = latest.get("clean_rolling_wape")
    uses_horizon_wape = "horizon_total_wape" in latest
    monitored_wape = latest.get("horizon_total_wape") if uses_horizon_wape else latest_clean_wape
    monitored_wape_label = "H6 total WAPE" if uses_horizon_wape else "Clean rolling WAPE"
    wape_limit = baseline_val_wape * (1.0 + wape_degradation_threshold)

    if len(history) >= consecutive_drift_runs:
        recent_runs = history[-consecutive_drift_runs:]
        if all(float(r.get("drift_share", 0.0)) > drift_share_threshold for r in recent_runs):
            reasons.append(
                f"Data/prediction drift_share > {drift_share_threshold:.2f} "
                f"for {consecutive_drift_runs} consecutive runs."
            )

    if monitored_wape is not None and float(monitored_wape) > wape_limit:
        reasons.append(
            f"{monitored_wape_label} ({float(monitored_wape):.4f}) degraded >= "
            f"{wape_degradation_threshold * 100:.0f}% above baseline ({baseline_val_wape:.4f}, limit={wape_limit:.4f})."
        )

    return {
        "retrain": len(reasons) > 0,
        "reasons": reasons,
        "latest_drift_share": latest_drift,
        "latest_clean_wape": float(latest_clean_wape) if latest_clean_wape is not None else None,
        "latest_horizon_wape": (
            float(monitored_wape) if uses_horizon_wape and monitored_wape is not None else None
        ),
        "wape_limit": wape_limit,
    }
