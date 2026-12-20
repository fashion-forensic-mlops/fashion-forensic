from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yaml

from monitoring.drift_and_performance import load_history_jsonl
from monitoring.retraining_trigger import evaluate_retraining_trigger


def main() -> None:
    st.set_page_config(page_title="Fashion Forensic - M6 Monitoring", layout="wide")
    st.title("Fashion Forensic — M6 Monitoring & Retraining Dashboard")

    cfg_path = Path(os.environ.get("M6_MONITORING_CONFIG", "configs/monitoring.yaml"))
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["monitoring"]

    history_path = Path(cfg["paths"]["history_jsonl"])
    html_path = Path(cfg["paths"]["latest_drift_html"])
    history = load_history_jsonl(history_path)

    if not history:
        st.warning("No monitoring history found. Run `python -m monitoring.run_monitoring --demo-synthetic` first.")
        return

    df = pd.DataFrame(history)
    decision = evaluate_retraining_trigger(
        history=history,
        baseline_val_wape=float(cfg["baseline_val_wape"]),
        drift_share_threshold=float(cfg["drift_share_threshold"]),
        consecutive_drift_runs=int(cfg["consecutive_drift_runs"]),
        wape_degradation_threshold=float(cfg["wape_degradation_threshold"]),
    )

    latest = history[-1]
    latest_wape = (
        latest.get("horizon_total_wape")
        if "horizon_total_wape" in latest
        else latest.get("clean_rolling_wape")
    )
    wape_label = "H6 Total WAPE" if "horizon_total_wape" in latest else "Clean Weekly WAPE"
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Latest Week", latest["week_label"])
    col2.metric(wape_label, f"{latest_wape:.4f}" if latest_wape is not None and pd.notna(latest_wape) else "N/A")
    col3.metric("Drift Share", f"{latest['drift_share']:.2%}")
    if "prediction_match_rate" in latest:
        col4.metric("Prediction Match", f"{latest['prediction_match_rate']:.1%}")
    col5.metric("Retrain Triggered", "YES" if decision["retrain"] else "NO")

    if decision["retrain"]:
        st.error("Retraining Triggered:\n- " + "\n- ".join(decision["reasons"]))
    else:
        st.success("Model is within monitoring thresholds.")

    st.subheader("Weekly WAPE Diagnostics: Clean vs Raw")
    wape_df = df[["week_label", "clean_rolling_wape", "raw_rolling_wape"]].set_index("week_label")
    st.line_chart(wape_df)

    if "horizon_total_wape" in df.columns:
        horizon_df = df.loc[df["horizon_total_wape"].notna(), ["week_label", "horizon_total_wape"]]
        if not horizon_df.empty:
            horizon_df = horizon_df.set_index("week_label")
            horizon_df["m4_validation_baseline"] = float(cfg["baseline_val_wape"])
            st.subheader("H6 Article Total WAPE vs M4 Validation Baseline")
            st.line_chart(horizon_df)

    st.subheader("Weekly Drift Share")
    st.bar_chart(df[["week_label", "drift_share"]].set_index("week_label"))

    st.subheader("Known Limitations Filter Summary")
    st.dataframe(df[["week_label", "total_rows", "clean_rows", "limitation_rows", "covid_rows", "stockout_rows"]])

    if html_path.exists():
        st.subheader("Latest Evidently Drift Report")
        components.html(html_path.read_text(encoding="utf-8"), height=700, scrolling=True)


if __name__ == "__main__":
    main()
