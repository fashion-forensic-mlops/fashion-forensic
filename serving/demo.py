"""Streamlit demo UI for the FastAPI prediction service."""

from __future__ import annotations

import os
from datetime import date

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("FASHION_FORENSIC_API_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT_SECONDS = 180


st.set_page_config(page_title="Fashion Forensic", page_icon="👗", layout="wide")
st.title("Fashion Forensic")
st.caption("Early sales, lifecycle, and visual similarity from a product photo.")
st.info(
    "The current H6/W4 model supports image + first-sale date (Mode A). "
    "Mode B sales-history input is shown in the API contract but is not supported by this model."
)

try:
    health = requests.get(f"{API_URL}/health/ready", timeout=3)
    if health.ok:
        st.success(f"Prediction service ready · {health.json()['model_ref']}")
    else:
        st.warning("Prediction model is not ready. Restore the M4 bundle and restart the API.")
except requests.RequestException:
    st.warning("Cannot reach the prediction API. Start the service at " + API_URL + ".")

with st.form("prediction-form"):
    photo = st.file_uploader(
        "Product photo",
        type=["jpg", "jpeg", "png", "webp"],
        max_upload_size=8,
        help="JPEG, PNG, or WebP; maximum 8 MiB.",
    )
    first_sale_date = st.date_input(
        "First observed sale date",
        value=date(2020, 3, 7),
    )
    submitted = st.form_submit_button("Predict")

if photo is not None:
    st.image(photo, caption=photo.name, width=280)

if submitted:
    if photo is None:
        st.error("Choose a product photo first.")
    else:
        with st.spinner("Running the model bundle…"):
            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    files={"image": (photo.name, photo.getvalue(), photo.type or "application/octet-stream")},
                    data={"first_sale_date": first_sale_date.isoformat()},
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
            except requests.RequestException as exc:
                st.error(f"Prediction service request failed: {exc}")
            else:
                if not response.ok:
                    st.error(response.json().get("detail", "Prediction failed."))
                else:
                    result = response.json()
                    sales = result["sales"]
                    lifecycle = result["lifecycle"]
                    similarity = result["similarity"]

                    left, right = st.columns(2)
                    with left:
                        st.subheader("Six-week sales forecast")
                        st.metric("Total predicted units", f"{sales['total_units']:.2f}")
                        chart = pd.DataFrame(
                            {
                                "Week": [f"Week {week}" for week in range(1, 7)],
                                "Predicted units": sales["weekly_units"],
                            }
                        ).set_index("Week")
                        st.bar_chart(chart)
                        st.caption(f"Sales model: {sales['model']}")

                    with right:
                        st.subheader("Lifecycle estimate")
                        median = lifecycle["median_weeks"]
                        if median is None:
                            st.metric("Median lifespan", f"> {lifecycle['beyond_week']} weeks")
                        else:
                            st.metric("Median lifespan", f"{median} weeks")
                        st.caption(f"Lifecycle model: {lifecycle['model']}")
                        st.metric(
                            "Visual redundancy",
                            "Unavailable" if similarity["visual_redundancy_score"] is None
                            else f"{similarity['visual_redundancy_score']:.1f}/100",
                        )

                    st.subheader("Earlier similar products")
                    if similarity["matches"]:
                        st.dataframe(
                            pd.DataFrame(similarity["matches"]),
                            hide_index=True,
                            use_container_width=True,
                        )
                    else:
                        st.write("No earlier matching products were available for this date.")
