"""
Streamlit Web App - Groundwater Level Prediction & Borewell Suitability Assessment
Final Year Major Project (Research-Level Upgrade)

Loads best_model_v2.pkl (feature-engineered model).
For lag features: estimates using dataset averages per location (user does not input lag values).
"""

import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

# Project paths
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
MODEL_V2_PATH = PROJECT_ROOT / "models" / "best_model_v2.pkl"
FEATURE_IMPORTANCE_PATH = PROJECT_ROOT / "plots" / "feature_importance.png"

@st.cache_resource
def load_model_v2():
    """
    Load the saved best_model_v2 (feature-engineered) and metadata.
    Returns (model, feature_columns, encoders, location_lookup, basin_sub_lookup, fallbacks) or (None, ...) on error.
    """
    if not MODEL_V2_PATH.exists():
        st.error(
            "Model not found. Please run `python main.py` from the project root first "
            "to train and save the model (best_model_v2.pkl)."
        )
        return None, None, None, None, None, None

    with open(MODEL_V2_PATH, "rb") as f:
        data = pickle.load(f)

    return (
        data["model"],
        data.get("feature_columns", []),
        data.get("encoders", {}),
        data.get("location_lookup", {}),
        data.get("basin_sub_lookup", {}),
        data.get("fallbacks", {}),
    )


def estimate_features_for_location(latitude, longitude, location_lookup, basin_sub_lookup, fallbacks, encoders):
    """
    Estimate lag features and basin/sub_basin encoding using dataset averages per location.
    User only provides lat/long; we look up or fallback to global means.
    """
    lat_r = round(latitude, 1)
    lon_r = round(longitude, 1)
    key = (lat_r, lon_r)

    prev1 = fallbacks.get("previous_level_1", 0)
    prev2 = fallbacks.get("previous_level_2", 0)
    roll3 = fallbacks.get("rolling_mean_3", 0)
    level_diff = fallbacks.get("level_diff", 0)

    if key in location_lookup:
        entry = location_lookup[key]
        prev1 = entry.get("previous_level_1") if entry.get("previous_level_1") is not None else prev1
        prev2 = entry.get("previous_level_2") if entry.get("previous_level_2") is not None else prev2
        roll3 = entry.get("rolling_mean_3") if entry.get("rolling_mean_3") is not None else roll3

    basin_enc = 0
    sub_enc = 0
    if key in basin_sub_lookup:
        basin_val = basin_sub_lookup[key].get("basin")
        sub_val = basin_sub_lookup[key].get("sub_basin")
        try:
            if basin_val and "basin" in encoders:
                basin_enc = encoders["basin"].transform([basin_val])[0]
        except Exception:
            pass
        try:
            if sub_val and "sub_basin" in encoders:
                sub_enc = encoders["sub_basin"].transform([sub_val])[0]
        except Exception:
            pass

    return {
        "level_diff": level_diff,
        "basin_encoded": basin_enc,
        "sub_basin_encoded": sub_enc,
        "previous_level_1": prev1,
        "previous_level_2": prev2,
        "rolling_mean_3": roll3,
    }


def assess_borewell_suitability(depth):
    """
    Borewell suitability based on predicted depth (meters):
    - depth ≤ 3  → Highly Suitable
    - 3 < depth ≤ 8 → Moderate
    - depth > 8  → Not Recommended
    """
    if depth is None or (isinstance(depth, float) and (pd.isna(depth) or depth < 0)):
        return "Invalid", "Invalid depth value", "#888888"
    if depth <= 3:
        return "Highly Suitable", "Shallow water table – ideal for borewell installation.", "#28a745"
    if depth <= 8:
        return "Moderate", "Moderate depth – borewell feasible with standard equipment.", "#ffc107"
    return "Not Recommended", "Deep water table – high drilling cost; consider alternatives.", "#dc3545"


def main():
    st.set_page_config(
        page_title="Groundwater Prediction & Borewell Suitability",
        page_icon="💧",
        layout="centered"
    )

    st.title("💧 Groundwater Level Prediction & Borewell Suitability")
    st.markdown(
        "*AI-Based Spatio-Temporal Groundwater Level Prediction (Research-Level Feature-Engineered Model)*"
    )
    st.divider()

    model, feature_columns, encoders, location_lookup, basin_sub_lookup, fallbacks = load_model_v2()
    if model is None:
        return

    # Input section
    st.subheader("Enter Location and Time")
    col1, col2 = st.columns(2)

    with col1:
        latitude = st.number_input(
            "Latitude",
            min_value=6.0,
            max_value=38.0,
            value=20.59,
            step=0.01,
            help="Indian territory roughly 8°N–37°N"
        )
        longitude = st.number_input(
            "Longitude",
            min_value=68.0,
            max_value=98.0,
            value=78.96,
            step=0.01,
            help="Indian territory roughly 68°E–97°E"
        )

    with col2:
        year = st.number_input("Year", min_value=2010, max_value=2030, value=2026, step=1)
        month = st.number_input("Month", min_value=1, max_value=12, value=6, step=1)

    if st.button("Predict Groundwater Depth & Suitability", type="primary"):
        # Estimate lag features from dataset averages per location (no manual input needed)
        extra = estimate_features_for_location(
            latitude, longitude, location_lookup, basin_sub_lookup, fallbacks, encoders
        )

        input_df = pd.DataFrame([{
            "latitude": latitude,
            "longitude": longitude,
            "year": year,
            "month": month,
            "level_diff": extra["level_diff"],
            "basin_encoded": extra["basin_encoded"],
            "sub_basin_encoded": extra["sub_basin_encoded"],
            "previous_level_1": extra["previous_level_1"],
            "previous_level_2": extra["previous_level_2"],
            "rolling_mean_3": extra["rolling_mean_3"],
        }])

        input_df = input_df[[c for c in feature_columns if c in input_df.columns]]

        predicted_depth = model.predict(input_df)[0]
        category, description, color = assess_borewell_suitability(predicted_depth)

        st.divider()
        st.subheader("Results")

        st.metric("Predicted Groundwater Depth", f"{predicted_depth:.2f} meters")

        st.markdown("**Borewell Suitability**")
        st.markdown(
            f'<span style="color: {color}; font-size: 1.2em; font-weight: bold;">{category}</span>',
            unsafe_allow_html=True
        )
        st.info(description)

    # Top Influential Features section
    st.divider()
    st.subheader("Top Influential Features")
    if FEATURE_IMPORTANCE_PATH.exists():
        st.image(str(FEATURE_IMPORTANCE_PATH), use_container_width=True)
        st.caption("Feature importance from Random Forest (best_model_v2). Higher values indicate stronger influence on predictions.")
    else:
        st.info("Run `python main.py` to generate the feature importance plot.")

    st.divider()
    st.caption(
        "Based on CGWB data. Depth = meters below ground level. "
        "Suitability: ≤3m Highly Suitable, 3–8m Moderate, >8m Not Recommended. "
        "Lag features are estimated from dataset averages per location."
    )


if __name__ == "__main__":
    main()
