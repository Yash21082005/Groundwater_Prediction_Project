"""
AI-Based Spatio-Temporal Groundwater Level Prediction and Borewell Suitability Assessment System
Final Year Major Project - Main Training and Model Building Script (Research-Level Upgrade)

This script:
- Loads CGWB groundwater dataset
- Applies research-level feature engineering (categorical encoding, lag features)
- Trains baseline and upgraded Random Forest models
- Compares performance (old vs new R²)
- Saves best_model.pkl (baseline) and best_model_v2.pkl (feature-engineered)
- Generates feature importance plot
"""

import shutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
from pathlib import Path

# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
DOWNLOADS_PATH = Path.home() / "Downloads" / "cgwb-changes-in-depth-to-water-level.csv"
DATASET_PATH = DATA_DIR / "cgwb-changes-in-depth-to-water-level.csv"

TEST_SIZE = 0.2
RANDOM_STATE = 42

# Baseline feature columns (original model)
BASELINE_FEATURES = ["latitude", "longitude", "year", "month"]

# V2 feature columns (research-level engineered)
V2_FEATURES = [
    "latitude",
    "longitude",
    "year",
    "month",
    "level_diff",
    "basin_encoded",
    "sub_basin_encoded",
    "previous_level_1",
    "previous_level_2",
    "rolling_mean_3",
]

BOREWELL_SUITABILITY = {
    "highly_suitable": (0, 3),
    "moderate": (3, 8),
    "not_recommended": (8, float("inf")),
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def ensure_dataset_available():
    """Ensures the dataset exists in data/ folder. Copies from Downloads if not found."""
    if not DATASET_PATH.exists() and DOWNLOADS_PATH.exists():
        print("Copying dataset from Downloads to data/ folder...")
        shutil.copy(DOWNLOADS_PATH, DATASET_PATH)
        print("Dataset copied successfully.")
    elif not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH} or {DOWNLOADS_PATH}. "
            "Please place cgwb-changes-in-depth-to-water-level.csv in the data/ folder."
        )


def get_target_column(df):
    """Returns the correct target column name (currentlevel or currentlev)."""
    if "currentlevel" in df.columns:
        return "currentlevel"
    if "currentlev" in df.columns:
        return "currentlev"
    raise ValueError("Target column 'currentlevel' or 'currentlev' not found in dataset.")


def assess_borewell_suitability(depth):
    """Assess borewell suitability based on predicted groundwater depth (meters)."""
    if pd.isna(depth) or depth < 0:
        return "Invalid", "Invalid depth value"
    if depth <= 3:
        return "Highly Suitable", "Shallow water table - Ideal for borewell installation"
    if depth <= 8:
        return "Moderate", "Moderate depth - Borewell feasible with standard equipment"
    return "Not Recommended", "Deep water table - High drilling cost, consider alternatives"


# =============================================================================
# DATA LOADING AND PREPROCESSING (BASELINE)
# =============================================================================

def load_and_preprocess_baseline(df, target_col):
    """
    Prepares baseline features (latitude, longitude, year, month).
    Used for old vs new R² comparison.
    """
    X_baseline = df[BASELINE_FEATURES].copy()
    y = df[target_col].copy()
    return X_baseline, y


# =============================================================================
# FEATURE ENGINEERING (RESEARCH-LEVEL)
# =============================================================================

def load_raw_data():
    """Load raw dataset and perform initial cleaning (before feature engineering)."""
    print("\n" + "=" * 60)
    print("STEP 1: Loading and Initial Preprocessing")
    print("=" * 60)

    df = pd.read_csv(DATASET_PATH)
    print(f"Loaded {len(df):,} records from dataset.")

    target_col = get_target_column(df)
    print(f"Target variable: {target_col}")

    # Convert date to datetime
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    # Drop rows with missing dates, target, coordinates, basin, sub_basin, level_diff
    required = ["date", "year", "month", target_col, "latitude", "longitude", "basin", "sub_basin", "level_diff"]
    df = df.dropna(subset=[c for c in required if c in df.columns])

    # Remove invalid coordinates (India)
    df = df[(df["latitude"] >= 6) & (df["latitude"] <= 38)]
    df = df[(df["longitude"] >= 68) & (df["longitude"] <= 98)]

    # Clip extreme outliers in target
    q_low = df[target_col].quantile(0.01)
    q_high = df[target_col].quantile(0.99)
    df = df[(df[target_col] >= q_low) & (df[target_col] <= q_high)]

    print(f"After initial cleaning: {len(df):,} records.")
    return df, target_col


def encode_categorical(df, target_col):
    """
    Encode basin and sub_basin using LabelEncoder.
    Returns (df with encoded columns, basin_encoder, sub_basin_encoder).
    """
    basin_enc = LabelEncoder()
    sub_basin_enc = LabelEncoder()

    # Fit on non-null values; handle unseen by fitting on combined unique
    df["basin_encoded"] = basin_enc.fit_transform(df["basin"].astype(str))
    df["sub_basin_encoded"] = sub_basin_enc.fit_transform(df["sub_basin"].astype(str))

    return df, basin_enc, sub_basin_enc


def create_lag_features(df, target_col):
    """
    Sort by station_name and date, then create lag features per station:
    - previous_level_1: 1-step lag of currentlevel
    - previous_level_2: 2-step lag of currentlevel
    - rolling_mean_3: rolling mean of last 3 observations
    """
    df = df.sort_values(["station_name", "date"]).reset_index(drop=True)

    df["previous_level_1"] = df.groupby("station_name")[target_col].shift(1)
    df["previous_level_2"] = df.groupby("station_name")[target_col].shift(2)
    df["rolling_mean_3"] = df.groupby("station_name")[target_col].transform(
        lambda x: x.shift(1).rolling(window=3, min_periods=1).mean()
    )

    return df


def build_location_lookup(df, target_col):
    """
    Build lookup for lag features and basin/sub_basin by location (rounded lat/long) for inference.
    Returns (lookup dict, basin_sub_basin lookup, fallbacks).
    """
    df_loc = df.copy()
    df_loc["lat_r"] = df_loc["latitude"].round(1)
    df_loc["lon_r"] = df_loc["longitude"].round(1)

    agg = df_loc.groupby(["lat_r", "lon_r"]).agg(
        previous_level_1=("previous_level_1", "mean"),
        previous_level_2=("previous_level_2", "mean"),
        rolling_mean_3=("rolling_mean_3", "mean"),
        basin=("basin", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0]),
        sub_basin=("sub_basin", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0]),
    ).reset_index()

    lookup = {}
    basin_sub_lookup = {}
    for _, row in agg.iterrows():
        key = (float(row["lat_r"]), float(row["lon_r"]))
        lookup[key] = {
            "previous_level_1": float(row["previous_level_1"]) if pd.notna(row["previous_level_1"]) else None,
            "previous_level_2": float(row["previous_level_2"]) if pd.notna(row["previous_level_2"]) else None,
            "rolling_mean_3": float(row["rolling_mean_3"]) if pd.notna(row["rolling_mean_3"]) else None,
        }
        basin_sub_lookup[key] = {"basin": str(row["basin"]), "sub_basin": str(row["sub_basin"])}

    fallback_prev1 = df["previous_level_1"].mean()
    fallback_prev2 = df["previous_level_2"].mean()
    fallback_roll = df["rolling_mean_3"].mean()

    return lookup, basin_sub_lookup, fallback_prev1, fallback_prev2, fallback_roll


def apply_feature_engineering(df, target_col):
    """
    Full feature engineering pipeline:
    1. Encode basin, sub_basin
    2. Add level_diff as feature
    3. Create lag features (previous_level_1, previous_level_2, rolling_mean_3)
    4. Drop rows with NaN after lag creation
    Returns (df_eng, encoders, location_lookup, fallbacks).
    """
    print("\n" + "=" * 60)
    print("STEP 2: Feature Engineering")
    print("=" * 60)

    df, basin_enc, sub_basin_enc = encode_categorical(df, target_col)
    print("  - Encoded basin and sub_basin (LabelEncoder)")

    # level_diff already in dataset
    if "level_diff" not in df.columns:
        df["level_diff"] = 0
    print("  - Added level_diff as input feature")

    df = create_lag_features(df, target_col)
    print("  - Created lag features: previous_level_1, previous_level_2, rolling_mean_3")

    before_drop = len(df)
    df = df.dropna(subset=V2_FEATURES)
    dropped = before_drop - len(df)
    print(f"  - Dropped {dropped:,} rows with NaN after lag creation. Final: {len(df):,} records.")

    # Build location lookup for inference (app)
    loc_lookup, basin_sub_lookup, fb_prev1, fb_prev2, fb_roll = build_location_lookup(df, target_col)
    global_mean_level_diff = df["level_diff"].mean()

    encoders = {"basin": basin_enc, "sub_basin": sub_basin_enc}
    fallbacks = {
        "previous_level_1": fb_prev1,
        "previous_level_2": fb_prev2,
        "rolling_mean_3": fb_roll,
        "level_diff": global_mean_level_diff,
    }

    return df, encoders, loc_lookup, basin_sub_lookup, fallbacks


# =============================================================================
# VISUALIZATIONS
# =============================================================================

def create_visualizations(df, target_col):
    """Creates distribution and trend visualizations."""
    print("\n" + "=" * 60)
    print("STEP 3: Creating Visualizations")
    print("=" * 60)

    plots_dir = PROJECT_ROOT / "plots"
    plots_dir.mkdir(exist_ok=True)

    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")

    # 1. Distribution of groundwater level
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df[target_col].dropna(), bins=50, color="#2E86AB", edgecolor="white", alpha=0.8)
    ax.set_xlabel("Groundwater Depth (meters below ground level)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Distribution of Groundwater Level (Depth to Water Table)", fontsize=14, fontweight="bold")
    ax.axvline(df[target_col].median(), color="#E94F37", linestyle="--", linewidth=2,
               label=f"Median: {df[target_col].median():.2f}m")
    ax.legend()
    plt.tight_layout()
    dist_path = plots_dir / "groundwater_level_distribution.png"
    plt.savefig(dist_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {dist_path}")

    # 2. Year vs groundwater trend
    yearly_avg = df.groupby("year")[target_col].agg(["mean", "median", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(yearly_avg["year"], yearly_avg["mean"], marker="o", linewidth=2, markersize=6, color="#2E86AB", label="Mean Depth")
    ax.plot(yearly_avg["year"], yearly_avg["median"], marker="s", linewidth=2, markersize=5, color="#E94F37", linestyle="--", label="Median Depth")
    ax.fill_between(yearly_avg["year"], yearly_avg["mean"] - yearly_avg["std"], yearly_avg["mean"] + yearly_avg["std"], alpha=0.2, color="#2E86AB")
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Groundwater Depth (meters)", fontsize=12)
    ax.set_title("Temporal Trend: Year vs Groundwater Level (Depth to Water Table)", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    trend_path = plots_dir / "year_vs_groundwater_trend.png"
    plt.savefig(trend_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {trend_path}")


def create_feature_importance_plot(rf_model, feature_names, save_path):
    """Generate and save feature importance plot from Random Forest model."""
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(indices)), importances[indices], color="#2E86AB", alpha=0.8)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Feature Importance", fontsize=12)
    ax.set_title("Top Influential Features (Random Forest)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# =============================================================================
# MODEL TRAINING AND EVALUATION
# =============================================================================

def train_baseline(X_train, X_test, y_train, y_test):
    """Train baseline Random Forest (original 4 features). Returns model and metrics."""
    model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred),
    }


def train_v2(X_train, X_test, y_train, y_test):
    """Train upgraded Random Forest (engineered features). Returns model and metrics."""
    model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred),
    }


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main entry point for training pipeline."""
    print("\n" + "#" * 60)
    print("# AI-Based Groundwater Level Prediction - Research-Level Training Pipeline")
    print("#" * 60)

    ensure_dataset_available()
    MODELS_DIR.mkdir(exist_ok=True)

    # Load raw data
    df_raw, target_col = load_raw_data()

    # Feature engineering
    df_eng, encoders, loc_lookup, basin_sub_lookup, fallbacks = apply_feature_engineering(df_raw, target_col)

    # Create basic visualizations (on engineered df)
    create_visualizations(df_eng, target_col)

    # --- BASELINE MODEL (old features) ---
    # Use same rows as v2 for fair comparison (subset of df_raw that survives engineering)
    # Actually: baseline uses df_raw with only baseline features - but we'd have different rows
    # Better: use df_eng, but for baseline use only BASELINE_FEATURES (drop lag/encoded from X)
    X_baseline = df_eng[BASELINE_FEATURES]
    y = df_eng[target_col]

    X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
        X_baseline, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    print("\n" + "=" * 60)
    print("STEP 4: Model Training - Baseline vs Upgraded")
    print("=" * 60)

    print("\n--- Baseline (4 features: lat, long, year, month) ---")
    baseline_model, baseline_metrics = train_baseline(X_train_b, X_test_b, y_train_b, y_test_b)
    print(f"  MAE:  {baseline_metrics['mae']:.4f}")
    print(f"  RMSE: {baseline_metrics['rmse']:.4f}")
    print(f"  R²:   {baseline_metrics['r2']:.4f}")

    # --- V2 MODEL (engineered features) ---
    X_v2 = df_eng[V2_FEATURES]
    X_train_v2, X_test_v2, y_train_v2, y_test_v2 = train_test_split(
        X_v2, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    print("\n--- Upgraded (10 engineered features) ---")
    v2_model, v2_metrics = train_v2(X_train_v2, X_test_v2, y_train_v2, y_test_v2)
    print(f"  MAE:  {v2_metrics['mae']:.4f}")
    print(f"  RMSE: {v2_metrics['rmse']:.4f}")
    print(f"  R²:   {v2_metrics['r2']:.4f}")

    # Performance comparison
    print("\n" + "-" * 40)
    print("Performance Comparison (R²)")
    print("-" * 40)
    print(f"  Baseline R²:  {baseline_metrics['r2']:.4f}")
    print(f"  Upgraded R²:  {v2_metrics['r2']:.4f}")
    r2_improvement = v2_metrics["r2"] - baseline_metrics["r2"]
    print(f"  Improvement:  {r2_improvement:+.4f}")

    # Save baseline (best_model.pkl - original structure)
    model_path_baseline = MODELS_DIR / "best_model.pkl"
    with open(model_path_baseline, "wb") as f:
        pickle.dump({
            "model": baseline_model,
            "model_name": "Random Forest Regressor (Baseline)",
            "feature_columns": BASELINE_FEATURES,
            "target_column": target_col,
        }, f)
    print(f"\nBaseline model saved to: {model_path_baseline}")

    # Save v2 (best_model_v2.pkl) with encoders and lookup for inference
    model_path_v2 = MODELS_DIR / "best_model_v2.pkl"
    with open(model_path_v2, "wb") as f:
        pickle.dump({
            "model": v2_model,
            "model_name": "Random Forest Regressor (Feature-Engineered)",
            "feature_columns": V2_FEATURES,
            "target_column": target_col,
            "encoders": encoders,
            "location_lookup": loc_lookup,
            "basin_sub_lookup": basin_sub_lookup,
            "fallbacks": fallbacks,
        }, f)
    print(f"Upgraded model saved to: {model_path_v2}")

    # Feature importance plot
    print("\n" + "=" * 60)
    print("STEP 5: Feature Importance")
    print("=" * 60)
    plots_dir = PROJECT_ROOT / "plots"
    create_feature_importance_plot(v2_model, V2_FEATURES, plots_dir / "feature_importance.png")

    # Sample prediction for 2026
    print("\n" + "=" * 60)
    print("STEP 6: Sample Prediction for Year 2026")
    print("=" * 60)

    lat, lon = 20.5937, 78.9629
    lat_r, lon_r = round(lat, 1), round(lon, 1)
    key = (lat_r, lon_r)
    prev1 = loc_lookup.get(key, {}).get("previous_level_1") or fallbacks["previous_level_1"]
    prev2 = loc_lookup.get(key, {}).get("previous_level_2") or fallbacks["previous_level_2"]
    roll3 = loc_lookup.get(key, {}).get("rolling_mean_3") or fallbacks["rolling_mean_3"]
    basin_val = basin_sub_lookup.get(key, {}).get("basin") or df_eng["basin"].mode().iloc[0]
    sub_val = basin_sub_lookup.get(key, {}).get("sub_basin") or df_eng["sub_basin"].mode().iloc[0]
    try:
        basin_enc = encoders["basin"].transform([basin_val])[0]
    except Exception:
        basin_enc = 0
    try:
        sub_enc = encoders["sub_basin"].transform([sub_val])[0]
    except Exception:
        sub_enc = 0

    sample_input = pd.DataFrame([{
        "latitude": lat,
        "longitude": lon,
        "year": 2026,
        "month": 6,
        "level_diff": fallbacks["level_diff"],
        "basin_encoded": basin_enc,
        "sub_basin_encoded": sub_enc,
        "previous_level_1": prev1,
        "previous_level_2": prev2,
        "rolling_mean_3": roll3,
    }])
    predicted_depth = v2_model.predict(sample_input[V2_FEATURES])[0]
    category, description = assess_borewell_suitability(predicted_depth)

    print(f"Sample Location: Latitude {lat}, Longitude {lon} (Central India)")
    print(f"Predicted Groundwater Depth (June 2026): {predicted_depth:.2f} meters")
    print(f"Borewell Suitability: {category}")
    print(f"Assessment: {description}")

    print("\n" + "#" * 60)
    print("# Training pipeline completed successfully!")
    print("#" * 60 + "\n")


if __name__ == "__main__":
    main()
