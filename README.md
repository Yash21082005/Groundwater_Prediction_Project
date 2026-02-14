# AI-Based Spatio-Temporal Groundwater Level Prediction and Borewell Suitability Assessment System

**Final Year Major Project** — Machine Learning for groundwater depth prediction and borewell suitability assessment using CGWB (Central Ground Water Board) data.

---

## Project Overview

This system uses **machine learning** to:

1. **Predict groundwater level** (depth to water table in meters) from location (latitude, longitude), time (year, month), and engineered features.
2. **Assess borewell suitability** at a given location and time using the predicted depth:
   - **Depth ≤ 3 m** → **Highly Suitable** (shallow water table, ideal for borewell)
   - **3 m < Depth ≤ 8 m** → **Moderate** (feasible with standard equipment)
   - **Depth > 8 m** → **Not Recommended** (deep water table, high drilling cost)

The pipeline applies **research-level feature engineering**, trains **Random Forest** models (baseline vs feature-engineered), selects the best performer, and saves it for use in a **Streamlit** web app.

---

## Feature Engineering (Research-Level)

The upgraded model uses **10 engineered features**:

| Feature | Description |
|---------|-------------|
| `latitude` | Geographic latitude |
| `longitude` | Geographic longitude |
| `year` | Calendar year |
| `month` | Month (1–12) |
| `level_diff` | Change in water level from previous observation |
| `basin_encoded` | Label-encoded basin (hydrogeological basin) |
| `sub_basin_encoded` | Label-encoded sub-basin |
| `previous_level_1` | 1-step lag of groundwater level (per station) |
| `previous_level_2` | 2-step lag of groundwater level (per station) |
| `rolling_mean_3` | Rolling average of last 3 observations (per station) |

### Categorical Encoding

- **basin** and **sub_basin** are encoded using `LabelEncoder` from scikit-learn.
- Encoded values are stored with the model for consistent inference.

### Lag Features

- Data is sorted by `station_name` and `date`.
- `previous_level_1`: previous record’s `currentlevel` per station.
- `previous_level_2`: second previous record’s `currentlevel` per station.
- `rolling_mean_3`: rolling mean of last 3 observations per station.
- Rows with NaN after lag creation are dropped.

### Inference (Web App)

For new predictions, users only provide **latitude, longitude, year, month**. Lag and categorical features are estimated automatically from dataset averages per location (rounded lat/long).

---

## Technologies Used

- **Python 3.8+**
- **pandas** – Data loading, preprocessing, lag creation
- **NumPy** – Numerical operations
- **scikit-learn** – LabelEncoder, Random Forest, train/test split, metrics (MAE, RMSE, R²)
- **matplotlib** – Distribution, trend, and feature importance plots
- **Streamlit** – Web interface for predictions
- **pickle** – Model serialization

---

## ML Models Used

| Model | Description |
|-------|-------------|
| **Random Forest Regressor (Baseline)** | 4 features: latitude, longitude, year, month. Saved as `best_model.pkl`. |
| **Random Forest Regressor (Feature-Engineered)** | 10 engineered features. Saved as `best_model_v2.pkl`. |

The pipeline trains both models, compares R², and prints the performance comparison. The upgraded model typically achieves higher R².

---

## Evaluation Metrics

- **MAE (Mean Absolute Error)** – Average absolute difference between predicted and actual depth (meters).
- **RMSE (Root Mean Squared Error)** – Penalizes large errors; same units as depth.
- **R² Score** – Proportion of variance in depth explained by the model (higher is better).

---

## Project Structure

```
Groundwater_Prediction_Project/
├── data/
│   └── cgwb-changes-in-depth-to-water-level.csv
├── models/
│   ├── best_model.pkl          # Baseline (4 features)
│   └── best_model_v2.pkl       # Feature-engineered (10 features)
├── plots/
│   ├── groundwater_level_distribution.png
│   ├── year_vs_groundwater_trend.png
│   └── feature_importance.png  # Top influential features
├── app/
│   └── app.py                   # Streamlit web app (uses best_model_v2)
├── main.py                      # Training pipeline
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Setup

```bash
cd Groundwater_Prediction_Project
pip install -r requirements.txt
```

### 2. Train the model and generate plots

Place the dataset `cgwb-changes-in-depth-to-water-level.csv` in the `data/` folder (or in `Downloads`; the script can copy it from there). Then:

```bash
python main.py
```

This will:

- Load and clean the data  
- Apply feature engineering (encoding, lag features)  
- Create visualizations in `plots/`  
- Train baseline and upgraded Random Forest models  
- Compare old vs new R² and print performance  
- Save baseline to `models/best_model.pkl` and upgraded model to `models/best_model_v2.pkl`  
- Generate `plots/feature_importance.png`  
- Print a sample prediction for 2026 and borewell suitability  

### 3. Run the web app

```bash
streamlit run app/app.py
```

The app loads **best_model_v2.pkl**. Enter **latitude**, **longitude**, **year**, and **month** and click **Predict** to get:

- Predicted groundwater depth (meters)  
- Borewell suitability (Highly Suitable / Moderate / Not Recommended)  
- Top Influential Features plot  

Lag features are estimated automatically from dataset averages per location; users do not need to input them.

---

## Dataset

- **Source:** CGWB (Central Ground Water Board) – changes in depth to water level.
- **File:** `cgwb-changes-in-depth-to-water-level.csv`
- **Target:** `currentlevel` (or `currentlev`) – depth to water table in meters.

---

## License and Disclaimer

This project is for **academic purposes** (Final Year Major Project). Predictions are indicative; real borewell decisions should consider local hydrogeology and expert advice.
