"""
predict_engine.py - Smart Prediction Engine
Accepts any dataset, adapts features, prevents mismatch errors, returns predictions.
"""

import os
import io
import warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "isolation_forest.pkl")
PIPELINE_PATH = os.path.join(MODEL_DIR, "feature_pipeline.pkl")
META_PATH = os.path.join(MODEL_DIR, "meta.pkl")


# ─────────────────────────────────────────────
# LOADERS
# ─────────────────────────────────────────────

def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file, low_memory=False)


def load_excel(file) -> pd.DataFrame:
    return pd.read_excel(file)


def load_pdf(file) -> pd.DataFrame:
    """Extract tabular data from PDF using pdfplumber."""
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("pdfplumber not installed. Run: pip install pdfplumber")

    all_rows = []
    headers = None
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables()
            for table in tables:
                if not table:
                    continue
                if headers is None and table:
                    headers = table[0]
                    all_rows.extend(table[1:])
                else:
                    # Try to align columns
                    for row in table[1:]:
                        if len(row) == len(headers):
                            all_rows.append(row)

    if headers and all_rows:
        df = pd.DataFrame(all_rows, columns=headers)
        # Coerce numeric where possible
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="ignore")
        return df
    raise ValueError("No tabular data found in the PDF.")


def load_file(file, filename: str) -> pd.DataFrame:
    ext = os.path.splitext(filename)[-1].lower()
    if ext == ".csv":
        return load_csv(file)
    elif ext in (".xlsx", ".xls"):
        return load_excel(file)
    elif ext == ".pdf":
        return load_pdf(file)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: CSV, Excel, PDF")


# ─────────────────────────────────────────────
# FEATURE ENGINEERING (mirrors train_model.py)
# ─────────────────────────────────────────────

def detect_time_series_columns(df: pd.DataFrame, trained_ts_cols: list = None) -> list:
    """
    If trained_ts_cols given, use intersection with df columns.
    Otherwise auto-detect.
    """
    if trained_ts_cols:
        # Use columns that overlap; fall back to auto-detect if too few
        available = [c for c in trained_ts_cols if c in df.columns]
        if len(available) >= 2:
            return available

    exclude_keywords = ["id", "no", "code", "flag", "label", "class", "target", "status", "type"]
    candidates = []
    for col in df.columns:
        col_lower = col.lower()
        if any(kw in col_lower for kw in exclude_keywords):
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 2:
            candidates.append(col)
    return candidates


def engineer_features(df: pd.DataFrame, ts_cols: list) -> pd.DataFrame:
    data = df[ts_cols].copy().apply(pd.to_numeric, errors="coerce")
    features = pd.DataFrame(index=df.index)
    features["mean_kWh"]   = data.mean(axis=1)
    features["std_kWh"]    = data.std(axis=1).fillna(0)
    features["max_kWh"]    = data.max(axis=1)
    features["min_kWh"]    = data.min(axis=1)
    features["range_kWh"]  = features["max_kWh"] - features["min_kWh"]
    features["median_kWh"] = data.median(axis=1)
    features["q25_kWh"]    = data.quantile(0.25, axis=1)
    features["q75_kWh"]    = data.quantile(0.75, axis=1)
    features["iqr_kWh"]    = features["q75_kWh"] - features["q25_kWh"]
    features["zero_count"] = (data == 0).sum(axis=1)
    features["neg_count"]  = (data < 0).sum(axis=1)
    features["cv_kWh"]     = (features["std_kWh"] / features["mean_kWh"].replace(0, np.nan)).fillna(0)
    return features


def align_features(features: pd.DataFrame, expected_feature_names: list) -> pd.DataFrame:
    """Add missing columns (as 0) and reorder to match training schema."""
    for col in expected_feature_names:
        if col not in features.columns:
            features[col] = 0.0
    return features[expected_feature_names]


# ─────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────

def load_model_artifacts():
    if not all(os.path.exists(p) for p in [MODEL_PATH, PIPELINE_PATH, META_PATH]):
        return None, None, None
    model    = joblib.load(MODEL_PATH)
    pipeline = joblib.load(PIPELINE_PATH)
    meta     = joblib.load(META_PATH)
    return model, pipeline, meta


def predict(df: pd.DataFrame, model, pipeline, meta: dict) -> pd.DataFrame:
    """
    Run prediction on a dataframe. Returns df with added columns:
      - prediction_raw: -1 or 1
      - prediction: 'Theft' or 'Normal'
      - anomaly_score: float (lower = more anomalous)
      - mean_kWh: for visualization
    """
    ts_cols = detect_time_series_columns(df, meta.get("ts_cols", []))
    if len(ts_cols) < 2:
        raise ValueError(
            "Could not find enough numeric consumption columns in the uploaded file.\n"
            "Please ensure the file contains at least 2 numeric columns with electricity readings."
        )

    features = engineer_features(df, ts_cols)
    features = align_features(features, meta["feature_names"])
    X = pipeline.transform(features)

    raw_preds     = model.predict(X)
    anomaly_scores = model.decision_function(X)  # lower = more anomalous

    result = df.copy()
    result["prediction_raw"] = raw_preds
    result["prediction"]     = np.where(raw_preds == -1, "Theft", "Normal")
    result["anomaly_score"]  = anomaly_scores
    result["mean_kWh"]       = features["mean_kWh"].values
    result["std_kWh"]        = features["std_kWh"].values
    result["max_kWh"]        = features["max_kWh"].values
    return result


def predict_from_file(file, filename: str):
    """Full pipeline: load file → predict → return result dataframe."""
    model, pipeline, meta = load_model_artifacts()
    if model is None:
        raise FileNotFoundError(
            "No trained model found. Please train the model first using train_model.py "
            "or use the 'Train & Predict' mode in the dashboard."
        )
    df = load_file(file, filename)
    return predict(df, model, pipeline, meta)


def train_and_predict(df: pd.DataFrame):
    """Train a fresh model on the uploaded data, then predict on it. No saved model needed."""
    from sklearn.ensemble import IsolationForest
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    ts_cols = detect_time_series_columns(df)
    if len(ts_cols) < 2:
        raise ValueError(
            "Not enough numeric columns for analysis. "
            "Please upload a file with at least 2 numeric electricity consumption columns."
        )

    features = engineer_features(df, ts_cols)
    feature_names = list(features.columns)

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X = pipeline.fit_transform(features)

    model = IsolationForest(contamination=0.05, random_state=42, n_estimators=200)
    model.fit(X)

    raw_preds      = model.predict(X)
    anomaly_scores = model.decision_function(X)

    result = df.copy()
    result["prediction_raw"] = raw_preds
    result["prediction"]     = np.where(raw_preds == -1, "Theft", "Normal")
    result["anomaly_score"]  = anomaly_scores
    result["mean_kWh"]       = features["mean_kWh"].values
    result["std_kWh"]        = features["std_kWh"].values
    result["max_kWh"]        = features["max_kWh"].values
    return result, model, pipeline, {"ts_cols": ts_cols, "feature_names": feature_names}