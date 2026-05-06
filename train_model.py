"""
train_model.py - Smart Electricity Theft Detection System
Training Module: Loads data, engineers features, trains Isolation Forest, saves model + pipeline.
"""

import os
import sys
import warnings
import argparse
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "isolation_forest.pkl")
PIPELINE_PATH = os.path.join(MODEL_DIR, "feature_pipeline.pkl")
META_PATH = os.path.join(MODEL_DIR, "meta.pkl")

CONTAMINATION = 0.05
RANDOM_STATE = 42


def load_data(filepath: str) -> pd.DataFrame:
    ext = os.path.splitext(filepath)[-1].lower()
    if ext == ".csv":
        df = pd.read_csv(filepath, low_memory=False)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(filepath)
    else:
        raise ValueError(f"Unsupported file format: {ext}. Use CSV or Excel.")
    print(f"[INFO] Loaded {len(df)} rows x {len(df.columns)} columns from '{filepath}'")
    return df


def detect_time_series_columns(df: pd.DataFrame) -> list:
    exclude_keywords = ["id", "no", "code", "flag", "label", "class", "target", "status", "type"]
    candidates = []
    for col in df.columns:
        col_lower = col.lower()
        if any(kw in col_lower for kw in exclude_keywords):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            n_unique = df[col].nunique()
            if n_unique > 2:
                candidates.append(col)
    print(f"[INFO] Detected {len(candidates)} consumption columns")
    return candidates


def engineer_features(df: pd.DataFrame, ts_cols: list) -> pd.DataFrame:
    data = df[ts_cols].copy()
    features = pd.DataFrame()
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


def train(filepath: str):
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = load_data(filepath)
    ts_cols = detect_time_series_columns(df)
    if len(ts_cols) < 2:
        print("[ERROR] Not enough numeric columns. Need at least 2.")
        sys.exit(1)

    features = engineer_features(df, ts_cols)
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X = pipeline.fit_transform(features)

    model = IsolationForest(contamination=CONTAMINATION, random_state=RANDOM_STATE, n_estimators=200)
    model.fit(X)

    preds = model.predict(X)
    n_theft = (preds == -1).sum()
    print(f"[INFO] Training complete -> Normal: {(preds==1).sum()} | Theft: {n_theft} ({n_theft/len(preds)*100:.1f}%)")

    joblib.dump(model, MODEL_PATH)
    joblib.dump(pipeline, PIPELINE_PATH)
    meta = {"ts_cols": ts_cols, "feature_names": list(features.columns)}
    joblib.dump(meta, META_PATH)
    print(f"[INFO] Artifacts saved to '{MODEL_DIR}/'")
    return model, pipeline, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Electricity Theft Detection Model")
    parser.add_argument("--data", type=str, required=True, help="Path to training CSV or Excel file")
    args = parser.parse_args()
    train(args.data)