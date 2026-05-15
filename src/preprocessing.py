"""
preprocessing.py
----------------
Feature engineering, train/test splitting, and SMOTE oversampling
for the highly imbalanced fraud detection dataset.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from typing import Tuple


# ─── Constants ────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.20   # 80/20 split
SMOTE_K      = 5      # SMOTE neighbours


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features on top of the raw PCA columns.

    New columns
    -----------
    log_amount   : log1p of transaction amount (reduces right-skew)
    hour_of_day  : transaction hour (Time column is seconds from first txn)
    """
    df = df.copy()
    df["log_amount"] = np.log1p(df["Amount"])
    df["hour_of_day"] = (df["Time"] // 3600) % 24
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return the list of feature columns (excludes Time, Amount, Class)."""
    drop_cols = {"Time", "Amount", "Class"}
    return [c for c in df.columns if c not in drop_cols]


def preprocess(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    """
    Full preprocessing pipeline:
        1. Feature engineering
        2. Train / test stratified split
        3. RobustScaler (fit on train only → applied to test)

    Returns
    -------
    X_train, X_test, y_train, y_test : arrays
    feature_names                     : list[str]

    NOTE: SMOTE is applied *separately* in the training loop so that the
          raw test set stays untouched (no data leakage).
    """
    df = engineer_features(df)
    feature_cols = get_feature_columns(df)

    X = df[feature_cols].values
    y = df["Class"].values

    # Stratified split — preserves the tiny fraud ratio in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # RobustScaler is robust to outliers caused by large fraudulent amounts
    scaler = RobustScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print(f"[preprocessing] Train: {X_train.shape}  |  "
          f"Fraud in train: {y_train.sum():,} ({y_train.mean()*100:.3f}%)")
    print(f"[preprocessing] Test:  {X_test.shape}   |  "
          f"Fraud in test:  {y_test.sum():,} ({y_test.mean()*100:.3f}%)")

    return X_train, X_test, y_train, y_test, feature_cols, scaler


def apply_smote(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sampling_strategy: float = 0.1,   # fraud:legit ratio after SMOTE
    k_neighbors: int = SMOTE_K,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE to the *training* set only.

    Parameters
    ----------
    sampling_strategy : float
        Desired ratio of minority (fraud) to majority class after resampling.
        0.1 → 10% fraud rate in resampled set (much less aggressive than 0.5,
        which reduces over-fitting on synthetic samples).

    Returns
    -------
    X_resampled, y_resampled : balanced arrays
    """
    sm = SMOTE(
        sampling_strategy=sampling_strategy,
        k_neighbors=k_neighbors,
        random_state=random_state,
        n_jobs=-1,
    )
    X_res, y_res = sm.fit_resample(X_train, y_train)

    print(f"[SMOTE] Before → {np.bincount(y_train)}  "
          f"| After → {np.bincount(y_res)}  "
          f"| New fraud rate: {y_res.mean()*100:.2f}%")
    return X_res, y_res
