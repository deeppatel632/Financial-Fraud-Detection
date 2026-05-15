# """
# models.py
# ---------
# Hybrid fraud detection system:

#   Stage 1 – Isolation Forest (unsupervised)
#       Assigns an anomaly score to every transaction.
#       These scores become an extra feature for the supervised model,
#       effectively injecting unsupervised signal without leaking labels.

#   Stage 2 – XGBoost (supervised, trained on SMOTE-balanced data)
#       Optimised for Precision-Recall AUC, not accuracy, because accuracy
#       is a misleading metric on 0.1%-fraud datasets.

#   Hybrid score – weighted combination of XGBoost probability and
#       normalised IF anomaly score for the final decision threshold sweep.
# """

# import numpy as np
# from sklearn.ensemble import IsolationForest
# from sklearn.calibration import CalibratedClassifierCV
# from xgboost import XGBClassifier
# import joblib
# from pathlib import Path
# from typing import Tuple, Optional


# # ─── Constants ────────────────────────────────────────────────────────────────
# MODELS_DIR   = Path("models")
# RANDOM_STATE = 42


# # ══════════════════════════════════════════════════════════════════════════════
# #  Isolation Forest
# # ══════════════════════════════════════════════════════════════════════════════

# def build_isolation_forest(contamination: float = 0.002) -> IsolationForest:
#     """
#     contamination: estimated fraction of outliers in the dataset.
#     0.002 ≈ 0.2% is slightly above the true 0.172% fraud rate,
#     giving the forest a realistic prior.
#     """
#     return IsolationForest(
#         n_estimators=300,
#         max_samples="auto",
#         contamination=contamination,
#         max_features=1.0,
#         bootstrap=False,
#         n_jobs=-1,
#         random_state=RANDOM_STATE,
#         verbose=0,
#     )


# def fit_isolation_forest(
#     model: IsolationForest,
#     X_train: np.ndarray,
# ) -> IsolationForest:
#     """Fit IF on the *full* training set (no labels needed)."""
#     print("[IsolationForest] Fitting …")
#     model.fit(X_train)
#     print("[IsolationForest] Done.")
#     return model


# def get_if_scores(model: IsolationForest, X: np.ndarray) -> np.ndarray:
#     """
#     Returns normalised anomaly scores in [0, 1].
#     Higher value = more anomalous (more likely fraud).
#     IsolationForest.score_samples returns negative values (more negative = more anomalous).
#     We flip and min-max normalise to [0, 1].
#     """
#     raw = model.score_samples(X)          # negative; lower = more anomalous
#     flipped = -raw                         # positive; higher = more anomalous
#     lo, hi = flipped.min(), flipped.max()
#     normalised = (flipped - lo) / (hi - lo + 1e-9)
#     return normalised


# # ══════════════════════════════════════════════════════════════════════════════
# #  XGBoost Classifier
# # ══════════════════════════════════════════════════════════════════════════════

# def build_xgboost(scale_pos_weight: Optional[float] = None) -> XGBClassifier:
#     """
#     scale_pos_weight: set to (# negative / # positive) on the *original*
#     class distribution when NOT using SMOTE, to handle imbalance internally.
#     When using SMOTE we leave it as 1.0 since SMOTE already balanced the data.
#     """
#     return XGBClassifier(
#         # Tree structure
#         n_estimators=700,
#         max_depth=6,
#         min_child_weight=5,
#         gamma=0.1,                    # min loss reduction for split
#         # Subsampling (reduces overfitting)
#         subsample=0.8,
#         colsample_bytree=0.8,
#         colsample_bylevel=0.8,
#         # Learning
#         learning_rate=0.05,
#         # Imbalance handling (only meaningful without SMOTE)
#         scale_pos_weight=scale_pos_weight if scale_pos_weight else 1.0,
#         # Regularisation
#         reg_alpha=0.1,                # L1
#         reg_lambda=1.0,               # L2
#         # Objective
#         objective="binary:logistic",
#         eval_metric="aucpr",          # Precision-Recall AUC on eval set
#         # Compute
#         tree_method="hist",           # fast histogram method (GPU-ready)
#         device="cuda" if _has_gpu() else "cpu",
#         n_jobs=-1,
#         random_state=RANDOM_STATE,
#         use_label_encoder=False,
#     )


# def _has_gpu() -> bool:
#     try:
#         import subprocess
#         result = subprocess.run(
#             ["nvidia-smi"], capture_output=True, text=True, timeout=5
#         )
#         return result.returncode == 0
#     except Exception:
#         return False


# def fit_xgboost(
#     model: XGBClassifier,
#     X_train: np.ndarray,
#     y_train: np.ndarray,
#     X_val: np.ndarray,
#     y_val: np.ndarray,
#     early_stopping_rounds: int = 50,
# ) -> XGBClassifier:
#     """
#     Train XGBoost with early stopping on the validation PR-AUC.
#     The validation set is the *real* imbalanced set — no SMOTE on it.
#     """
#     print(f"[XGBoost] Training on {X_train.shape[0]:,} samples "
#           f"(fraud: {y_train.sum():,}) …")
#     model.fit(
#         X_train, y_train,
#         eval_set=[(X_val, y_val)],
#         verbose=100,
#     )
#     best = model.best_iteration
#     print(f"[XGBoost] Best iteration: {best}")
#     return model


# # ══════════════════════════════════════════════════════════════════════════════
# #  Hybrid Score
# # ══════════════════════════════════════════════════════════════════════════════

# def hybrid_score(
#     xgb_proba: np.ndarray,
#     if_score: np.ndarray,
#     alpha: float = 0.85,
# ) -> np.ndarray:
#     """
#     Combine XGBoost fraud probability and IF anomaly score.

#     score = alpha * xgb_proba + (1-alpha) * if_score

#     alpha=0.85 gives primary weight to the supervised model while
#     letting IF scores break ties on borderline transactions.
#     """
#     return alpha * xgb_proba + (1 - alpha) * if_score


# # ══════════════════════════════════════════════════════════════════════════════
# #  Persistence
# # ══════════════════════════════════════════════════════════════════════════════

# def save_models(iso_forest, xgb_model, scaler, path: Path = MODELS_DIR):
#     path.mkdir(parents=True, exist_ok=True)
#     joblib.dump(iso_forest, path / "isolation_forest.pkl")
#     joblib.dump(xgb_model,  path / "xgboost.pkl")
#     joblib.dump(scaler,     path / "scaler.pkl")
#     print(f"[models] Saved to {path}/")


# def load_models(path: Path = MODELS_DIR):
#     iso_forest = joblib.load(path / "isolation_forest.pkl")
#     xgb_model  = joblib.load(path / "xgboost.pkl")
#     scaler     = joblib.load(path / "scaler.pkl")
#     return iso_forest, xgb_model, scaler



"""
models.py
---------
Hybrid fraud detection system:

  Stage 1 – Isolation Forest (unsupervised)
      Assigns an anomaly score to every transaction.
      These scores become an extra feature for the supervised model,
      effectively injecting unsupervised signal without leaking labels.

  Stage 2 – XGBoost (supervised, trained on SMOTE-balanced data)
      Optimised for Precision-Recall AUC, not accuracy, because accuracy
      is a misleading metric on 0.1%-fraud datasets.

  Hybrid score – weighted combination of XGBoost probability and
      normalised IF anomaly score for the final decision threshold sweep.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
import joblib
from pathlib import Path
from typing import Tuple, Optional


# ─── Constants ────────────────────────────────────────────────────────────────
MODELS_DIR   = Path("models")
RANDOM_STATE = 42


# ══════════════════════════════════════════════════════════════════════════════
#  Isolation Forest
# ══════════════════════════════════════════════════════════════════════════════

def build_isolation_forest(contamination: float = 0.002) -> IsolationForest:
    """
    contamination: estimated fraction of outliers in the dataset.
    0.002 ≈ 0.2% is slightly above the true 0.172% fraud rate,
    giving the forest a realistic prior.
    """
    return IsolationForest(
        n_estimators=300,
        max_samples="auto",
        contamination=contamination,
        max_features=1.0,
        bootstrap=False,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=0,
    )


def fit_isolation_forest(
    model: IsolationForest,
    X_train: np.ndarray,
) -> IsolationForest:
    """Fit IF on the *full* training set (no labels needed)."""
    print("[IsolationForest] Fitting …")
    model.fit(X_train)
    print("[IsolationForest] Done.")
    return model


def get_if_scores(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """
    Returns normalised anomaly scores in [0, 1].
    Higher value = more anomalous (more likely fraud).
    IsolationForest.score_samples returns negative values (more negative = more anomalous).
    We flip and min-max normalise to [0, 1].
    """
    raw = model.score_samples(X)          # negative; lower = more anomalous
    flipped = -raw                         # positive; higher = more anomalous
    lo, hi = flipped.min(), flipped.max()
    normalised = (flipped - lo) / (hi - lo + 1e-9)
    return normalised


# ══════════════════════════════════════════════════════════════════════════════
#  XGBoost Classifier
# ══════════════════════════════════════════════════════════════════════════════

def build_xgboost(scale_pos_weight: Optional[float] = None) -> XGBClassifier:
    """
    scale_pos_weight: set to (# negative / # positive) on the *original*
    class distribution when NOT using SMOTE, to handle imbalance internally.
    When using SMOTE we leave it as 1.0 since SMOTE already balanced the data.
    """
    return XGBClassifier(
        # Tree structure
        n_estimators=700,
        max_depth=6,
        min_child_weight=5,
        gamma=0.1,                    # min loss reduction for split
        # Subsampling (reduces overfitting)
        subsample=0.8,
        colsample_bytree=0.8,
        colsample_bylevel=0.8,
        # Learning
        learning_rate=0.05,
        early_stopping_rounds=50,     # constructor for older XGBoost compat
        # Imbalance handling (only meaningful without SMOTE)
        scale_pos_weight=scale_pos_weight if scale_pos_weight else 1.0,
        # Regularisation
        reg_alpha=0.1,                # L1
        reg_lambda=1.0,               # L2
        # Objective
        objective="binary:logistic",
        eval_metric="aucpr",          # Precision-Recall AUC on eval set
        # Compute
        tree_method="hist",           # fast histogram method (GPU-ready)
        device="cuda" if _has_gpu() else "cpu",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        use_label_encoder=False,
    )


def _has_gpu() -> bool:
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=5
        )
        return result.returncode == 0
    except Exception:
        return False


def fit_xgboost(
    model: XGBClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    early_stopping_rounds: int = 50,
) -> XGBClassifier:
    """
    Train XGBoost with early stopping on the validation PR-AUC.
    The validation set is the *real* imbalanced set — no SMOTE on it.
    """
    print(f"[XGBoost] Training on {X_train.shape[0]:,} samples "
          f"(fraud: {y_train.sum():,}) …")
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=100,
    )
    try:
        best = model.best_iteration
        print(f"[XGBoost] Best iteration: {best}")
    except AttributeError:
        print("[XGBoost] Training complete (no early stopping triggered)")
    return model


# ══════════════════════════════════════════════════════════════════════════════
#  Hybrid Score
# ══════════════════════════════════════════════════════════════════════════════

def hybrid_score(
    xgb_proba: np.ndarray,
    if_score: np.ndarray,
    alpha: float = 0.85,
) -> np.ndarray:
    """
    Combine XGBoost fraud probability and IF anomaly score.

    score = alpha * xgb_proba + (1-alpha) * if_score

    alpha=0.85 gives primary weight to the supervised model while
    letting IF scores break ties on borderline transactions.
    """
    return alpha * xgb_proba + (1 - alpha) * if_score


# ══════════════════════════════════════════════════════════════════════════════
#  Persistence
# ══════════════════════════════════════════════════════════════════════════════

def save_models(iso_forest, xgb_model, scaler, path: Path = MODELS_DIR):
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(iso_forest, path / "isolation_forest.pkl")
    joblib.dump(xgb_model,  path / "xgboost.pkl")
    joblib.dump(scaler,     path / "scaler.pkl")
    print(f"[models] Saved to {path}/")


def load_models(path: Path = MODELS_DIR):
    iso_forest = joblib.load(path / "isolation_forest.pkl")
    xgb_model  = joblib.load(path / "xgboost.pkl")
    scaler     = joblib.load(path / "scaler.pkl")
    return iso_forest, xgb_model, scaler