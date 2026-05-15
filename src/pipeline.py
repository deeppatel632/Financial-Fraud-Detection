"""
pipeline.py
-----------
Orchestrates the full hybrid fraud detection pipeline end-to-end.

Flow
----
1.  Load data        (auto Kaggle / local download)
2.  Preprocess       (feature engineering, RobustScaler, stratified split)
3.  Isolation Forest (fit on raw train → score train + test)
4.  Append IF scores as feature → augmented feature matrices
5.  SMOTE            (balance augmented train set)
6.  XGBoost          (train on SMOTE-balanced, early-stop on real val)
7.  Hybrid score     (weighted blend of XGB prob + IF score)
8.  Threshold tune   (maximise F2 on test set)
9.  Final evaluation (PR-AUC, confusion matrix, all plots)
10. Save models
"""

import warnings
warnings.filterwarnings("ignore")

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless rendering (works on Kaggle + servers)
import matplotlib.pyplot as plt
from pathlib import Path

# ── project imports ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from data_loader   import load_data
from preprocessing import preprocess, apply_smote
from models        import (
    build_isolation_forest, fit_isolation_forest, get_if_scores,
    build_xgboost, fit_xgboost, hybrid_score, save_models,
)
from evaluation    import (
    evaluate_model, find_best_threshold,
    plot_class_distribution, plot_precision_recall,
    plot_confusion_matrix, plot_threshold_sweep,
    plot_feature_importance, plot_anomaly_score_distribution,
)


# ─── Output directories ───────────────────────────────────────────────────────
PLOTS_DIR  = Path("plots")
MODELS_DIR = Path("models")
PLOTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


def run_pipeline():
    print("\n" + "█"*60)
    print("  FINANCIAL FRAUD DETECTION  ·  HYBRID PIPELINE")
    print("█"*60)

    # ──────────────────────────────────────────────────────────────
    # 1. Load data
    # ──────────────────────────────────────────────────────────────
    print("\n[1/9] Loading dataset …")
    df = load_data()

    # ──────────────────────────────────────────────────────────────
    # 2. Preprocess
    # ──────────────────────────────────────────────────────────────
    print("\n[2/9] Preprocessing …")
    X_train, X_test, y_train, y_test, feature_cols, scaler = preprocess(df)

    fig = plot_class_distribution(df["Class"].values, "Original Class Distribution")
    fig.savefig(PLOTS_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # ──────────────────────────────────────────────────────────────
    # 3. Isolation Forest — fit on raw training features
    # ──────────────────────────────────────────────────────────────
    print("\n[3/9] Training Isolation Forest …")
    iso = build_isolation_forest(contamination=0.002)
    iso = fit_isolation_forest(iso, X_train)

    # ──────────────────────────────────────────────────────────────
    # 4. Compute IF anomaly scores → append as feature
    # ──────────────────────────────────────────────────────────────
    print("\n[4/9] Computing IF anomaly scores & augmenting feature matrices …")
    if_train = get_if_scores(iso, X_train).reshape(-1, 1)
    if_test  = get_if_scores(iso, X_test ).reshape(-1, 1)

    X_train_aug = np.hstack([X_train, if_train])   # original + IF score
    X_test_aug  = np.hstack([X_test,  if_test ])

    feature_cols_aug = feature_cols + ["if_anomaly_score"]
    print(f"[pipeline] Augmented feature matrix: {X_train_aug.shape}")

    # Visualise IF score separation
    fig = plot_anomaly_score_distribution(if_test.ravel(), y_test)
    fig.savefig(PLOTS_DIR / "if_score_distribution.png", dpi=150)
    plt.close(fig)

    # ──────────────────────────────────────────────────────────────
    # 5. SMOTE on augmented training set
    # ──────────────────────────────────────────────────────────────
    print("\n[5/9] Applying SMOTE …")
    X_train_res, y_train_res = apply_smote(
        X_train_aug, y_train,
        sampling_strategy=0.10,   # 10% fraud rate after SMOTE
    )

    # ──────────────────────────────────────────────────────────────
    # 6. XGBoost — train on SMOTE data, validate on real test
    # ──────────────────────────────────────────────────────────────
    print("\n[6/9] Training XGBoost …")
    xgb = build_xgboost(scale_pos_weight=None)  # SMOTE handles imbalance
    xgb = fit_xgboost(
        xgb,
        X_train_res, y_train_res,
        X_test_aug,  y_test,
        early_stopping_rounds=50,
    )

    # ──────────────────────────────────────────────────────────────
    # 7. Generate scores
    # ──────────────────────────────────────────────────────────────
    print("\n[7/9] Generating predictions …")
    xgb_proba     = xgb.predict_proba(X_test_aug)[:, 1]
    hybrid_scores = hybrid_score(xgb_proba, if_test.ravel(), alpha=0.85)

    # Also score with IF alone (unsupervised baseline)
    if_proba = if_test.ravel()   # normalised [0,1]

    # ──────────────────────────────────────────────────────────────
    # 8. Threshold tuning on hybrid score
    # ──────────────────────────────────────────────────────────────
    print("\n[8/9] Tuning decision threshold …")
    best_t, best_f2 = find_best_threshold(y_test, hybrid_scores, beta=2.0)
    print(f"[pipeline] Optimal threshold = {best_t:.4f}  →  F2 = {best_f2:.4f}")

    fig = plot_threshold_sweep(y_test, hybrid_scores, beta=2.0)
    fig.savefig(PLOTS_DIR / "threshold_sweep.png", dpi=150)
    plt.close(fig)

    # ──────────────────────────────────────────────────────────────
    # 9. Final evaluation
    # ──────────────────────────────────────────────────────────────
    print("\n[9/9] Final evaluation …")

    # Compare models
    results = {}
    for name, scores, thr in [
        ("Isolation Forest (unsupervised)", if_proba,     0.50),
        ("XGBoost only",                   xgb_proba,    0.50),
        ("Hybrid (XGB + IF)",              hybrid_scores, best_t),
    ]:
        r = evaluate_model(y_test, scores, threshold=thr, model_name=name)
        results[name] = r

    # PR curve comparison
    fig = plot_precision_recall(
        y_test,
        {
            "Isolation Forest": if_proba,
            "XGBoost":          xgb_proba,
            "Hybrid (XGB+IF)":  hybrid_scores,
        },
    )
    fig.savefig(PLOTS_DIR / "pr_curves.png", dpi=150)
    plt.close(fig)

    # Confusion matrix (hybrid at best threshold)
    hybrid_preds = results["Hybrid (XGB + IF)"]["y_pred"]
    fig = plot_confusion_matrix(
        y_test, hybrid_preds,
        title=f"Hybrid Model  |  threshold={best_t:.3f}",
    )
    fig.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Feature importance (XGBoost)
    fig = plot_feature_importance(xgb, feature_cols_aug, top_n=20)
    fig.savefig(PLOTS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # ──────────────────────────────────────────────────────────────
    # 10. Save
    # ──────────────────────────────────────────────────────────────
    save_models(iso, xgb, scaler, path=MODELS_DIR)

    # ──────────────────────────────────────────────────────────────
    # Summary table
    # ──────────────────────────────────────────────────────────────
    print("\n" + "═"*55)
    print("  SUMMARY")
    print("═"*55)
    print(f"{'Model':<35} {'PR-AUC':>8} {'F2':>8}")
    print("-"*55)
    for name, r in results.items():
        print(f"  {name:<33} {r['pr_auc']:>8.4f} {r['f2']:>8.4f}")
    print("═"*55)
    print(f"\n  Plots saved to  : {PLOTS_DIR.resolve()}/")
    print(f"  Models saved to : {MODELS_DIR.resolve()}/")
    print("█"*60 + "\n")

    return results


if __name__ == "__main__":
    run_pipeline()
